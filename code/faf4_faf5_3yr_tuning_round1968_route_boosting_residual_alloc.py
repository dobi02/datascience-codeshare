from __future__ import annotations

from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from faf4_faf5_3yr_tuning_round1801_to_1860_commodity_feature_search import (
    ENTITY,
    ROUTE,
    SPLITS,
    WEIGHTS,
    commodity_frame,
    load_external_state_year,
    load_split,
    metrics,
)


RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round1968_route_boosting_residual_alloc"
RANDOM_STATE = 20260521
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)


def route_target_entities(history: pd.DataFrame, target_routes: pd.DataFrame) -> pd.DataFrame:
    commodities = pd.DataFrame({"commodity": sorted(history["commodity"].dropna().astype(str).unique())})
    return target_routes[ROUTE].drop_duplicates().merge(commodities, how="cross")


def route_actual(history: pd.DataFrame, target_year: int) -> pd.DataFrame:
    return history[history["year"].eq(target_year)].groupby(ROUTE, as_index=False)["tons"].sum().rename(columns={"tons": "target"})


def route_base_frame(history: pd.DataFrame, target_routes: pd.DataFrame, target_year: int, state_year: pd.DataFrame, national: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    entities = route_target_entities(history, target_routes)
    pred_all = commodity_frame(history, entities, target_year, state_year, national)
    route = pred_all.groupby(ROUTE, as_index=False).agg(
        base_pred=("base_comm_pred", "sum"),
        route_volatility=("route_volatility", "first"),
        external_abs_move_max=("external_abs_move_max", "first"),
        external_signed_move_sum=("external_signed_move_sum", "first"),
        robust_repair_ratio=("robust_repair_ratio", "first"),
        shock_commodity_count=("shock_commodity_count", "first"),
        commodity_entropy=("commodity_entropy", "first"),
        top_commodity_share=("top_commodity_share", "first"),
        focus_share_recent=("focus_share_recent", "first"),
        focus_shock_share=("focus_shock_share", "first"),
        focus_repair_ratio=("focus_repair_ratio", "first"),
        commodity_instability_gate=("commodity_instability_gate", "first"),
        focus_gate=("focus_gate", "first"),
        base_rank_pct=("base_rank_pct", "first"),
    )
    route["target_year"] = target_year
    route["is_intrastate"] = route["origin"].eq(route["destination"]).astype(float)
    return route.replace([np.inf, -np.inf], np.nan).fillna(0.0), pred_all


def training_route_frame(history: pd.DataFrame, state_year: pd.DataFrame, national: pd.DataFrame) -> pd.DataFrame:
    rows = []
    min_year = int(history["year"].min())
    max_year = int(history["year"].max())
    for target_year in range(min_year + 5, max_year + 1):
        actual = route_actual(history, target_year)
        if actual.empty:
            continue
        base, _ = route_base_frame(history, actual[ROUTE], target_year, state_year, national)
        rows.append(base.merge(actual, on=ROUTE, how="left"))
    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if not out.empty:
        out["target"] = out["target"].fillna(0.0)
        out["log_residual"] = np.log1p(out["target"].clip(lower=0.0)) - np.log1p(out["base_pred"].clip(lower=0.0))
        out["route_rank_train"] = out.groupby("target_year")["base_pred"].rank(pct=True)
    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def add_route_codes(train: pd.DataFrame, pred: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = train.copy()
    pred = pred.copy()
    states = pd.Index(pd.concat([train["origin"], train["destination"], pred["origin"], pred["destination"]], ignore_index=True).astype(str).unique()).sort_values()
    code = {v: i for i, v in enumerate(states)}
    for frame in [train, pred]:
        frame["origin_code"] = frame["origin"].astype(str).map(code).astype(float)
        frame["destination_code"] = frame["destination"].astype(str).map(code).astype(float)
    return train, pred


def feature_columns(frame: pd.DataFrame) -> list[str]:
    blocked = {"target", "log_residual", "target_year", "route_rank_train"}
    return [c for c in frame.columns if c not in blocked and c not in ROUTE and pd.api.types.is_numeric_dtype(frame[c])]


def fit_route_lgbm(train: pd.DataFrame, pred: pd.DataFrame, variant: str) -> np.ndarray:
    train, pred = add_route_codes(train, pred.copy())
    cols = feature_columns(train)
    X_train = train[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    X_pred = pred[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    clip = 0.45 if "wide" in variant else 0.30
    y = train["log_residual"].clip(-clip, clip).to_numpy(float)
    weights = np.power(np.maximum(train["target"].to_numpy(float), 1.0), 0.45)
    if "topheavy" in variant:
        weights = weights * (1.0 + 4.0 * train["route_rank_train"].ge(0.99).to_numpy(float) + 2.0 * train["is_intrastate"].to_numpy(float))
        leaves = 11
        min_child = 12
    else:
        leaves = 9
        min_child = 20
    model = LGBMRegressor(
        objective="regression",
        n_estimators=180,
        learning_rate=0.020,
        num_leaves=leaves,
        max_depth=3,
        min_child_samples=min_child,
        subsample=0.88,
        colsample_bytree=0.86,
        reg_lambda=16.0,
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbose=-1,
    )
    model.fit(X_train, y, sample_weight=weights)
    return np.clip(model.predict(X_pred), -clip, clip)


def apply_route_residual_to_commodity(commodity_pred: pd.DataFrame, route_raw: pd.DataFrame, shrink: float, gate_name: str) -> pd.DataFrame:
    route_adj = route_raw.copy()
    if gate_name == "all":
        gate = np.ones(len(route_adj), dtype=float)
    elif gate_name == "intrastate":
        gate = route_adj["is_intrastate"].to_numpy(float)
    elif gate_name == "route_q99":
        gate = route_adj["base_pred"].rank(pct=True).ge(0.99).to_numpy(float)
    elif gate_name == "intrastate_q99":
        gate = (route_adj["is_intrastate"].eq(1.0) & route_adj["base_pred"].rank(pct=True).ge(0.99)).to_numpy(float)
    else:
        raise KeyError(gate_name)
    route_adj["route_multiplier"] = np.exp(shrink * route_adj["raw_resid"].to_numpy(float) * gate)
    out = commodity_pred[ENTITY + ["commodity_group", "base_comm_pred"]].merge(route_adj[ROUTE + ["route_multiplier"]], on=ROUTE, how="left")
    out["pred"] = (out["base_comm_pred"] * out["route_multiplier"].fillna(1.0)).clip(lower=0.0)
    return out[ENTITY + ["commodity_group", "pred"]]


def route_metric_row(route_target_df: pd.DataFrame, commodity_pred: pd.DataFrame, base_pred: pd.DataFrame) -> dict[str, float]:
    route_pred = commodity_pred.groupby(ROUTE, as_index=False)["pred"].sum()
    base_route = base_pred.groupby(ROUTE, as_index=False)["base_comm_pred"].sum().rename(columns={"base_comm_pred": "base_pred"})
    actual = route_target_df[ROUTE + ["tons"]].merge(route_pred, on=ROUTE, how="left").merge(base_route, on=ROUTE, how="left").fillna(0.0)
    out = metrics(actual["tons"], actual["pred"])
    actual["base_sse"] = np.square(actual["tons"] - actual["base_pred"])
    actual["sse"] = np.square(actual["tons"] - actual["pred"])
    out["top5_sse"] = float(actual.sort_values("base_sse", ascending=False).head(5)["sse"].sum())
    return out


def weighted_board(rows: list[dict[str, object]]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    out = []
    for (dataset, experiment), group in df.groupby(["dataset", "experiment"]):
        if set(group["split"]) != set(SPLITS):
            continue
        row = {"dataset": dataset, "experiment": experiment}
        for metric in ["rmse", "mae", "wmape", "rmsle", "r2", "top5_sse"]:
            row[f"weighted_{metric}"] = float(sum(WEIGHTS[s] * group.loc[group["split"].eq(s), metric].iloc[0] for s in SPLITS))
        out.append(row)
    return pd.DataFrame(out).sort_values(["dataset", "weighted_rmse"]).reset_index(drop=True)


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    variants = ["route_lgbm_balanced", "route_lgbm_topheavy_wide"]
    gates = ["all", "intrastate", "route_q99", "intrastate_q99"]
    shrinks = [0.05, 0.10, 0.16, 0.24, 0.32]
    rows = []
    for split in SPLITS:
        raw = load_split(split)
        for dataset, history, route_target_df, commodity_target in [
            ("val", raw["train"], raw["val"], raw["val_commodity"]),
            ("test", pd.concat([raw["train"], raw["context"]], ignore_index=True), raw["test"], raw["test_commodity"]),
        ]:
            target_year = int(route_target_df["year"].iloc[0])
            train = training_route_frame(history, state_year, national)
            route_pred_frame, commodity_base = route_base_frame(history, route_target_df[ROUTE], target_year, state_year, national)
            base_out = commodity_base[ENTITY + ["commodity_group", "base_comm_pred"]].rename(columns={"base_comm_pred": "pred"})
            rows.append({"split": split, "dataset": dataset, "experiment": "base_median3_route_grid", **route_metric_row(route_target_df, base_out, commodity_base)})
            for variant in variants:
                raw_resid = fit_route_lgbm(train, route_pred_frame, variant)
                route_raw = route_pred_frame[ROUTE + ["base_pred", "is_intrastate"]].copy()
                route_raw["raw_resid"] = raw_resid
                for gate in gates:
                    for shrink in shrinks:
                        exp = f"{variant}__{gate}__shrink{shrink:.2f}"
                        commodity_pred = apply_route_residual_to_commodity(commodity_base, route_raw, shrink, gate)
                        rows.append({"split": split, "dataset": dataset, "experiment": exp, **route_metric_row(route_target_df, commodity_pred, commodity_base)})

    split_df = pd.DataFrame(rows)
    board = weighted_board(rows)
    split_df.to_csv(RESULT_ROOT / "route_split_metrics.csv", index=False)
    board.to_csv(RESULT_ROOT / "route_weighted_metrics.csv", index=False)
    print(board.groupby("dataset").head(15).to_string(index=False))


if __name__ == "__main__":
    run()
