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
    training_commodity_frame,
)


RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round1967_clean_boosting_residual"
RANDOM_STATE = 20260521
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)


def add_codes(train: pd.DataFrame, pred: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = train.copy()
    pred = pred.copy()
    commodities = pd.Index(pd.concat([train["commodity"], pred["commodity"]], ignore_index=True).astype(str).unique()).sort_values()
    groups = pd.Index(pd.concat([train["commodity_group"], pred["commodity_group"]], ignore_index=True).astype(str).unique()).sort_values()
    train["commodity_code"] = train["commodity"].astype(str).map({v: i for i, v in enumerate(commodities)}).astype(float)
    pred["commodity_code"] = pred["commodity"].astype(str).map({v: i for i, v in enumerate(commodities)}).astype(float)
    train["commodity_group_code"] = train["commodity_group"].astype(str).map({v: i for i, v in enumerate(groups)}).astype(float)
    pred["commodity_group_code"] = pred["commodity_group"].astype(str).map({v: i for i, v in enumerate(groups)}).astype(float)
    return train, pred


def feature_columns(frame: pd.DataFrame) -> list[str]:
    blocked = {
        "target",
        "log_residual",
        "target_year",
        "route_base_rank_pct_train",
        "comm_base_rank_pct_train",
        "large_route_gate_train",
        "large_comm_gate_train",
        "large_any_gate_train",
    }
    return [
        c
        for c in frame.columns
        if c not in blocked and c not in ENTITY and c != "commodity_group" and pd.api.types.is_numeric_dtype(frame[c])
    ]


def add_weight_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    route_total = out.groupby(["target_year"] + ROUTE)["base_comm_pred"].transform("sum")
    out["route_base_rank_pct_train"] = route_total.groupby(out["target_year"]).rank(pct=True)
    out["comm_base_rank_pct_train"] = out.groupby("target_year")["base_comm_pred"].rank(pct=True)
    out["large_route_gate_train"] = out["route_base_rank_pct_train"].ge(0.99).astype(float)
    out["large_comm_gate_train"] = out["comm_base_rank_pct_train"].ge(0.99).astype(float)
    out["large_any_gate_train"] = np.maximum(out["large_route_gate_train"], out["large_comm_gate_train"])
    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def prediction_gates(pred: pd.DataFrame) -> dict[str, np.ndarray]:
    route_total = pred.groupby(ROUTE)["base_comm_pred"].transform("sum")
    route_rank = route_total.rank(pct=True)
    share = pred["base_comm_pred"] / route_total.replace(0.0, np.nan)
    return {
        "all": np.ones(len(pred), dtype=float),
        "route_q99": route_rank.ge(0.99).to_numpy(float),
        "route_q995_share05": (route_rank.ge(0.995) & share.fillna(0.0).ge(0.05)).to_numpy(float),
        "large_or_instability": np.maximum(route_rank.ge(0.99).to_numpy(float), pred["commodity_instability_gate"].to_numpy(float).clip(0.0, 1.0)),
    }


def fit_lgbm(train: pd.DataFrame, pred: pd.DataFrame, variant: str) -> np.ndarray:
    train, pred = add_codes(add_weight_features(train), pred.copy())
    cols = feature_columns(train)
    X_train = train[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    X_pred = pred[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    clip = 0.45 if "wide" in variant else 0.30
    y = train["log_residual"].clip(-clip, clip).to_numpy(float)
    base_weight = np.power(np.maximum(train["target"].to_numpy(float), 1.0), 0.35)
    if "routeheavy" in variant:
        weights = base_weight * (1.0 + 3.0 * train["large_route_gate_train"].to_numpy(float) + 2.0 * train["large_comm_gate_train"].to_numpy(float))
        min_child = 28
        leaves = 15
    elif "balanced" in variant:
        weights = np.power(np.maximum(train["target"].to_numpy(float), 1.0), 0.20)
        min_child = 45
        leaves = 11
    else:
        weights = base_weight
        min_child = 36
        leaves = 13
    model = LGBMRegressor(
        objective="regression",
        n_estimators=220,
        learning_rate=0.018,
        num_leaves=leaves,
        max_depth=4,
        min_child_samples=min_child,
        subsample=0.86,
        colsample_bytree=0.82,
        reg_lambda=18.0,
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbose=-1,
    )
    model.fit(X_train, y, sample_weight=weights)
    return np.clip(model.predict(X_pred), -clip, clip)


def fit_group_lgbm(train: pd.DataFrame, pred: pd.DataFrame, variant: str) -> np.ndarray:
    train, pred = add_codes(add_weight_features(train), pred.copy())
    cols = feature_columns(train)
    raw = np.zeros(len(pred), dtype=float)
    fallback = fit_lgbm(train, pred, "global_balanced")
    for group_name, group_train in train.groupby("commodity_group"):
        pred_mask = pred["commodity_group"].eq(group_name).to_numpy()
        if len(group_train) < 500 or not pred_mask.any():
            raw[pred_mask] = fallback[pred_mask]
            continue
        X_train = group_train[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        X_pred = pred.loc[pred_mask, cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        clip = 0.35
        y = group_train["log_residual"].clip(-clip, clip).to_numpy(float)
        weights = np.power(np.maximum(group_train["target"].to_numpy(float), 1.0), 0.30)
        if "routeheavy" in variant:
            weights = weights * (1.0 + 3.0 * group_train["large_route_gate_train"].to_numpy(float))
        model = LGBMRegressor(
            objective="regression",
            n_estimators=160,
            learning_rate=0.020,
            num_leaves=9,
            max_depth=3,
            min_child_samples=30,
            subsample=0.88,
            colsample_bytree=0.86,
            reg_lambda=24.0,
            random_state=RANDOM_STATE,
            n_jobs=1,
            verbose=-1,
        )
        model.fit(X_train, y, sample_weight=weights)
        raw[pred_mask] = np.clip(model.predict(X_pred), -clip, clip)
    return raw


def apply_residual(pred: pd.DataFrame, raw_resid: np.ndarray, shrink: float, gate: np.ndarray) -> pd.DataFrame:
    out = pred[ENTITY + ["commodity_group", "base_comm_pred"]].copy()
    values = np.expm1(np.log1p(out["base_comm_pred"].to_numpy(float).clip(min=0.0)) + shrink * raw_resid * gate)
    cap = np.maximum(3.0 * out["base_comm_pred"].to_numpy(float) + 100.0, 1000.0)
    out["pred"] = np.clip(np.nan_to_num(values, nan=0.0, posinf=1e12, neginf=0.0), 0.0, cap)
    return out[ENTITY + ["commodity_group", "pred"]]


def route_metric_row(route_target: pd.DataFrame, commodity_pred: pd.DataFrame, base_pred: pd.DataFrame) -> dict[str, float]:
    route_pred = commodity_pred.groupby(ROUTE, as_index=False)["pred"].sum()
    base_route = base_pred.groupby(ROUTE, as_index=False)["base_comm_pred"].sum().rename(columns={"base_comm_pred": "base_pred"})
    actual = route_target[ROUTE + ["tons"]].merge(route_pred, on=ROUTE, how="left").merge(base_route, on=ROUTE, how="left").fillna(0.0)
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


def commodity_summary(split: str, dataset: str, experiment: str, commodity_target: pd.DataFrame, commodity_pred: pd.DataFrame) -> pd.DataFrame:
    actual = commodity_target.merge(commodity_pred[ENTITY + ["pred"]], on=ENTITY, how="left").fillna({"pred": 0.0})
    actual["err"] = actual["pred"] - actual["tons"]
    actual["sse"] = np.square(actual["err"])
    out = actual.groupby("commodity", as_index=False).agg(
        rows=("tons", "size"),
        sse=("sse", "sum"),
        mean_err=("err", "mean"),
        max_abs_err=("err", lambda x: float(x.abs().max())),
    )
    out["split"] = split
    out["dataset"] = dataset
    out["experiment"] = experiment
    return out[["experiment", "split", "dataset", "commodity", "rows", "sse", "mean_err", "max_abs_err"]]


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    model_variants = ["global_balanced", "global_routeheavy_wide", "group_balanced", "group_routeheavy"]
    shrinks = [0.05, 0.10, 0.16, 0.24, 0.32]
    rows = []
    breakdowns = []
    for split in SPLITS:
        raw = load_split(split)
        for dataset, history, route_target, commodity_target in [
            ("val", raw["train"], raw["val"], raw["val_commodity"]),
            ("test", pd.concat([raw["train"], raw["context"]], ignore_index=True), raw["test"], raw["test_commodity"]),
        ]:
            target_year = int(route_target["year"].iloc[0])
            train = training_commodity_frame(history, state_year, national)
            pred = commodity_frame(history, commodity_target[ENTITY], target_year, state_year, national)
            base_pred = pred[ENTITY + ["commodity_group", "base_comm_pred"]].copy()
            base_out = base_pred.rename(columns={"base_comm_pred": "pred"})
            rows.append({"split": split, "dataset": dataset, "experiment": "base_median3", **route_metric_row(route_target, base_out, base_pred)})
            raw_cache: dict[str, np.ndarray] = {}
            for model_name in model_variants:
                raw_cache[model_name] = fit_group_lgbm(train, pred, model_name) if model_name.startswith("group") else fit_lgbm(train, pred, model_name)
            gates = prediction_gates(pred)
            for model_name, raw_resid in raw_cache.items():
                for gate_name, gate in gates.items():
                    for shrink in shrinks:
                        exp = f"{model_name}__{gate_name}__shrink{shrink:.2f}"
                        commodity_pred = apply_residual(pred, raw_resid, shrink, gate)
                        rows.append({"split": split, "dataset": dataset, "experiment": exp, **route_metric_row(route_target, commodity_pred, base_pred)})
                        if dataset == "val" and shrink in {0.10, 0.24} and gate_name in {"all", "route_q995_share05"}:
                            breakdowns.append(commodity_summary(split, dataset, exp, commodity_target, commodity_pred))

    split_df = pd.DataFrame(rows)
    board = weighted_board(rows)
    split_df.to_csv(RESULT_ROOT / "route_split_metrics.csv", index=False)
    board.to_csv(RESULT_ROOT / "route_weighted_metrics.csv", index=False)
    if breakdowns:
        pd.concat(breakdowns, ignore_index=True).to_csv(RESULT_ROOT / "val_commodity_error_summary.csv", index=False)
    print(board.groupby("dataset").head(15).to_string(index=False))


if __name__ == "__main__":
    run()
