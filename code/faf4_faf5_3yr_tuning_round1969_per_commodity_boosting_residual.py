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


RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round1969_per_commodity_boosting_residual"
RANDOM_STATE = 20260521
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)


def add_large_route_features(frame: pd.DataFrame, base_col: str = "base_comm_pred") -> pd.DataFrame:
    out = frame.copy()
    route_total = out.groupby(["target_year"] + ROUTE)[base_col].transform("sum")
    out["route_base_total"] = route_total
    out["route_base_rank_pct_local"] = route_total.groupby(out["target_year"]).rank(pct=True)
    out["comm_base_rank_pct_local"] = out.groupby("target_year")[base_col].rank(pct=True)
    out["is_intrastate"] = out["origin"].eq(out["destination"]).astype(float)
    out["large_route_gate_local"] = out["route_base_rank_pct_local"].ge(0.99).astype(float)
    out["large_comm_gate_local"] = out["comm_base_rank_pct_local"].ge(0.99).astype(float)
    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def feature_columns(frame: pd.DataFrame) -> list[str]:
    blocked = {
        "target",
        "log_residual",
        "target_year",
        "base_rank_pct",
        "route_base_rank_pct_local",
        "comm_base_rank_pct_local",
    }
    return [
        c
        for c in frame.columns
        if c not in blocked and c not in ENTITY and c != "commodity_group" and pd.api.types.is_numeric_dtype(frame[c])
    ]


def fit_one_commodity(train_c: pd.DataFrame, pred_c: pd.DataFrame, variant: str) -> np.ndarray:
    if len(train_c) < 120 or train_c["target"].sum() <= 0:
        return np.zeros(len(pred_c), dtype=float)
    cols = feature_columns(train_c)
    X_train = train_c[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    X_pred = pred_c[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    clip = 0.45 if "wide" in variant else 0.30
    y = train_c["log_residual"].clip(-clip, clip).to_numpy(float)
    if "routeheavy" in variant:
        weights = np.power(np.maximum(train_c["target"].to_numpy(float), 1.0), 0.35)
        weights *= 1.0 + 4.0 * train_c["large_route_gate_local"].to_numpy(float) + 2.0 * train_c["is_intrastate"].to_numpy(float)
        leaves = 9
        min_child = 10
        reg_lambda = 18.0
    else:
        weights = np.power(np.maximum(train_c["target"].to_numpy(float), 1.0), 0.20)
        leaves = 7
        min_child = 18
        reg_lambda = 28.0
    model = LGBMRegressor(
        objective="regression",
        n_estimators=120,
        learning_rate=0.025,
        num_leaves=leaves,
        max_depth=3,
        min_child_samples=min_child,
        subsample=0.88,
        colsample_bytree=0.86,
        reg_lambda=reg_lambda,
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbose=-1,
    )
    model.fit(X_train, y, sample_weight=weights)
    return np.clip(model.predict(X_pred), -clip, clip)


def fit_per_commodity_residuals(train: pd.DataFrame, pred: pd.DataFrame, variant: str) -> np.ndarray:
    raw = np.zeros(len(pred), dtype=float)
    for commodity, train_c in train.groupby("commodity", sort=False):
        pred_mask = pred["commodity"].eq(commodity).to_numpy()
        if not pred_mask.any():
            continue
        raw[pred_mask] = fit_one_commodity(train_c, pred.loc[pred_mask], variant)
    return raw


def prediction_gate(pred: pd.DataFrame, name: str) -> np.ndarray:
    if name == "all":
        return np.ones(len(pred), dtype=float)
    if name == "large_route":
        return pred["route_base_rank_pct_local"].ge(0.99).to_numpy(float)
    if name == "large_route_share05":
        return (pred["route_base_rank_pct_local"].ge(0.995) & pred["comm_share_of_route_base"].ge(0.05)).to_numpy(float)
    if name == "intrastate_large":
        return (pred["is_intrastate"].eq(1.0) & pred["route_base_rank_pct_local"].ge(0.99)).to_numpy(float)
    raise KeyError(name)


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


def commodity_error_summary(split: str, dataset: str, experiment: str, commodity_target: pd.DataFrame, commodity_pred: pd.DataFrame) -> pd.DataFrame:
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
    variants = ["percomm_lgbm_balanced", "percomm_lgbm_routeheavy_wide"]
    gates = ["all", "large_route", "large_route_share05", "intrastate_large"]
    shrinks = [0.0, 0.05, 0.10, 0.16, 0.24]
    rows = []
    summaries = []
    for split in SPLITS:
        raw = load_split(split)
        for dataset, history, route_target, commodity_target in [
            ("val", raw["train"], raw["val"], raw["val_commodity"]),
            ("test", pd.concat([raw["train"], raw["context"]], ignore_index=True), raw["test"], raw["test_commodity"]),
        ]:
            target_year = int(route_target["year"].iloc[0])
            train = add_large_route_features(training_commodity_frame(history, state_year, national))
            pred = add_large_route_features(commodity_frame(history, commodity_target[ENTITY], target_year, state_year, national))
            base_pred = pred[ENTITY + ["commodity_group", "base_comm_pred"]].copy()
            base_out = base_pred.rename(columns={"base_comm_pred": "pred"})
            rows.append({"split": split, "dataset": dataset, "experiment": "base_median3", **route_metric_row(route_target, base_out, base_pred)})
            for variant in variants:
                raw_resid = fit_per_commodity_residuals(train, pred, variant)
                for gate_name in gates:
                    gate = prediction_gate(pred, gate_name)
                    for shrink in shrinks:
                        exp = f"{variant}__{gate_name}__shrink{shrink:.2f}"
                        commodity_pred = apply_residual(pred, raw_resid, shrink, gate)
                        rows.append({"split": split, "dataset": dataset, "experiment": exp, **route_metric_row(route_target, commodity_pred, base_pred)})
                        if dataset == "val" and gate_name in {"all", "large_route_share05"} and shrink in {0.10, 0.16}:
                            summaries.append(commodity_error_summary(split, dataset, exp, commodity_target, commodity_pred))

    split_df = pd.DataFrame(rows)
    board = weighted_board(rows)
    split_df.to_csv(RESULT_ROOT / "route_split_metrics.csv", index=False)
    board.to_csv(RESULT_ROOT / "route_weighted_metrics.csv", index=False)
    if summaries:
        pd.concat(summaries, ignore_index=True).to_csv(RESULT_ROOT / "val_commodity_error_summary.csv", index=False)
    print(board.groupby("dataset").head(20).to_string(index=False))


if __name__ == "__main__":
    run()
