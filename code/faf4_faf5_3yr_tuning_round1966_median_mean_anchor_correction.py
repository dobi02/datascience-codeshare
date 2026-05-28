from __future__ import annotations

from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd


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
from faf4_faf5_3yr_tuning_round1952_low_priority_combo_search import base_current_best
from faf4_faf5_3yr_tuning_round1964_fast_high_route_anchor_blend import apply_stack


RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round1966_median_mean_anchor_correction"
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)


def route_metrics(route_target: pd.DataFrame, pred: pd.DataFrame, base_pred: pd.DataFrame) -> dict[str, float]:
    route_pred = pred.groupby(ROUTE, as_index=False)["pred"].sum()
    base_route_pred = base_pred.groupby(ROUTE, as_index=False)["pred"].sum().rename(columns={"pred": "base_pred"})
    actual = route_target[ROUTE + ["tons"]].merge(route_pred, on=ROUTE, how="left").merge(base_route_pred, on=ROUTE, how="left").fillna(0.0)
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


def median_mean_correct(pred: pd.DataFrame, route_q: float, share_min: float, alpha: float, mean_col: str, cap: float) -> pd.DataFrame:
    out = pred.copy()
    route_total = out.groupby(ROUTE)["pred"].transform("sum")
    route_rank = route_total.rank(pct=True)
    share = out["pred"] / route_total.replace(0.0, np.nan)
    mask = route_rank.ge(route_q) & out["origin"].eq(out["destination"]) & share.fillna(0.0).ge(share_min)
    delta = (out[mean_col] - out["comm_median3"]).clip(lower=-cap, upper=cap)
    out.loc[mask, "pred"] = (out.loc[mask, "pred"] + alpha * delta.loc[mask]).clip(lower=0.0)
    return out


def candidates() -> dict[str, tuple[float, float, float, str, float] | None]:
    out: dict[str, tuple[float, float, float, str, float] | None] = {"current_no_median_mean": None}
    for mean_col in ["comm_avg3", "comm_wmean3"]:
        for share_min in [0.05, 0.10]:
            for alpha in [0.10, 0.20, 0.35, 0.50]:
                out[f"{mean_col}_q995_share{share_min:.2f}_alpha{alpha:.2f}_cap5000"] = (0.995, share_min, alpha, mean_col, 5000.0)
                out[f"{mean_col}_q995_share{share_min:.2f}_alpha{alpha:.2f}_cap15000"] = (0.995, share_min, alpha, mean_col, 15000.0)
    return out


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    cand = candidates()
    rows = []
    for split in SPLITS:
        raw = load_split(split)
        for dataset, history, route_target, commodity_target in [
            ("val", raw["train"], raw["val"], raw["val_commodity"]),
            ("test", pd.concat([raw["train"], raw["context"]], ignore_index=True), raw["test"], raw["test_commodity"]),
        ]:
            target_year = int(route_target["year"].iloc[0])
            train_all = training_commodity_frame(history, state_year, national)
            pred_all = commodity_frame(history, commodity_target[ENTITY], target_year, state_year, national)
            base_pred = pred_all[
                ENTITY + ["commodity_group", "base_comm_pred", "comm_lag5", "comm_lag4", "comm_lag3", "comm_avg3", "comm_wmean3", "comm_median3"]
            ].rename(columns={"base_comm_pred": "pred"})
            prefix = base_current_best(base_pred, history, target_year, train_all, pred_all, state_year, national)
            for name, spec in cand.items():
                pred0 = prefix.copy() if spec is None else median_mean_correct(prefix, *spec)
                pred = apply_stack(pred0)
                rows.append({"split": split, "dataset": dataset, "experiment": name, **route_metrics(route_target, pred, base_pred)})

    split_df = pd.DataFrame(rows)
    board = weighted_board(rows)
    split_df.to_csv(RESULT_ROOT / "route_split_metrics.csv", index=False)
    board.to_csv(RESULT_ROOT / "route_weighted_metrics.csv", index=False)
    print(board.groupby("dataset").head(12).to_string(index=False))


if __name__ == "__main__":
    run()
