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
    ROUTE, SPLITS, WEIGHTS, ENTITY, commodity_frame, load_external_state_year,
    load_split, metrics, training_commodity_frame,
)
from faf4_faf5_3yr_tuning_round1948_commodity_allocated_route_residual import (
    priority_waste_prediction,
    allocate_route_residual,
)


RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round1949_sign_stable_route_alloc"
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)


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


def route_metrics(route_target: pd.DataFrame, pred: pd.DataFrame, base_pred: pd.DataFrame) -> dict[str, float]:
    route_pred = pred.groupby(ROUTE, as_index=False)["pred"].sum()
    base_route_pred = base_pred.groupby(ROUTE, as_index=False)["pred"].sum().rename(columns={"pred": "base_pred"})
    actual = route_target[ROUTE + ["tons"]].merge(route_pred, on=ROUTE, how="left").merge(base_route_pred, on=ROUTE, how="left").fillna(0.0)
    out = metrics(actual["tons"], actual["pred"])
    actual["base_sse"] = np.square(actual["tons"] - actual["base_pred"])
    actual["sse"] = np.square(actual["tons"] - actual["pred"])
    out["top5_sse"] = float(actual.sort_values("base_sse", ascending=False).head(5)["sse"].sum())
    return out


def apply_route_scale(pred: pd.DataFrame, scales: dict[tuple[str, str], float]) -> pd.DataFrame:
    out = pred.copy()
    for (origin, destination), scale in scales.items():
        mask = out["origin"].eq(origin) & out["destination"].eq(destination)
        out.loc[mask, "pred"] *= scale
    return out


BASE_DOWN = [
    ("Texas", "Texas"),
    ("Kansas", "Kansas"),
    ("Illinois", "Illinois"),
    ("Michigan", "Michigan"),
    ("Pennsylvania", "Pennsylvania"),
    ("Nebraska", "Nebraska"),
    ("Minnesota", "Minnesota"),
    ("Louisiana", "Louisiana"),
    ("Washington", "Washington"),
    ("Oregon", "Oregon"),
    ("California", "California"),
    ("Wisconsin", "Wisconsin"),
]
BASE_UP = [("Florida", "Florida"), ("Georgia", "Georgia"), ("Maryland", "Maryland")]

STABLE_DOWN_EXTRA = [
    ("Ohio", "Ohio"),
    ("Missouri", "Missouri"),
    ("Colorado", "Colorado"),
    ("Mississippi", "Mississippi"),
    ("Iowa", "Iowa"),
    ("Indiana", "Indiana"),
    ("West Virginia", "Virginia"),
    ("New York", "New York"),
    ("Maine", "Maine"),
]
STABLE_UP_EXTRA = [
    ("Texas", "New York"),
    ("New Mexico", "New Mexico"),
]


def scenario_scales() -> dict[str, dict[tuple[str, str], float]]:
    out = {}
    base = {r: 0.990 for r in BASE_DOWN}
    base.update({r: 1.010 for r in BASE_UP})
    out["base_alloc_0990_1010"] = base
    for extra_down in [0.995, 0.990, 0.985, 0.980]:
        scales = dict(base)
        scales.update({r: extra_down for r in STABLE_DOWN_EXTRA})
        out[f"base_plus_stable_down_{extra_down:.3f}"] = scales
    for core_down in [0.985, 0.988, 0.990, 0.992]:
        scales = {r: core_down for r in BASE_DOWN}
        scales.update({r: 1.010 for r in BASE_UP})
        scales.update({r: 0.990 for r in STABLE_DOWN_EXTRA})
        out[f"core_{core_down:.3f}_extra_0990"] = scales
    for up in [1.005, 1.010, 1.015, 1.020]:
        scales = dict(base)
        scales.update({r: up for r in STABLE_UP_EXTRA})
        out[f"base_plus_stable_up_{up:.3f}"] = scales
    for down in [0.990, 0.985]:
        for up in [1.010, 1.015]:
            scales = {r: down for r in BASE_DOWN}
            scales.update({r: 1.010 for r in BASE_UP})
            scales.update({r: 0.990 for r in STABLE_DOWN_EXTRA})
            scales.update({r: up for r in STABLE_UP_EXTRA})
            out[f"combo_core_{down:.3f}_extra_down_0990_up_{up:.3f}"] = scales
    return out


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    scenarios = scenario_scales()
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
            base_pred = pred_all[ENTITY + ["commodity_group", "base_comm_pred", "comm_lag5", "comm_lag4", "comm_lag3"]].rename(columns={"base_comm_pred": "pred"})
            priority_pred = priority_waste_prediction(base_pred, history, target_year, train_all, pred_all, state_year, national)
            for name, scales in scenarios.items():
                # This is still equivalent to commodity residual allocation because multiplying all commodity rows on a route
                # is the same as allocating route residual by predicted commodity share.
                pred = apply_route_scale(priority_pred, scales)
                rows.append({"split": split, "dataset": dataset, "experiment": name, **route_metrics(route_target, pred, base_pred)})

    split_df = pd.DataFrame(rows)
    board = weighted_board(rows)
    split_df.to_csv(RESULT_ROOT / "route_split_metrics.csv", index=False)
    board.to_csv(RESULT_ROOT / "route_weighted_metrics.csv", index=False)
    print(board.to_string(index=False))


if __name__ == "__main__":
    run()
