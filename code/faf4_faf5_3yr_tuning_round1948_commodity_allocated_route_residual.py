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
    ROUTE,
    SPLITS,
    WEIGHTS,
    ENTITY,
    commodity_frame,
    load_external_state_year,
    load_split,
    metrics,
    training_commodity_frame,
)
from faf4_faf5_3yr_tuning_round1861_to_1900_aggressive_route_stack import apply_candidate
from faf4_faf5_3yr_tuning_round1945_sparse_and_texas_refine import scenario_grid, apply_custom


RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round1948_commodity_allocated_route_residual"
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

Candidate = tuple[str, str, dict[str, object]]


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


def candidate_key(commodity: str, candidate: Candidate) -> tuple[object, ...]:
    def freeze(v):
        if isinstance(v, dict):
            return tuple((k, freeze(x)) for k, x in sorted(v.items()))
        if isinstance(v, list):
            return tuple(freeze(x) for x in v)
        if isinstance(v, tuple):
            return tuple(freeze(x) for x in v)
        return v

    return (commodity, candidate[0], candidate[1], freeze(candidate[2]))


def priority_waste_prediction(
    base_pred: pd.DataFrame,
    history: pd.DataFrame,
    target_year: int,
    train_all: pd.DataFrame,
    pred_all: pd.DataFrame,
    state_year: pd.DataFrame,
    national: pd.DataFrame,
) -> pd.DataFrame:
    scenario = dict(scenario_grid()["priority_waste_tx_ny"])
    unique = {candidate_key(c, cand): (c, cand) for c, cand in scenario.items()}
    values = {}
    for key, (commodity, candidate) in unique.items():
        pred_one = base_pred.copy()
        if candidate[0] == "custom":
            apply_custom(pred_one, base_pred, commodity, candidate, history, target_year, train_all, pred_all, state_year, national)
        else:
            apply_candidate(pred_one, commodity, candidate, history, target_year, train_all, pred_all, state_year, national)
        values[key] = pred_one.loc[pred_one["commodity"].eq(commodity), "pred"].to_numpy(float)

    pred = base_pred.copy()
    for commodity, candidate in scenario.items():
        mask = pred["commodity"].eq(commodity)
        pred.loc[mask, "pred"] = values[candidate_key(commodity, candidate)]
    return pred


def residual_routes() -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    down_routes = [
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
    up_routes = [("Florida", "Florida"), ("Georgia", "Georgia"), ("Maryland", "Maryland")]
    return down_routes, up_routes


def allocate_route_residual(
    pred: pd.DataFrame,
    down_scale: float,
    up_scale: float,
    allocation: str,
    min_share: float = 0.0,
    max_abs_resid_frac: float | None = None,
) -> pd.DataFrame:
    out = pred.copy()
    down_routes, up_routes = residual_routes()
    scale_map = {route: down_scale for route in down_routes}
    scale_map.update({route: up_scale for route in up_routes})

    route_totals = out.groupby(ROUTE)["pred"].transform("sum").replace(0.0, np.nan)
    out["_share"] = (out["pred"] / route_totals).fillna(0.0)
    out["_route_scale"] = 1.0
    for (origin, destination), scale in scale_map.items():
        mask = out["origin"].eq(origin) & out["destination"].eq(destination)
        out.loc[mask, "_route_scale"] = scale

    route_delta = (out["_route_scale"] - 1.0) * route_totals.fillna(0.0)
    if allocation == "all_share":
        weights = out["_share"].to_numpy(float)
    elif allocation == "top_share_only":
        weights = np.where(out["_share"].to_numpy(float) >= min_share, out["_share"].to_numpy(float), 0.0)
        norm = pd.Series(weights, index=out.index).groupby([out["origin"], out["destination"]]).transform("sum").replace(0.0, np.nan)
        weights = (pd.Series(weights, index=out.index) / norm).fillna(0.0).to_numpy(float)
    elif allocation == "sqrt_share":
        raw = np.sqrt(out["_share"].to_numpy(float))
        norm = pd.Series(raw, index=out.index).groupby([out["origin"], out["destination"]]).transform("sum").replace(0.0, np.nan)
        weights = (pd.Series(raw, index=out.index) / norm).fillna(0.0).to_numpy(float)
    else:
        raise KeyError(allocation)

    resid = route_delta.to_numpy(float) * weights
    if max_abs_resid_frac is not None:
        cap = np.maximum(out["pred"].to_numpy(float) * max_abs_resid_frac, 1.0)
        resid = np.clip(resid, -cap, cap)
    out["pred"] = np.clip(out["pred"].to_numpy(float) + resid, 0.0, None)
    return out.drop(columns=["_share", "_route_scale"])


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    rows = []

    scenario_params = []
    for down in [0.985, 0.990, 0.995]:
        for up in [1.005, 1.010, 1.015]:
            scenario_params.append((f"alloc_all_share_down_{down:.3f}_up_{up:.3f}", down, up, "all_share", 0.0, None))
            scenario_params.append((f"alloc_top_share_down_{down:.3f}_up_{up:.3f}", down, up, "top_share_only", 0.02, None))
            scenario_params.append((f"alloc_sqrt_share_down_{down:.3f}_up_{up:.3f}", down, up, "sqrt_share", 0.0, None))
            scenario_params.append((f"alloc_all_share_capped_down_{down:.3f}_up_{up:.3f}", down, up, "all_share", 0.0, 0.08))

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
            rows.append({"split": split, "dataset": dataset, "experiment": "priority_waste_tx_ny", **route_metrics(route_target, priority_pred, base_pred)})

            for name, down, up, allocation, min_share, cap in scenario_params:
                pred = allocate_route_residual(priority_pred, down, up, allocation, min_share, cap)
                rows.append({"split": split, "dataset": dataset, "experiment": name, **route_metrics(route_target, pred, base_pred)})

    split_df = pd.DataFrame(rows)
    board = weighted_board(rows)
    split_df.to_csv(RESULT_ROOT / "route_split_metrics.csv", index=False)
    board.to_csv(RESULT_ROOT / "route_weighted_metrics.csv", index=False)
    print(board.to_string(index=False))


if __name__ == "__main__":
    run()
