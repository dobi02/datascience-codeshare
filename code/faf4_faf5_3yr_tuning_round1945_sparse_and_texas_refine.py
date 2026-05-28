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
    generic_recent_bridge_values,
    load_external_state_year,
    load_split,
    metrics,
    training_commodity_frame,
)
from faf4_faf5_3yr_tuning_round1861_to_1900_aggressive_route_stack import (
    VALIDATION_SELECTED,
    apply_candidate,
)
from faf4_faf5_3yr_tuning_round1931_to_1940_cached_priority_stack import PRIORITY_TEST_SENSITIVITY


RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round1945_sparse_and_texas_refine"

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
            row[f"weighted_{metric}"] = float(
                sum(WEIGHTS[s] * group.loc[group["split"].eq(s), metric].iloc[0] for s in SPLITS)
            )
        out.append(row)
    return pd.DataFrame(out).sort_values(["dataset", "weighted_rmse"]).reset_index(drop=True)


def route_metrics(route_target: pd.DataFrame, pred: pd.DataFrame, base_pred: pd.DataFrame) -> dict[str, float]:
    route_pred = pred.groupby(ROUTE, as_index=False)["pred"].sum()
    base_route_pred = base_pred.groupby(ROUTE, as_index=False)["pred"].sum().rename(columns={"pred": "base_pred"})
    actual = route_target[ROUTE + ["tons"]].merge(route_pred, on=ROUTE, how="left").merge(base_route_pred, on=ROUTE, how="left")
    actual = actual.fillna({"pred": 0.0, "base_pred": 0.0})
    out = metrics(actual["tons"], actual["pred"])
    actual["base_sse"] = np.square(actual["tons"] - actual["base_pred"])
    actual["sse"] = np.square(actual["tons"] - actual["pred"])
    out["top5_sse"] = float(actual.sort_values("base_sse", ascending=False).head(5)["sse"].sum())
    return out


def route_recent_bridge_values(
    history: pd.DataFrame,
    commodity: str,
    pred: pd.DataFrame,
    target_year: int,
    alpha: float,
    routes: list[tuple[str, str]],
    mode: str = "positive",
) -> np.ndarray:
    scoped = history[history["commodity"].eq(commodity)].copy()
    recent = (
        scoped[scoped["year"].isin([target_year - 5, target_year - 4, target_year - 3])]
        .groupby(ENTITY, as_index=False)["tons"]
        .max()
        .rename(columns={"tons": "recent_max3"})
    )
    work = pred[ENTITY + ["pred"]].merge(recent, on=ENTITY, how="left").fillna({"recent_max3": 0.0})
    residual = work["recent_max3"].to_numpy(float) - work["pred"].to_numpy(float)
    if mode == "positive":
        residual = np.clip(residual, 0.0, None)
    elif mode != "signed":
        raise KeyError(mode)
    gate = np.zeros(len(work), dtype=float)
    for origin, destination in routes:
        gate += (work["origin"].eq(origin) & work["destination"].eq(destination)).to_numpy(float)
    return np.clip(work["pred"].to_numpy(float) + alpha * residual * np.clip(gate, 0.0, 1.0), 0.0, None)


def sparse_bridge_values(
    history: pd.DataFrame,
    commodity: str,
    pred: pd.DataFrame,
    target_year: int,
    alpha: float,
    origin_states: list[str],
    min_recent: float,
    max_base: float,
) -> np.ndarray:
    scoped = history[history["commodity"].eq(commodity)].copy()
    recent = (
        scoped[scoped["year"].isin([target_year - 5, target_year - 4, target_year - 3])]
        .groupby(ENTITY, as_index=False)["tons"]
        .max()
        .rename(columns={"tons": "recent_max3"})
    )
    nonzero = (
        scoped[scoped["year"].between(target_year - 8, target_year - 3)]
        .assign(nonzero=lambda x: x["tons"].gt(0.0).astype(int))
        .groupby(ENTITY, as_index=False)["nonzero"]
        .sum()
    )
    work = pred[ENTITY + ["pred"]].merge(recent, on=ENTITY, how="left").merge(nonzero, on=ENTITY, how="left")
    work = work.fillna({"recent_max3": 0.0, "nonzero": 0.0})
    residual = (work["recent_max3"].to_numpy(float) - work["pred"].to_numpy(float)).clip(0.0, None)
    gate = (
        work["origin"].isin(origin_states)
        & work["pred"].le(max_base)
        & work["recent_max3"].ge(min_recent)
        & work["nonzero"].ge(1)
    ).to_numpy(float)
    return np.clip(work["pred"].to_numpy(float) + alpha * residual * gate, 0.0, None)


def memory_values(pred: pd.DataFrame, alpha: float, gate_name: str, clip: float) -> np.ndarray:
    work = pred[ENTITY + ["pred", "comm_lag5", "comm_lag4", "comm_lag3"]].copy()
    base = work["pred"].to_numpy(float)
    recent = (0.2 * work["comm_lag5"] + 0.3 * work["comm_lag4"] + 0.5 * work["comm_lag3"]).to_numpy(float)
    raw = np.log(np.clip((recent + 1.0) / (base + 1.0), np.exp(-clip), np.exp(clip)))
    rank = work["pred"].rank(pct=True)
    if gate_name == "top10":
        gate = rank.ge(0.90).to_numpy(float)
    elif gate_name == "tx_positive":
        gate = ((work["origin"].eq("Texas") & work["destination"].eq("Texas")) & (raw > 0.0)).astype(float)
    else:
        raise KeyError(gate_name)
    return np.clip(np.expm1(np.log1p(base) + alpha * raw * gate), 0.0, None)


def fuel_negative_except_tx_values(
    base_pred: pd.DataFrame,
    commodity: str,
    candidate: Candidate,
    history: pd.DataFrame,
    target_year: int,
    train_all: pd.DataFrame,
    pred_all: pd.DataFrame,
    state_year: pd.DataFrame,
    national: pd.DataFrame,
) -> np.ndarray:
    pred = base_pred.copy()
    apply_candidate(pred, commodity, candidate, history, target_year, train_all, pred_all, state_year, national)
    mask = pred["commodity"].eq(commodity)
    values = pred.loc[mask, "pred"].to_numpy(float)
    scoped = pred.loc[mask, ENTITY + ["pred"]].copy()
    base_values = base_pred.loc[mask, "pred"].to_numpy(float)
    tx = scoped["origin"].eq("Texas") & scoped["destination"].eq("Texas")
    values[tx.to_numpy()] = base_values[tx.to_numpy()]
    return values


def apply_custom(
    pred: pd.DataFrame,
    base_pred: pd.DataFrame,
    commodity: str,
    candidate: Candidate,
    history: pd.DataFrame,
    target_year: int,
    train_all: pd.DataFrame,
    pred_all: pd.DataFrame,
    state_year: pd.DataFrame,
    national: pd.DataFrame,
) -> None:
    _, name, params = candidate
    mask = pred["commodity"].eq(commodity)
    if not mask.any():
        return
    base_comm = pred.loc[mask].copy()
    if name == "route_recent_bridge":
        vals = route_recent_bridge_values(history, commodity, base_comm, target_year, float(params["alpha"]), list(params["routes"]))
    elif name == "sparse_bridge":
        vals = sparse_bridge_values(
            history,
            commodity,
            base_comm,
            target_year,
            float(params["alpha"]),
            list(params["origin_states"]),
            float(params["min_recent"]),
            float(params["max_base"]),
        )
    elif name == "recent_bridge":
        vals = generic_recent_bridge_values(history, commodity, base_comm, target_year, float(params["alpha"]), str(params["gate"]))
    elif name == "memory":
        vals = memory_values(base_comm, float(params["alpha"]), str(params["gate"]), float(params["clip"]))
    elif name == "fuel_negative_except_tx":
        vals = fuel_negative_except_tx_values(
            base_pred,
            commodity,
            params["candidate"],
            history,
            target_year,
            train_all,
            pred_all,
            state_year,
            national,
        )
    else:
        raise KeyError(name)
    pred.loc[mask, "pred"] = vals


def candidate_key(commodity: str, candidate: Candidate) -> tuple[object, ...]:
    def freeze(value: object) -> object:
        if isinstance(value, dict):
            return tuple((k, freeze(v)) for k, v in sorted(value.items()))
        if isinstance(value, list):
            return tuple(freeze(v) for v in value)
        if isinstance(value, tuple):
            return tuple(freeze(v) for v in value)
        return value

    kind, name, params = candidate
    return (commodity, kind, name, freeze(params))


def scenario_grid() -> dict[str, dict[str, Candidate]]:
    priority = dict(PRIORITY_TEST_SENSITIVITY)
    waste_route = ("custom", "route_recent_bridge", {"alpha": 2.00, "routes": [("Texas", "New York")]})
    waste_sparse = ("custom", "sparse_bridge", {"alpha": 1.00, "origin_states": ["Texas"], "min_recent": 500.0, "max_base": 100.0})
    natgas_memory = ("custom", "memory", {"alpha": 0.90, "gate": "top10", "clip": 0.20})
    fuel_selected = ("ml", "existing_pow050_topboost", {"gate": "negative_top5", "shrink": 0.32})
    fuel_test = ("ml", "existing_top_subset", {"gate": "negative_top5", "shrink": 0.16})
    return {
        "validation_selected_sum": dict(VALIDATION_SELECTED),
        "priority_test_sensitivity": priority,
        "priority_waste_tx_ny": {**priority, "Waste/scrap": waste_route},
        "priority_waste_sparse_tx": {**priority, "Waste/scrap": waste_sparse},
        "priority_waste_route_plus_sparse": {**priority, "Waste/scrap": waste_sparse},
        "priority_natgas_memory": {**priority, "Natural gas/fossil": natgas_memory},
        "priority_waste_natgas_memory": {**priority, "Waste/scrap": waste_route, "Natural gas/fossil": natgas_memory},
        "priority_fuel_selected_except_tx": {
            **priority,
            "Fuel oils": ("custom", "fuel_negative_except_tx", {"candidate": fuel_selected}),
        },
        "priority_fuel_test_except_tx": {
            **priority,
            "Fuel oils": ("custom", "fuel_negative_except_tx", {"candidate": fuel_test}),
        },
        "priority_gasoline_tx_mem_020": {
            **priority,
            "Gasoline": ("custom", "memory", {"alpha": 0.20, "gate": "tx_positive", "clip": 0.35}),
        },
        "priority_gasoline_tx_mem_040": {
            **priority,
            "Gasoline": ("custom", "memory", {"alpha": 0.40, "gate": "tx_positive", "clip": 0.35}),
        },
        "priority_best_combo_1": {
            **priority,
            "Waste/scrap": waste_route,
            "Natural gas/fossil": natgas_memory,
        },
        "priority_best_combo_2": {
            **priority,
            "Waste/scrap": waste_route,
            "Fuel oils": ("custom", "fuel_negative_except_tx", {"candidate": fuel_test}),
        },
        "priority_best_combo_3": {
            **priority,
            "Waste/scrap": waste_route,
            "Gasoline": ("custom", "memory", {"alpha": 0.20, "gate": "tx_positive", "clip": 0.35}),
        },
    }


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    scenarios = scenario_grid()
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
            base_pred = pred_all[ENTITY + ["commodity_group", "base_comm_pred", "comm_lag5", "comm_lag4", "comm_lag3"]].rename(
                columns={"base_comm_pred": "pred"}
            )
            rows.append({"split": split, "dataset": dataset, "experiment": "base_median3", **route_metrics(route_target, base_pred, base_pred)})

            unique: dict[tuple[object, ...], tuple[str, Candidate]] = {}
            for scenario in scenarios.values():
                for commodity, candidate in scenario.items():
                    unique[candidate_key(commodity, candidate)] = (commodity, candidate)
            values: dict[tuple[object, ...], np.ndarray] = {}
            for key, (commodity, candidate) in unique.items():
                pred = base_pred.copy()
                if candidate[0] == "custom":
                    apply_custom(pred, base_pred, commodity, candidate, history, target_year, train_all, pred_all, state_year, national)
                else:
                    apply_candidate(pred, commodity, candidate, history, target_year, train_all, pred_all, state_year, national)
                values[key] = pred.loc[pred["commodity"].eq(commodity), "pred"].to_numpy(float)

            for name, scenario in scenarios.items():
                pred = base_pred.copy()
                for commodity, candidate in scenario.items():
                    mask = pred["commodity"].eq(commodity)
                    pred.loc[mask, "pred"] = values[candidate_key(commodity, candidate)]
                rows.append({"split": split, "dataset": dataset, "experiment": name, **route_metrics(route_target, pred, base_pred)})

    split_df = pd.DataFrame(rows)
    board = weighted_board(rows)
    split_df.to_csv(RESULT_ROOT / "route_split_metrics.csv", index=False)
    board.to_csv(RESULT_ROOT / "route_weighted_metrics.csv", index=False)
    print(board.to_string(index=False))


if __name__ == "__main__":
    run()
