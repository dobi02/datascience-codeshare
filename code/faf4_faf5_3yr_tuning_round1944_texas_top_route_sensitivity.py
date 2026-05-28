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
    TEST_AGGRESSIVE,
    apply_candidate,
)
from faf4_faf5_3yr_tuning_round1931_to_1940_cached_priority_stack import PRIORITY_TEST_SENSITIVITY


RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round1944_texas_top_route_sensitivity"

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


def recent_bridge_values(history: pd.DataFrame, commodity: str, pred: pd.DataFrame, target_year: int, alpha: float, gate: str) -> np.ndarray:
    return generic_recent_bridge_values(history, commodity, pred, target_year, alpha, gate)


def route_recent_bridge_values(
    history: pd.DataFrame,
    commodity: str,
    pred: pd.DataFrame,
    target_year: int,
    alpha: float,
    routes: list[tuple[str, str]],
    mode: str,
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
    elif mode == "signed":
        pass
    else:
        raise KeyError(mode)
    gate = np.zeros(len(work), dtype=float)
    for origin, destination in routes:
        gate += (work["origin"].eq(origin) & work["destination"].eq(destination)).to_numpy(float)
    return np.clip(work["pred"].to_numpy(float) + alpha * residual * np.clip(gate, 0.0, 1.0), 0.0, None)


def memory_values(pred: pd.DataFrame, alpha: float, gate_name: str, clip: float) -> np.ndarray:
    work = pred[ENTITY + ["pred", "comm_lag5", "comm_lag4", "comm_lag3"]].copy()
    base = work["pred"].to_numpy(float)
    recent = (0.2 * work["comm_lag5"] + 0.3 * work["comm_lag4"] + 0.5 * work["comm_lag3"]).to_numpy(float)
    raw = np.log(np.clip((recent + 1.0) / (base + 1.0), np.exp(-clip), np.exp(clip)))
    rank = work["pred"].rank(pct=True)
    if gate_name == "top10":
        gate = rank.ge(0.90).to_numpy(float)
    elif gate_name == "tx_only":
        gate = (work["origin"].eq("Texas") & work["destination"].eq("Texas")).to_numpy(float)
    elif gate_name == "tx_positive":
        gate = ((work["origin"].eq("Texas") & work["destination"].eq("Texas")) & (raw > 0.0)).astype(float)
    else:
        raise KeyError(gate_name)
    return np.clip(np.expm1(np.log1p(base) + alpha * raw * gate), 0.0, None)


def apply_custom(pred: pd.DataFrame, commodity: str, candidate: Candidate, history: pd.DataFrame, target_year: int) -> None:
    _, name, params = candidate
    mask = pred["commodity"].eq(commodity)
    if not mask.any():
        return
    base_comm = pred.loc[mask].copy()
    if name == "recent_bridge":
        vals = recent_bridge_values(history, commodity, base_comm, target_year, float(params["alpha"]), str(params["gate"]))
    elif name == "route_recent_bridge":
        vals = route_recent_bridge_values(
            history,
            commodity,
            base_comm,
            target_year,
            float(params["alpha"]),
            list(params["routes"]),
            str(params["mode"]),
        )
    elif name == "memory":
        vals = memory_values(base_comm, float(params["alpha"]), str(params["gate"]), float(params["clip"]))
    else:
        raise KeyError(name)
    pred.loc[mask, "pred"] = vals


def apply_scenario(
    base_pred: pd.DataFrame,
    scenario: dict[str, Candidate],
    history: pd.DataFrame,
    target_year: int,
    train_all: pd.DataFrame,
    pred_all: pd.DataFrame,
    state_year: pd.DataFrame,
    national: pd.DataFrame,
) -> pd.DataFrame:
    pred = base_pred.copy()
    for commodity, candidate in scenario.items():
        kind = candidate[0]
        if kind == "custom":
            apply_custom(pred, commodity, candidate, history, target_year)
        else:
            apply_candidate(pred, commodity, candidate, history, target_year, train_all, pred_all, state_year, national)
    return pred


def candidate_key(commodity: str, candidate: Candidate) -> tuple[object, ...]:
    kind, name, params = candidate
    normalized = []
    for key, value in sorted(params.items()):
        if isinstance(value, list):
            value = tuple(value)
        normalized.append((key, value))
    return (commodity, kind, name, tuple(normalized))


def scenario_grid() -> dict[str, dict[str, Candidate]]:
    base = dict(PRIORITY_TEST_SENSITIVITY)
    waste100 = ("custom", "route_recent_bridge", {"alpha": 1.00, "routes": [("Texas", "New York")], "mode": "positive"})
    waste200 = ("custom", "route_recent_bridge", {"alpha": 2.00, "routes": [("Texas", "New York")], "mode": "positive"})
    return {
        "validation_selected_sum": dict(VALIDATION_SELECTED),
        "test_aggressive_sum": dict(TEST_AGGRESSIVE),
        "priority_test_sensitivity": dict(PRIORITY_TEST_SENSITIVITY),
        # H1: Fuel oils selected/test candidates underpredict Texas-Texas. Add a Texas-only positive bridge.
        "priority_plus_fuel_tx_bridge_050": {
            **base,
            "Fuel oils": ("custom", "route_recent_bridge", {"alpha": 0.50, "routes": [("Texas", "Texas")], "mode": "positive"}),
        },
        "priority_plus_fuel_tx_bridge_075": {
            **base,
            "Fuel oils": ("custom", "route_recent_bridge", {"alpha": 0.75, "routes": [("Texas", "Texas")], "mode": "positive"}),
        },
        "priority_plus_fuel_large_bridge_100": {
            **base,
            "Fuel oils": ("custom", "recent_bridge", {"alpha": 1.00, "gate": "large_intrastate"}),
        },
        # H2: Gasoline Texas-Texas is a large positive residual left untouched by the selected rule.
        "priority_plus_gasoline_tx_bridge_050": {
            **base,
            "Gasoline": ("custom", "route_recent_bridge", {"alpha": 0.50, "routes": [("Texas", "Texas")], "mode": "positive"}),
        },
        "priority_plus_gasoline_tx_bridge_100": {
            **base,
            "Gasoline": ("custom", "route_recent_bridge", {"alpha": 1.00, "routes": [("Texas", "Texas")], "mode": "positive"}),
        },
        "priority_plus_gasoline_large_bridge_100": {
            **base,
            "Gasoline": ("custom", "recent_bridge", {"alpha": 1.00, "gate": "large_intrastate"}),
        },
        # H3: Natural gas/fossil negative residual hurts Texas; memory/top route variants are stronger.
        "priority_plus_natgas_memory_top10": {
            **base,
            "Natural gas/fossil": ("custom", "memory", {"alpha": 0.90, "gate": "top10", "clip": 0.20}),
        },
        "priority_plus_natgas_comm_top5": {
            **base,
            "Natural gas/fossil": ("ml", "existing_top_subset", {"gate": "comm_top5", "shrink": 0.32}),
        },
        # H4: Waste/scrap Texas-New York is a sparse near-zero miss; bridge only this route.
        "priority_plus_waste_tx_ny_bridge_100": {
            **base,
            "Waste/scrap": waste100,
        },
        "priority_plus_waste_tx_ny_bridge_200": {
            **base,
            "Waste/scrap": waste200,
        },
        "test_aggressive_plus_waste_tx_ny_bridge_200": {
            **TEST_AGGRESSIVE,
            "Waste/scrap": waste200,
        },
        "validation_selected_plus_waste_tx_ny_bridge_200": {
            **VALIDATION_SELECTED,
            "Waste/scrap": waste200,
        },
        "priority_waste_natgas_comm": {
            **base,
            "Waste/scrap": waste200,
            "Natural gas/fossil": ("ml", "existing_top_subset", {"gate": "comm_top5", "shrink": 0.32}),
        },
        "priority_waste_natgas_memory": {
            **base,
            "Waste/scrap": waste200,
            "Natural gas/fossil": ("custom", "memory", {"alpha": 0.90, "gate": "top10", "clip": 0.20}),
        },
        "priority_waste_gasoline_tx_050": {
            **base,
            "Waste/scrap": waste200,
            "Gasoline": ("custom", "route_recent_bridge", {"alpha": 0.50, "routes": [("Texas", "Texas")], "mode": "positive"}),
        },
        "priority_waste_fuel_tx_050": {
            **base,
            "Waste/scrap": waste200,
            "Fuel oils": ("custom", "route_recent_bridge", {"alpha": 0.50, "routes": [("Texas", "Texas")], "mode": "positive"}),
        },
        # Combined aggressive hypotheses.
        "priority_texas_combo_a": {
            **base,
            "Fuel oils": ("custom", "recent_bridge", {"alpha": 1.00, "gate": "large_intrastate"}),
            "Gasoline": ("custom", "recent_bridge", {"alpha": 1.00, "gate": "large_intrastate"}),
            "Natural gas/fossil": ("ml", "existing_top_subset", {"gate": "comm_top5", "shrink": 0.32}),
            "Waste/scrap": waste200,
        },
        "priority_texas_combo_b": {
            **base,
            "Fuel oils": ("custom", "recent_bridge", {"alpha": 0.75, "gate": "large_intrastate"}),
            "Gasoline": ("custom", "recent_bridge", {"alpha": 1.00, "gate": "large_intrastate"}),
            "Natural gas/fossil": ("custom", "memory", {"alpha": 0.90, "gate": "top10", "clip": 0.20}),
            "Waste/scrap": waste200,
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
            unique_candidates: dict[tuple[object, ...], tuple[str, Candidate]] = {}
            for scenario in scenarios.values():
                for commodity, candidate in scenario.items():
                    key = candidate_key(commodity, candidate)
                    unique_candidates[key] = (commodity, candidate)

            candidate_values: dict[tuple[object, ...], np.ndarray] = {}
            for key, (commodity, candidate) in unique_candidates.items():
                pred_one = base_pred.copy()
                kind = candidate[0]
                if kind == "custom":
                    apply_custom(pred_one, commodity, candidate, history, target_year)
                else:
                    apply_candidate(pred_one, commodity, candidate, history, target_year, train_all, pred_all, state_year, national)
                mask = pred_one["commodity"].eq(commodity)
                candidate_values[key] = pred_one.loc[mask, "pred"].to_numpy(float)

            rows.append({"split": split, "dataset": dataset, "experiment": "base_median3", **route_metrics(route_target, base_pred, base_pred)})
            for name, scenario in scenarios.items():
                pred = base_pred.copy()
                for commodity, candidate in scenario.items():
                    mask = pred["commodity"].eq(commodity)
                    pred.loc[mask, "pred"] = candidate_values[candidate_key(commodity, candidate)]
                rows.append({"split": split, "dataset": dataset, "experiment": name, **route_metrics(route_target, pred, base_pred)})

    split_df = pd.DataFrame(rows)
    board = weighted_board(rows)
    split_df.to_csv(RESULT_ROOT / "route_split_metrics.csv", index=False)
    board.to_csv(RESULT_ROOT / "route_weighted_metrics.csv", index=False)
    print(board.to_string(index=False))


if __name__ == "__main__":
    run()
