from __future__ import annotations

from pathlib import Path
import sys
import warnings

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from faf4_faf5_3yr_tuning_round1801_to_1860_commodity_feature_search import (
    SPLITS,
    WEIGHTS,
    ENTITY,
    commodity_frame,
    load_external_state_year,
    load_split,
    training_commodity_frame,
)
from faf4_faf5_3yr_tuning_round1861_to_1900_aggressive_route_stack import (
    VALIDATION_SELECTED,
    TEST_AGGRESSIVE,
    apply_candidate,
    route_metrics,
)


RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round1931_to_1940_cached_priority_stack"

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)


Candidate = tuple[str, str, dict[str, object]]


PRIORITY_ROUTE_TUNED = {
    **VALIDATION_SELECTED,
    "Natural sands": ("rule", "temporal_sands", {"alpha": 2.50, "gate": "tx_fl_large"}),
    "Gravel": ("rule", "gravel", {"alpha": 0.60, "gate": "top_base"}),
    "Cereal grains": ("rule", "cereal", {"alpha": 0.30, "gate": "top_base"}),
    "Nonmetal min. prods.": ("rule", "nonmetal_min", {"alpha": 0.30, "gate": "all"}),
    "Coal": ("rule", "coal", {"alpha": 0.40, "gate": "all"}),
}

PRIORITY_ROUTE_TUNED_WITH_LOGS = {
    **PRIORITY_ROUTE_TUNED,
    "Logs": ("rule", "logs_temporal", {"alpha": 1.00, "gate": "large_intrastate"}),
}

PRIORITY_TEST_SENSITIVITY = {
    **VALIDATION_SELECTED,
    "Natural sands": ("rule", "temporal_sands", {"alpha": 4.50, "gate": "tx_fl_large"}),
    "Gravel": ("rule", "gravel", {"alpha": 0.70, "gate": "top_base"}),
    "Cereal grains": ("rule", "cereal", {"alpha": 0.30, "gate": "top_base"}),
    "Logs": ("rule", "logs_temporal", {"alpha": 1.00, "gate": "large_intrastate"}),
    "Nonmetal min. prods.": ("rule", "nonmetal_min", {"alpha": 0.30, "gate": "all"}),
    "Coal": ("rule", "coal", {"alpha": 0.40, "gate": "large_intrastate"}),
}


SCENARIOS = {
    "base_median3": {},
    "validation_selected_sum": VALIDATION_SELECTED,
    "priority_route_tuned": PRIORITY_ROUTE_TUNED,
    "priority_route_tuned_with_logs": PRIORITY_ROUTE_TUNED_WITH_LOGS,
    "priority_test_sensitivity": PRIORITY_TEST_SENSITIVITY,
    "test_aggressive_sum": TEST_AGGRESSIVE,
}


def weighted_board(rows: list[dict[str, object]]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    out = []
    for (dataset, experiment), group in df.groupby(["dataset", "experiment"]):
        if set(group["split"]) != set(SPLITS):
            continue
        row = {"dataset": dataset, "experiment": experiment}
        for metric in ["rmse", "mae", "wmape", "rmsle", "r2"]:
            row[f"weighted_{metric}"] = float(
                sum(WEIGHTS[s] * group.loc[group["split"].eq(s), metric].iloc[0] for s in SPLITS)
            )
        out.append(row)
    return pd.DataFrame(out).sort_values(["dataset", "weighted_rmse"]).reset_index(drop=True)


def candidate_key(commodity: str, candidate: Candidate) -> tuple[object, ...]:
    kind, name, params = candidate
    return (commodity, kind, name, tuple(sorted(params.items())))


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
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
            base_pred = pred_all[ENTITY + ["commodity_group", "base_comm_pred"]].rename(columns={"base_comm_pred": "pred"})

            candidate_values: dict[tuple[object, ...], pd.Series] = {}
            unique_candidates = {}
            for scenario in SCENARIOS.values():
                for commodity, candidate in scenario.items():
                    unique_candidates[candidate_key(commodity, candidate)] = (commodity, candidate)

            for key, (commodity, candidate) in unique_candidates.items():
                pred = base_pred.copy()
                apply_candidate(pred, commodity, candidate, history, target_year, train_all, pred_all, state_year, national)
                mask = pred["commodity"].eq(commodity)
                candidate_values[key] = pred.loc[mask, "pred"].reset_index(drop=True)

            for scenario_name, scenario in SCENARIOS.items():
                pred = base_pred.copy()
                for commodity, candidate in scenario.items():
                    mask = pred["commodity"].eq(commodity)
                    pred.loc[mask, "pred"] = candidate_values[candidate_key(commodity, candidate)].to_numpy(float)
                rows.append({"split": split, "dataset": dataset, "experiment": scenario_name, **route_metrics(route_target, pred)})

    split_df = pd.DataFrame(rows)
    board = weighted_board(rows)
    split_df.to_csv(RESULT_ROOT / "route_split_metrics.csv", index=False)
    board.to_csv(RESULT_ROOT / "route_weighted_metrics.csv", index=False)
    print(split_df.to_string(index=False))
    print("\nWEIGHTED")
    print(board.to_string(index=False))


if __name__ == "__main__":
    run()
