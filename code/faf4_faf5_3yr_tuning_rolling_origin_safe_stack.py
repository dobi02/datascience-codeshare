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
from faf4_faf5_3yr_tuning_round1861_to_1900_aggressive_route_stack import (
    VALIDATION_SELECTED,
    apply_candidate,
    weighted_board,
)


RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_rolling_origin_safe_stack"
MIN_INNER_YEARS = 1
MIN_ROUTE_RMSE_GAIN = 1e-6

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

Candidate = tuple[str, str, dict[str, object]]


def candidate_key(candidate: Candidate) -> str:
    kind, name, params = candidate
    suffix = "__".join(f"{k}_{v}" for k, v in sorted(params.items()))
    return f"{kind}__{name}__{suffix}"


def safe_library() -> dict[str, dict[str, Candidate | None]]:
    # The candidate families are fixed before this script scores any outer target.
    # Selection for each target year is done only from rolling backtests available
    # at that target's forecast origin.
    out: dict[str, dict[str, Candidate | None]] = {}
    for commodity, candidate in VALIDATION_SELECTED.items():
        out[commodity] = {"base": None, candidate_key(candidate): candidate}
    return out


def target_entities_from_history(history: pd.DataFrame, target_year: int) -> pd.DataFrame:
    years = [target_year - 5, target_year - 4, target_year - 3]
    entities = history[history["year"].isin(years)][ENTITY].drop_duplicates()
    if entities.empty:
        entities = history[ENTITY].drop_duplicates()
    return entities


def route_target_from_history(history: pd.DataFrame, target_year: int) -> pd.DataFrame:
    return (
        history[history["year"].eq(target_year)]
        .groupby(ROUTE + ["year"], as_index=False)["tons"]
        .sum()
    )


def route_rmse(route_target: pd.DataFrame, pred: pd.DataFrame) -> float:
    route_pred = pred.groupby(ROUTE, as_index=False)["pred"].sum()
    actual = route_target[ROUTE + ["tons"]].merge(route_pred, on=ROUTE, how="left").fillna({"pred": 0.0})
    return float(metrics(actual["tons"], actual["pred"])["rmse"])


def route_metric_row(split: str, dataset: str, experiment: str, route_target: pd.DataFrame, pred: pd.DataFrame) -> dict[str, object]:
    route_pred = pred.groupby(ROUTE, as_index=False)["pred"].sum()
    actual = route_target[ROUTE + ["tons"]].merge(route_pred, on=ROUTE, how="left").fillna({"pred": 0.0})
    return {"split": split, "dataset": dataset, "experiment": experiment, **metrics(actual["tons"], actual["pred"])}


def prediction_context(
    history: pd.DataFrame,
    target_year: int,
    state_year: pd.DataFrame,
    national: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    target_entities = target_entities_from_history(history, target_year)
    train_all = training_commodity_frame(history, state_year, national)
    pred_all = commodity_frame(history, target_entities, target_year, state_year, national)
    base_pred = pred_all[ENTITY + ["commodity_group", "base_comm_pred"]].rename(columns={"base_comm_pred": "pred"})
    return train_all, pred_all, base_pred


def apply_to_base(
    base_pred: pd.DataFrame,
    commodity: str,
    candidate: Candidate | None,
    history: pd.DataFrame,
    target_year: int,
    train_all: pd.DataFrame,
    pred_all: pd.DataFrame,
    state_year: pd.DataFrame,
    national: pd.DataFrame,
) -> pd.DataFrame:
    pred = base_pred.copy()
    if candidate is not None:
        apply_candidate(pred, commodity, candidate, history, target_year, train_all, pred_all, state_year, national)
    return pred


def build_candidate_predictions(
    history: pd.DataFrame,
    target_year: int,
    state_year: pd.DataFrame,
    national: pd.DataFrame,
    library: dict[str, dict[str, Candidate | None]],
) -> tuple[pd.DataFrame, dict[str, dict[str, pd.DataFrame]]]:
    train_all, pred_all, base_pred = prediction_context(history, target_year, state_year, national)
    preds: dict[str, dict[str, pd.DataFrame]] = {}
    available = set(base_pred["commodity"])
    for commodity, candidates in library.items():
        if commodity not in available:
            continue
        preds[commodity] = {}
        for name, candidate in candidates.items():
            cand_pred = apply_to_base(base_pred, commodity, candidate, history, target_year, train_all, pred_all, state_year, national)
            preds[commodity][name] = cand_pred[cand_pred["commodity"].eq(commodity)][ENTITY + ["commodity_group", "pred"]].copy()
    return base_pred, preds


def replace_commodity(stack: pd.DataFrame, commodity_pred: pd.DataFrame, commodity: str) -> pd.DataFrame:
    return pd.concat([stack[~stack["commodity"].eq(commodity)], commodity_pred], ignore_index=True)


def stack_from_selection(
    base_pred: pd.DataFrame,
    candidate_preds: dict[str, dict[str, pd.DataFrame]],
    selected: dict[str, str],
) -> pd.DataFrame:
    stack = base_pred.copy()
    for commodity, name in selected.items():
        if name != "base" and commodity in candidate_preds and name in candidate_preds[commodity]:
            stack = replace_commodity(stack, candidate_preds[commodity][name], commodity)
    return stack


def internal_years(history: pd.DataFrame) -> list[int]:
    min_year = int(history["year"].min())
    max_year = int(history["year"].max())
    years = []
    for year in range(min_year + 8, max_year + 1):
        if year - 3 >= min_year + 5:
            years.append(year)
    return years


def mean_internal_rmse(
    inner_items: list[tuple[int, pd.DataFrame, pd.DataFrame, dict[str, dict[str, pd.DataFrame]]]],
    selected: dict[str, str],
) -> float:
    values = []
    for _, route_target, base_pred, candidate_preds in inner_items:
        pred = stack_from_selection(base_pred, candidate_preds, selected)
        values.append(route_rmse(route_target, pred))
    return float(np.mean(values)) if values else float("inf")


def select_from_history(
    split: str,
    dataset: str,
    history: pd.DataFrame,
    state_year: pd.DataFrame,
    national: pd.DataFrame,
    library: dict[str, dict[str, Candidate | None]],
) -> tuple[dict[str, str], list[dict[str, object]], list[dict[str, object]]]:
    years = internal_years(history)
    inner_items = []
    audit_rows = []
    for year in years:
        history_cut = history[history["year"].le(year - 3)].copy()
        route_target = route_target_from_history(history, year)
        if history_cut.empty or route_target.empty:
            continue
        base_pred, candidate_preds = build_candidate_predictions(history_cut, year, state_year, national, library)
        inner_items.append((year, route_target, base_pred, candidate_preds))
        audit_rows.append(
            {
                "split": split,
                "dataset": dataset,
                "inner_target_year": year,
                "inner_max_feature_year": int(history_cut["year"].max()),
                "passes_cutoff": int(history_cut["year"].max()) <= year - 3,
            }
        )

    selected = {commodity: "base" for commodity in library}
    rows: list[dict[str, object]] = []
    if len(inner_items) < MIN_INNER_YEARS:
        return selected, rows, audit_rows

    current = mean_internal_rmse(inner_items, selected)
    while True:
        best = None
        for commodity, candidates in library.items():
            current_name = selected.get(commodity, "base")
            for name in candidates:
                if name == current_name:
                    continue
                trial = dict(selected)
                trial[commodity] = name
                score = mean_internal_rmse(inner_items, trial)
                gain = current - score
                if best is None or gain > best["gain"]:
                    best = {"commodity": commodity, "candidate": name, "score": score, "gain": gain}
        if best is None or float(best["gain"]) <= MIN_ROUTE_RMSE_GAIN:
            break
        selected[str(best["commodity"])] = str(best["candidate"])
        rows.append(
            {
                "split": split,
                "dataset": dataset,
                "step": len(rows) + 1,
                "commodity": best["commodity"],
                "candidate": best["candidate"],
                "previous_inner_rmse": current,
                "new_inner_rmse": best["score"],
                "gain": best["gain"],
                "inner_years": ",".join(str(item[0]) for item in inner_items),
                "selection_source": "rolling_origin_history_only",
            }
        )
        current = float(best["score"])
    return selected, rows, audit_rows


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    library = safe_library()
    route_rows: list[dict[str, object]] = []
    selection_rows: list[dict[str, object]] = []
    audit_rows: list[dict[str, object]] = []

    for split in SPLITS:
        raw = load_split(split)
        for dataset, history, route_target in [
            ("val", raw["train"], raw["val"]),
            ("test", pd.concat([raw["train"], raw["context"]], ignore_index=True), raw["test"]),
        ]:
            target_year = int(route_target["year"].iloc[0])
            selected, select_rows, inner_audit = select_from_history(split, dataset, history, state_year, national, library)
            selection_rows.extend(select_rows)
            audit_rows.extend(inner_audit)

            base_pred, candidate_preds = build_candidate_predictions(history, target_year, state_year, national, library)
            stack_pred = stack_from_selection(base_pred, candidate_preds, selected)
            route_rows.append(route_metric_row(split, dataset, "base_median3_history_grid", route_target, base_pred))
            route_rows.append(route_metric_row(split, dataset, "rolling_origin_safe_sum", route_target, stack_pred))
            audit_rows.append(
                {
                    "split": split,
                    "dataset": dataset,
                    "outer_target_year": target_year,
                    "outer_max_feature_year": int(history["year"].max()),
                    "passes_cutoff": int(history["year"].max()) <= target_year - 3,
                    "selection_source": "rolling_origin_history_only",
                    "prediction_grid": "history_input_window_entities",
                }
            )

    route_df = pd.DataFrame(route_rows)
    selection_df = pd.DataFrame(selection_rows)
    audit_df = pd.DataFrame(audit_rows)
    board = weighted_board(route_rows)
    route_df.to_csv(RESULT_ROOT / "route_split_metrics.csv", index=False)
    board.to_csv(RESULT_ROOT / "route_weighted_metrics.csv", index=False)
    selection_df.to_csv(RESULT_ROOT / "rolling_origin_selection.csv", index=False)
    audit_df.to_csv(RESULT_ROOT / "leakage_audit.csv", index=False)

    print("ROUTE WEIGHTED METRICS")
    print(board.to_string(index=False))
    print("\nSELECTION")
    print(selection_df.to_string(index=False))
    print("\nLEAKAGE AUDIT")
    print(audit_df.to_string(index=False))


if __name__ == "__main__":
    run()
