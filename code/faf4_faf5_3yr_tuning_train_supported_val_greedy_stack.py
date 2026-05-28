from __future__ import annotations

from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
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


RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_train_supported_val_greedy_stack"
MIN_ROUTE_RMSE_GAIN = 1e-6
MIN_TRAIN_SUPPORT_GAIN = 0.0

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

Candidate = tuple[str, str, dict[str, object]]


def candidate_key(candidate: Candidate) -> str:
    kind, name, params = candidate
    suffix = "__".join(f"{k}_{v}" for k, v in sorted(params.items()))
    return f"{kind}__{name}__{suffix}"


def alpha_grid(alpha: float) -> list[float]:
    vals = {alpha}
    for mult in [0.75, 0.875, 1.125, 1.25]:
        vals.add(round(alpha * mult, 4))
    return sorted(v for v in vals if v > 0.0)


def shrink_grid(shrink: float) -> list[float]:
    vals = {shrink, 0.08, 0.12, 0.16, 0.24, 0.32}
    return sorted(v for v in vals if v > 0.0)


def library_for(selected: Candidate) -> dict[str, Candidate | None]:
    kind, name, params = selected
    out: dict[str, Candidate | None] = {"base": None}
    if kind == "rule":
        for alpha in alpha_grid(float(params["alpha"])):
            candidate = (kind, name, {**params, "alpha": alpha})
            out[candidate_key(candidate)] = candidate
    elif kind == "ml":
        for shrink in shrink_grid(float(params["shrink"])):
            candidate = (kind, name, {**params, "shrink": shrink})
            out[candidate_key(candidate)] = candidate
    else:
        raise KeyError(selected)
    return out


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
    target_entities: pd.DataFrame,
    target_year: int,
    state_year: pd.DataFrame,
    national: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_all = training_commodity_frame(history, state_year, national)
    pred_all = commodity_frame(history, target_entities[ENTITY], target_year, state_year, national)
    base_pred = pred_all[ENTITY + ["commodity_group", "base_comm_pred"]].rename(columns={"base_comm_pred": "pred"})
    return train_all, pred_all, base_pred


def try_apply_candidate(
    base_pred: pd.DataFrame,
    commodity: str,
    candidate: Candidate | None,
    history: pd.DataFrame,
    target_year: int,
    train_all: pd.DataFrame,
    pred_all: pd.DataFrame,
    state_year: pd.DataFrame,
    national: pd.DataFrame,
) -> pd.DataFrame | None:
    pred = base_pred.copy()
    if candidate is None:
        return pred
    try:
        apply_candidate(pred, commodity, candidate, history, target_year, train_all, pred_all, state_year, national)
    except (KeyError, ValueError, IndexError):
        return None
    return pred


def build_candidate_predictions(
    history: pd.DataFrame,
    target_entities: pd.DataFrame,
    target_year: int,
    state_year: pd.DataFrame,
    national: pd.DataFrame,
    allowed: dict[str, set[str]] | None = None,
) -> tuple[pd.DataFrame, dict[str, dict[str, pd.DataFrame]]]:
    train_all, pred_all, base_pred = prediction_context(history, target_entities, target_year, state_year, national)
    preds: dict[str, dict[str, pd.DataFrame]] = {}
    available = set(base_pred["commodity"])
    for commodity, selected in VALIDATION_SELECTED.items():
        if commodity not in available:
            continue
        preds[commodity] = {}
        for name, candidate in library_for(selected).items():
            if allowed is not None and name not in allowed.get(commodity, {"base"}):
                continue
            cand_pred = try_apply_candidate(base_pred, commodity, candidate, history, target_year, train_all, pred_all, state_year, national)
            if cand_pred is None:
                continue
            preds[commodity][name] = cand_pred[cand_pred["commodity"].eq(commodity)][ENTITY + ["commodity_group", "pred"]].copy()
    return base_pred, preds


def replace_commodity(stack: pd.DataFrame, commodity_pred: pd.DataFrame, commodity: str) -> pd.DataFrame:
    return pd.concat([stack[~stack["commodity"].eq(commodity)], commodity_pred], ignore_index=True)


def greedy_select(
    route_target: pd.DataFrame,
    base_pred: pd.DataFrame,
    candidate_preds: dict[str, dict[str, pd.DataFrame]],
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    stack = base_pred.copy()
    selected: dict[str, str] = {}
    rows: list[dict[str, object]] = []
    current_rmse = route_rmse(route_target, stack)
    while True:
        best = None
        for commodity, by_name in candidate_preds.items():
            current_name = selected.get(commodity, "base")
            for name, comm_pred in by_name.items():
                if name == current_name:
                    continue
                trial = replace_commodity(stack, comm_pred, commodity)
                trial_rmse = route_rmse(route_target, trial)
                gain = current_rmse - trial_rmse
                if best is None or gain > best["gain"]:
                    best = {"commodity": commodity, "candidate": name, "rmse": trial_rmse, "gain": gain, "pred": trial}
        if best is None or float(best["gain"]) <= MIN_ROUTE_RMSE_GAIN:
            break
        stack = best["pred"]
        selected[str(best["commodity"])] = str(best["candidate"])
        rows.append(
            {
                "step": len(rows) + 1,
                "commodity": best["commodity"],
                "candidate": best["candidate"],
                "previous_rmse": current_rmse,
                "new_rmse": best["rmse"],
                "gain": best["gain"],
            }
        )
        current_rmse = float(best["rmse"])
    return stack, rows


def stack_from_selection(
    base_pred: pd.DataFrame,
    candidate_preds: dict[str, dict[str, pd.DataFrame]],
    selection_rows: list[dict[str, object]],
) -> pd.DataFrame:
    stack = base_pred.copy()
    chosen = {str(row["commodity"]): str(row["candidate"]) for row in selection_rows}
    for commodity, candidate in chosen.items():
        if commodity in candidate_preds and candidate in candidate_preds[commodity]:
            stack = replace_commodity(stack, candidate_preds[commodity][candidate], commodity)
    return stack


def inner_years(train_history: pd.DataFrame) -> list[int]:
    min_year = int(train_history["year"].min())
    max_year = int(train_history["year"].max())
    return [year for year in range(min_year + 7, max_year + 1) if year - 3 >= min_year + 4]


def train_supported_candidates(
    split: str,
    train_history: pd.DataFrame,
    state_year: pd.DataFrame,
    national: pd.DataFrame,
) -> tuple[dict[str, set[str]], pd.DataFrame]:
    rows: list[dict[str, object]] = []
    years = inner_years(train_history)
    for year in years:
        history = train_history[train_history["year"].le(year - 3)].copy()
        target = train_history[train_history["year"].eq(year)].groupby(ROUTE + ["year"], as_index=False)["tons"].sum()
        entities = train_history[train_history["year"].eq(year)][ENTITY].drop_duplicates()
        if history.empty or target.empty or entities.empty:
            continue
        base_pred, candidate_preds = build_candidate_predictions(history, entities, year, state_year, national)
        base_score = route_rmse(target, base_pred)
        for commodity, by_name in candidate_preds.items():
            for name, comm_pred in by_name.items():
                if name == "base":
                    continue
                trial = replace_commodity(base_pred, comm_pred, commodity)
                rmse = route_rmse(target, trial)
                rows.append(
                    {
                        "split": split,
                        "inner_year": year,
                        "commodity": commodity,
                        "candidate": name,
                        "base_rmse": base_score,
                        "candidate_rmse": rmse,
                        "gain": base_score - rmse,
                        "selection_stage": "train_inner_support",
                    }
                )
    score_df = pd.DataFrame(rows)
    allowed = {commodity: {"base"} for commodity in VALIDATION_SELECTED}
    if score_df.empty:
        return allowed, score_df
    grouped = (
        score_df.groupby(["commodity", "candidate"], as_index=False)
        .agg(mean_gain=("gain", "mean"), min_gain=("gain", "min"), years=("inner_year", lambda s: ",".join(str(int(v)) for v in sorted(set(s)))))
    )
    for _, row in grouped.iterrows():
        if float(row["mean_gain"]) > MIN_TRAIN_SUPPORT_GAIN:
            allowed.setdefault(str(row["commodity"]), {"base"}).add(str(row["candidate"]))
    grouped["allowed"] = grouped.apply(lambda r: str(r["candidate"]) in allowed.get(str(r["commodity"]), set()), axis=1)
    return allowed, grouped


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    route_rows: list[dict[str, object]] = []
    selection_rows: list[dict[str, object]] = []
    support_parts: list[pd.DataFrame] = []
    audit_rows: list[dict[str, object]] = []

    for split in SPLITS:
        raw = load_split(split)
        allowed, support = train_supported_candidates(split, raw["train"], state_year, national)
        if not support.empty:
            support_parts.append(support)

        val_year = int(raw["val"]["year"].iloc[0])
        val_base, val_candidates = build_candidate_predictions(raw["train"], raw["val_commodity"], val_year, state_year, national, allowed)
        val_stack, split_selection = greedy_select(raw["val"], val_base, val_candidates)
        for row in split_selection:
            selection_rows.append({"split": split, **row})
        route_rows.append(route_metric_row(split, "val", "base_median3", raw["val"], val_base))
        route_rows.append(route_metric_row(split, "val", "train_supported_val_greedy_sum", raw["val"], val_stack))

        test_year = int(raw["test"]["year"].iloc[0])
        test_history = pd.concat([raw["train"], raw["context"]], ignore_index=True)
        test_base, test_candidates = build_candidate_predictions(test_history, raw["test_commodity"], test_year, state_year, national, allowed)
        test_stack = stack_from_selection(test_base, test_candidates, split_selection)
        route_rows.append(route_metric_row(split, "test", "base_median3", raw["test"], test_base))
        route_rows.append(route_metric_row(split, "test", "train_supported_val_greedy_sum", raw["test"], test_stack))

        for dataset, target_year, history in [
            ("val", val_year, raw["train"]),
            ("test", test_year, test_history),
        ]:
            audit_rows.append(
                {
                    "split": split,
                    "dataset": dataset,
                    "target_year": target_year,
                    "max_feature_year": int(history["year"].max()),
                    "passes_cutoff": int(history["year"].max()) <= target_year - 3,
                    "candidate_gate": "mean_train_inner_gain_positive",
                    "selection_source": "validation_greedy_with_train_supported_candidates",
                }
            )

    route_df = pd.DataFrame(route_rows)
    selection_df = pd.DataFrame(selection_rows)
    support_df = pd.concat(support_parts, ignore_index=True) if support_parts else pd.DataFrame()
    audit_df = pd.DataFrame(audit_rows)
    board = weighted_board(route_rows)
    route_df.to_csv(RESULT_ROOT / "route_split_metrics.csv", index=False)
    board.to_csv(RESULT_ROOT / "route_weighted_metrics.csv", index=False)
    selection_df.to_csv(RESULT_ROOT / "train_supported_val_greedy_selection.csv", index=False)
    support_df.to_csv(RESULT_ROOT / "train_inner_candidate_support.csv", index=False)
    audit_df.to_csv(RESULT_ROOT / "leakage_audit.csv", index=False)

    print("ROUTE WEIGHTED METRICS")
    print(board.to_string(index=False))
    print("\nSELECTION")
    print(selection_df.to_string(index=False))
    print("\nTRAIN SUPPORT")
    print(support_df[support_df.get("allowed", False)].to_string(index=False) if not support_df.empty else "(empty)")
    print("\nLEAKAGE AUDIT")
    print(audit_df.to_string(index=False))


if __name__ == "__main__":
    run()

