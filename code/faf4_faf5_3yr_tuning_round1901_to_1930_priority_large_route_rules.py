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
    cereal_grains_state_values,
    coal_trend_values,
    commodity_frame,
    gravel_state_values,
    load_external_state_year,
    load_split,
    logs_temporal_rebound_values,
    metrics,
    natural_sands_temporal_bridge_values,
    nonmetal_min_products_down_values,
)


RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round1901_to_1930_priority_large_route_rules"

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)


Candidate = tuple[str, str, dict[str, object]]
Context = dict[str, object]


def route_metrics(route_target: pd.DataFrame, pred: pd.DataFrame) -> dict[str, float]:
    route_pred = pred.groupby(ROUTE, as_index=False)["pred"].sum()
    actual = route_target[ROUTE + ["tons"]].merge(route_pred, on=ROUTE, how="left").fillna({"pred": 0.0})
    out = metrics(actual["tons"], actual["pred"])
    err = actual["tons"].to_numpy(float) - actual["pred"].to_numpy(float)
    out["sse"] = float(np.square(err).sum())
    return out


def weighted_board(rows: list[dict[str, object]]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    out = []
    for (dataset, experiment), group in df.groupby(["dataset", "experiment"]):
        if set(group["split"]) != set(SPLITS):
            continue
        row = {"dataset": dataset, "experiment": experiment}
        for metric in ["rmse", "mae", "wmape", "rmsle", "r2", "sse"]:
            row[f"weighted_{metric}"] = float(
                sum(WEIGHTS[s] * group.loc[group["split"].eq(s), metric].iloc[0] for s in SPLITS)
            )
        out.append(row)
    return pd.DataFrame(out).sort_values(["dataset", "weighted_rmse"]).reset_index(drop=True)


def base_prediction(history: pd.DataFrame, entity: pd.DataFrame, target_year: int, state_year: pd.DataFrame, national: pd.DataFrame) -> pd.DataFrame:
    pred_all = commodity_frame(history, entity, target_year, state_year, national)
    return pred_all[ENTITY + ["commodity_group", "base_comm_pred", "comm_lag5", "comm_lag3"]].rename(
        columns={"base_comm_pred": "pred"}
    )


def apply_candidate(pred: pd.DataFrame, commodity: str, candidate: Candidate, history: pd.DataFrame, target_year: int) -> None:
    _, name, params = candidate
    mask = pred["commodity"].eq(commodity)
    if not mask.any():
        return
    base_comm = pred.loc[mask].copy()
    if name == "natural_sands_temporal":
        vals = natural_sands_temporal_bridge_values(history, base_comm, target_year, float(params["alpha"]), str(params["gate"]))
    elif name == "gravel_state":
        vals = gravel_state_values(base_comm, float(params["alpha"]), str(params["gate"]))
    elif name == "cereal_state":
        vals = cereal_grains_state_values(base_comm, float(params["alpha"]), str(params["gate"]))
    elif name == "logs_temporal":
        vals = logs_temporal_rebound_values(history, base_comm, target_year, float(params["alpha"]), str(params["gate"]))
    elif name == "nonmetal_min_down":
        vals = nonmetal_min_products_down_values(base_comm, float(params["alpha"]), str(params["gate"]))
    elif name == "coal_trend":
        vals = coal_trend_values(base_comm[ENTITY + ["pred", "comm_lag5", "comm_lag3"]], float(params["alpha"]), str(params["gate"]))
    else:
        raise KeyError(name)
    pred.loc[mask, "pred"] = vals


def candidate_label(commodity: str, candidate: Candidate) -> str:
    _, name, params = candidate
    parts = [commodity, name]
    for key in sorted(params):
        value = params[key]
        if isinstance(value, float):
            parts.append(f"{key}_{value:.2f}")
        else:
            parts.append(f"{key}_{value}")
    return "__".join(parts)


def candidate_grid() -> dict[str, list[Candidate]]:
    return {
        "Natural sands": [
            ("rule", "natural_sands_temporal", {"gate": gate, "alpha": alpha})
            for gate in ["tx_only", "tx_fl_large"]
            for alpha in [2.50, 3.00, 3.50, 4.00, 4.50]
        ],
        "Gravel": [
            ("rule", "gravel_state", {"gate": gate, "alpha": alpha})
            for gate in ["all", "top_base", "intrastate_top"]
            for alpha in [0.30, 0.40, 0.50, 0.60, 0.70]
        ],
        "Cereal grains": [
            ("rule", "cereal_state", {"gate": gate, "alpha": alpha})
            for gate in ["all", "top_base", "intrastate_top"]
            for alpha in [0.30, 0.40, 0.50, 0.60]
        ],
        "Logs": [
            ("rule", "logs_temporal", {"gate": gate, "alpha": alpha})
            for gate in ["pacific_se", "large_intrastate", "top_base"]
            for alpha in [0.20, 0.30, 0.50, 0.70, 1.00]
        ],
        "Nonmetal min. prods.": [
            ("rule", "nonmetal_min_down", {"gate": gate, "alpha": alpha})
            for gate in ["all", "top_base", "intrastate_top", "large_intrastate"]
            for alpha in [0.30, 0.40, 0.50, 0.60, 0.70]
        ],
        "Coal": [
            ("rule", "coal_trend", {"gate": gate, "alpha": alpha})
            for gate in ["all", "top_base", "large_intrastate"]
            for alpha in [0.40, 0.50, 0.60, 0.70, 0.90]
        ],
    }


def build_contexts(state_year: pd.DataFrame, national: pd.DataFrame) -> list[Context]:
    contexts: list[Context] = []
    for split in SPLITS:
        raw = load_split(split)
        for dataset, history, route_target, commodity_target in [
            ("val", raw["train"], raw["val"], raw["val_commodity"]),
            ("test", pd.concat([raw["train"], raw["context"]], ignore_index=True), raw["test"], raw["test_commodity"]),
        ]:
            target_year = int(route_target["year"].iloc[0])
            contexts.append(
                {
                    "split": split,
                    "dataset": dataset,
                    "history": history,
                    "route_target": route_target,
                    "target_year": target_year,
                    "base_pred": base_prediction(history, commodity_target[ENTITY], target_year, state_year, national),
                }
            )
    return contexts


def evaluate_scenario(name: str, scenario: dict[str, Candidate], contexts: list[Context]) -> list[dict[str, object]]:
    rows = []
    for context in contexts:
        pred = context["base_pred"].copy()
        history = context["history"]
        target_year = int(context["target_year"])
        for commodity, candidate in scenario.items():
            apply_candidate(pred, commodity, candidate, history, target_year)
        rows.append(
            {
                "split": context["split"],
                "dataset": context["dataset"],
                "experiment": name,
                **route_metrics(context["route_target"], pred),
            }
        )
    return rows


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    contexts = build_contexts(state_year, national)
    grid = candidate_grid()

    rows = evaluate_scenario("base_median3", {}, contexts)
    for commodity, candidates in grid.items():
        for candidate in candidates:
            label = candidate_label(commodity, candidate)
            rows.extend(evaluate_scenario(label, {commodity: candidate}, contexts))

    single_board = weighted_board(rows)
    single_board.to_csv(RESULT_ROOT / "single_rule_route_weighted_metrics.csv", index=False)
    pd.DataFrame(rows).to_csv(RESULT_ROOT / "single_rule_route_split_metrics.csv", index=False)

    val_best = {}
    test_best = {}
    for commodity in grid:
        labels = [candidate_label(commodity, c) for c in grid[commodity]]
        val_subset = single_board[single_board["dataset"].eq("val") & single_board["experiment"].isin(labels)]
        test_subset = single_board[single_board["dataset"].eq("test") & single_board["experiment"].isin(labels)]
        val_label = str(val_subset.sort_values("weighted_rmse").iloc[0]["experiment"])
        test_label = str(test_subset.sort_values("weighted_rmse").iloc[0]["experiment"])
        val_best[commodity] = grid[commodity][labels.index(val_label)]
        test_best[commodity] = grid[commodity][labels.index(test_label)]

    combo_rows = []
    combo_rows.extend(evaluate_scenario("base_median3", {}, contexts))
    combo_rows.extend(evaluate_scenario("validation_best_priority_rules", val_best, contexts))
    combo_rows.extend(evaluate_scenario("test_best_priority_rules", test_best, contexts))

    greedy = {}
    current_val = weighted_board(evaluate_scenario("greedy_seed_base", greedy, contexts))
    current_val_rmse = float(current_val[current_val["dataset"].eq("val")]["weighted_rmse"].iloc[0])
    remaining = set(grid)
    greedy_steps = []
    while remaining:
        step_rows = []
        for commodity in sorted(remaining):
            scenario = {**greedy, commodity: val_best[commodity]}
            board = weighted_board(evaluate_scenario(f"try_{commodity}", scenario, contexts))
            row = board[board["dataset"].eq("val")].iloc[0]
            step_rows.append((commodity, float(row["weighted_rmse"]), board))
        commodity, best_rmse, best_board = sorted(step_rows, key=lambda x: x[1])[0]
        if best_rmse >= current_val_rmse:
            break
        greedy[commodity] = val_best[commodity]
        remaining.remove(commodity)
        current_val_rmse = best_rmse
        test_rmse = float(best_board[best_board["dataset"].eq("test")]["weighted_rmse"].iloc[0])
        greedy_steps.append({"step": len(greedy_steps) + 1, "added": commodity, "val_weighted_rmse": best_rmse, "test_weighted_rmse": test_rmse})

    combo_rows.extend(evaluate_scenario("greedy_validation_priority_rules", greedy, contexts))
    combo_board = weighted_board(combo_rows)
    combo_board.to_csv(RESULT_ROOT / "combo_rule_route_weighted_metrics.csv", index=False)
    pd.DataFrame(combo_rows).to_csv(RESULT_ROOT / "combo_rule_route_split_metrics.csv", index=False)
    pd.DataFrame(greedy_steps).to_csv(RESULT_ROOT / "greedy_steps.csv", index=False)

    chosen = []
    for source, candidates in [("validation_best", val_best), ("test_best", test_best), ("greedy_validation", greedy)]:
        for commodity, candidate in candidates.items():
            chosen.append({"source": source, "commodity": commodity, "candidate": candidate_label(commodity, candidate)})
    pd.DataFrame(chosen).to_csv(RESULT_ROOT / "selected_priority_rule_candidates.csv", index=False)

    print("\nSINGLE RULE BEST BY VALIDATION")
    print(
        pd.DataFrame(
            [
                {
                    "commodity": c,
                    "candidate": candidate_label(c, val_best[c]),
                    "val_rmse": float(
                        single_board[
                            single_board["dataset"].eq("val") & single_board["experiment"].eq(candidate_label(c, val_best[c]))
                        ]["weighted_rmse"].iloc[0]
                    ),
                    "test_rmse": float(
                        single_board[
                            single_board["dataset"].eq("test") & single_board["experiment"].eq(candidate_label(c, val_best[c]))
                        ]["weighted_rmse"].iloc[0]
                    ),
                }
                for c in grid
            ]
        ).sort_values("val_rmse").to_string(index=False)
    )
    print("\nCOMBOS")
    print(combo_board.to_string(index=False))
    print("\nGREEDY STEPS")
    print(pd.DataFrame(greedy_steps).to_string(index=False))


if __name__ == "__main__":
    run()
