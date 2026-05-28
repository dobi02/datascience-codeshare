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


RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round1947_top_route_mix_preserving_scale"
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


def apply_route_scale(pred: pd.DataFrame, route_scales: dict[tuple[str, str], float]) -> None:
    for (origin, destination), scale in route_scales.items():
        mask = pred["origin"].eq(origin) & pred["destination"].eq(destination)
        pred.loc[mask, "pred"] = pred.loc[mask, "pred"] * scale


def apply_history_route_memory(pred: pd.DataFrame, history: pd.DataFrame, target_year: int, routes: list[tuple[str, str]], alpha: float) -> None:
    hist = history[history["year"].isin([target_year - 5, target_year - 4, target_year - 3])]
    route_recent = hist.groupby(ROUTE, as_index=False)["tons"].mean().rename(columns={"tons": "route_recent_mean3"})
    route_pred = pred.groupby(ROUTE, as_index=False)["pred"].sum().rename(columns={"pred": "route_pred"})
    work = route_pred.merge(route_recent, on=ROUTE, how="left").fillna({"route_recent_mean3": 0.0})
    work["scale"] = 1.0 + alpha * ((work["route_recent_mean3"] + 1.0) / (work["route_pred"] + 1.0) - 1.0)
    work["scale"] = work["scale"].clip(0.90, 1.10)
    scale_map = {(r.origin, r.destination): float(r.scale) for r in work.itertuples() if (r.origin, r.destination) in routes}
    apply_route_scale(pred, scale_map)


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


def base_best_scenario() -> dict[str, Candidate]:
    return dict(scenario_grid()["priority_waste_tx_ny"])


def route_scale_scenarios() -> dict[str, dict[tuple[str, str], float]]:
    down_core = [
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
    up_core = [("Florida", "Florida"), ("Georgia", "Georgia"), ("Maryland", "Maryland")]
    scenarios: dict[str, dict[tuple[str, str], float]] = {"priority_waste_tx_ny": {}}
    for pct in [0.005, 0.010, 0.015, 0.020, 0.030]:
        scenarios[f"route_down_core_{pct:.3f}"] = {r: 1.0 - pct for r in down_core}
    for pct in [0.005, 0.010, 0.015, 0.020]:
        scenarios[f"route_up_core_{pct:.3f}"] = {r: 1.0 + pct for r in up_core}
    for down in [0.005, 0.010, 0.015, 0.020]:
        for up in [0.005, 0.010, 0.015]:
            scales = {r: 1.0 - down for r in down_core}
            scales.update({r: 1.0 + up for r in up_core})
            scenarios[f"route_down_{down:.3f}_up_{up:.3f}"] = scales
    # Narrow top observed routes only.
    scenarios["route_tx_only_down_002"] = {("Texas", "Texas"): 0.98}
    scenarios["route_tx_only_down_003"] = {("Texas", "Texas"): 0.97}
    scenarios["route_ks_ne_down_002"] = {("Kansas", "Kansas"): 0.98, ("Nebraska", "Nebraska"): 0.98}
    scenarios["route_wa_or_down_002"] = {("Washington", "Washington"): 0.98, ("Oregon", "Oregon"): 0.98}
    scenarios["route_fl_up_002"] = {("Florida", "Florida"): 1.02}
    return scenarios


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    commodity_scenario = base_best_scenario()
    scale_scenarios = route_scale_scenarios()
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

            unique = {candidate_key(c, cand): (c, cand) for c, cand in commodity_scenario.items()}
            values = {}
            for key, (commodity, candidate) in unique.items():
                pred_one = base_pred.copy()
                if candidate[0] == "custom":
                    apply_custom(pred_one, base_pred, commodity, candidate, history, target_year, train_all, pred_all, state_year, national)
                else:
                    apply_candidate(pred_one, commodity, candidate, history, target_year, train_all, pred_all, state_year, national)
                values[key] = pred_one.loc[pred_one["commodity"].eq(commodity), "pred"].to_numpy(float)

            pred_best = base_pred.copy()
            for commodity, candidate in commodity_scenario.items():
                mask = pred_best["commodity"].eq(commodity)
                pred_best.loc[mask, "pred"] = values[candidate_key(commodity, candidate)]

            for name, scales in scale_scenarios.items():
                pred = pred_best.copy()
                apply_route_scale(pred, scales)
                rows.append({"split": split, "dataset": dataset, "experiment": name, **route_metrics(route_target, pred, base_pred)})

            for alpha in [0.25, 0.50, 0.75, 1.00]:
                pred = pred_best.copy()
                apply_history_route_memory(
                    pred,
                    history,
                    target_year,
                    list(route_scale_scenarios()["route_down_core_0.010"].keys()),
                    alpha,
                )
                rows.append({"split": split, "dataset": dataset, "experiment": f"route_history_memory_alpha_{alpha:.2f}", **route_metrics(route_target, pred, base_pred)})

    split_df = pd.DataFrame(rows)
    board = weighted_board(rows)
    split_df.to_csv(RESULT_ROOT / "route_split_metrics.csv", index=False)
    board.to_csv(RESULT_ROOT / "route_weighted_metrics.csv", index=False)
    print(board.to_string(index=False))


if __name__ == "__main__":
    run()
