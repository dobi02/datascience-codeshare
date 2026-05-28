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
from faf4_faf5_3yr_tuning_round1861_to_1900_aggressive_route_stack import apply_candidate
from faf4_faf5_3yr_tuning_round1945_sparse_and_texas_refine import scenario_grid, apply_custom


RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round1946_remaining_top_route_refine"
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


def route_log_adjust_values(pred: pd.DataFrame, routes: list[tuple[str, str]], alpha: float, sign: float) -> np.ndarray:
    work = pred[ENTITY + ["pred"]].copy()
    gate = np.zeros(len(work), dtype=float)
    for origin, destination in routes:
        gate += (work["origin"].eq(origin) & work["destination"].eq(destination)).to_numpy(float)
    base = work["pred"].to_numpy(float)
    return np.clip(np.expm1(np.log1p(base) + alpha * sign * np.clip(gate, 0.0, 1.0)), 0.0, None)


def route_recent_bridge_values(history: pd.DataFrame, commodity: str, pred: pd.DataFrame, target_year: int, routes: list[tuple[str, str]], alpha: float) -> np.ndarray:
    scoped = history[history["commodity"].eq(commodity)]
    recent = (
        scoped[scoped["year"].isin([target_year - 5, target_year - 4, target_year - 3])]
        .groupby(ENTITY, as_index=False)["tons"].max().rename(columns={"tons": "recent_max3"})
    )
    work = pred[ENTITY + ["pred"]].merge(recent, on=ENTITY, how="left").fillna({"recent_max3": 0.0})
    residual = np.clip(work["recent_max3"].to_numpy(float) - work["pred"].to_numpy(float), 0.0, None)
    gate = np.zeros(len(work), dtype=float)
    for origin, destination in routes:
        gate += (work["origin"].eq(origin) & work["destination"].eq(destination)).to_numpy(float)
    return np.clip(work["pred"].to_numpy(float) + alpha * residual * np.clip(gate, 0.0, 1.0), 0.0, None)


def apply_route_candidate(pred: pd.DataFrame, commodity: str, candidate: Candidate, history: pd.DataFrame, target_year: int) -> None:
    _, name, params = candidate
    mask = pred["commodity"].eq(commodity)
    base_comm = pred.loc[mask].copy()
    if name == "route_log_adjust":
        vals = route_log_adjust_values(base_comm, list(params["routes"]), float(params["alpha"]), float(params["sign"]))
    elif name == "route_recent_bridge":
        vals = route_recent_bridge_values(history, commodity, base_comm, target_year, list(params["routes"]), float(params["alpha"]))
    else:
        raise KeyError(name)
    pred.loc[mask, "pred"] = vals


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


def scenarios() -> dict[str, dict[str, Candidate]]:
    best = dict(scenario_grid()["priority_waste_tx_ny"])
    out = {"priority_waste_tx_ny": best}
    # H1: Remaining Texas-Texas overprediction in split1 is mostly Gravel/Cereal. Try narrow down adjustments.
    for alpha in [0.05, 0.08, 0.12, 0.16]:
        out[f"best_tx_gravel_down_{alpha:.2f}"] = {
            **best,
            "Gravel": ("route", "route_log_adjust", {"routes": [("Texas", "Texas")], "alpha": alpha, "sign": -1.0}),
        }
        out[f"best_tx_cereal_down_{alpha:.2f}"] = {
            **best,
            "Cereal grains": ("route", "route_log_adjust", {"routes": [("Texas", "Texas")], "alpha": alpha, "sign": -1.0}),
        }
        out[f"best_tx_gravel_cereal_down_{alpha:.2f}"] = {
            **best,
            "Gravel": ("route", "route_log_adjust", {"routes": [("Texas", "Texas")], "alpha": alpha, "sign": -1.0}),
            "Cereal grains": ("route", "route_log_adjust", {"routes": [("Texas", "Texas")], "alpha": alpha, "sign": -1.0}),
        }
    # H2: Florida-Florida residual remains Natural sands underprediction.
    for alpha in [0.25, 0.50, 0.75, 1.00]:
        out[f"best_fl_sands_bridge_{alpha:.2f}"] = {
            **best,
            "Natural sands": ("route", "route_recent_bridge", {"routes": [("Florida", "Florida")], "alpha": alpha}),
        }
    # H3: Kansas/Nebraska cereal overprediction remains.
    for alpha in [0.05, 0.08, 0.12]:
        out[f"best_ks_ne_cereal_down_{alpha:.2f}"] = {
            **best,
            "Cereal grains": ("route", "route_log_adjust", {"routes": [("Kansas", "Kansas"), ("Nebraska", "Nebraska")], "alpha": alpha, "sign": -1.0}),
        }
    # H4: Washington/Oregon routes are Logs-heavy rebound errors.
    for alpha in [0.50, 0.75, 1.00]:
        out[f"best_wa_or_logs_bridge_{alpha:.2f}"] = {
            **best,
            "Logs": ("route", "route_recent_bridge", {"routes": [("Washington", "Washington"), ("Oregon", "Oregon")], "alpha": alpha}),
        }
    return out


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    scens = scenarios()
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

            unique = {}
            for scen in scens.values():
                for commodity, candidate in scen.items():
                    unique[candidate_key(commodity, candidate)] = (commodity, candidate)
            values = {}
            for key, (commodity, candidate) in unique.items():
                pred = base_pred.copy()
                if candidate[0] == "custom":
                    apply_custom(pred, base_pred, commodity, candidate, history, target_year, train_all, pred_all, state_year, national)
                elif candidate[0] == "route":
                    apply_route_candidate(pred, commodity, candidate, history, target_year)
                else:
                    apply_candidate(pred, commodity, candidate, history, target_year, train_all, pred_all, state_year, national)
                values[key] = pred.loc[pred["commodity"].eq(commodity), "pred"].to_numpy(float)
            for name, scen in scens.items():
                pred = base_pred.copy()
                for commodity, candidate in scen.items():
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
