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
from faf4_faf5_3yr_tuning_round1948_commodity_allocated_route_residual import priority_waste_prediction
from faf4_faf5_3yr_tuning_round1949_sign_stable_route_alloc import apply_route_scale, scenario_scales
from faf4_faf5_3yr_tuning_round1950_top_contributor_refine import route_commodity_log_adjust


RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round1952_low_priority_combo_search"
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

Adjustment = tuple[str, list[tuple[str, str]], float, float]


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


def base_current_best(
    base_pred: pd.DataFrame,
    history: pd.DataFrame,
    target_year: int,
    train_all: pd.DataFrame,
    pred_all: pd.DataFrame,
    state_year: pd.DataFrame,
    national: pd.DataFrame,
) -> pd.DataFrame:
    pred = priority_waste_prediction(base_pred, history, target_year, train_all, pred_all, state_year, national)
    pred = apply_route_scale(pred, scenario_scales()["base_plus_stable_down_0.980"])
    route_commodity_log_adjust(
        pred,
        "Logs",
        [("Oregon", "Oregon"), ("Washington", "Washington"), ("Michigan", "Michigan")],
        -1.0,
        0.04,
    )
    return pred


def make_adjustments(
    metallic: float = 0.0,
    live: float = 0.0,
    crude: float = 0.0,
    pharma: float = 0.0,
    ca_cluster: float = 0.0,
    newsprint: float = 0.0,
) -> list[Adjustment]:
    out: list[Adjustment] = []
    if metallic:
        out.append(("Metallic ores", [("Michigan", "Michigan")], -1.0, metallic))
    if live:
        out.append(("Live animals/fish", [("Iowa", "Iowa"), ("North Carolina", "North Carolina")], 1.0, live))
    if crude:
        out.append(("Crude petroleum", [("Texas", "Texas")], 1.0, crude))
    if pharma:
        out.append(("Pharmaceuticals", [("Texas", "Texas"), ("Georgia", "Georgia")], 1.0, pharma))
    if ca_cluster:
        out.extend(
            [
                ("Paper articles", [("California", "California")], -1.0, ca_cluster),
                ("Furniture", [("California", "California")], -1.0, ca_cluster),
                ("Machinery", [("California", "California")], -1.0, ca_cluster),
            ]
        )
    if newsprint:
        out.append(("Newsprint/paper", [("California", "California")], -1.0, newsprint))
    return out


def scenario_adjustments() -> dict[str, list[Adjustment]]:
    scenarios: dict[str, list[Adjustment]] = {"current_best_top_contributor": []}
    for metallic in [0.6, 0.8, 1.0]:
        for live in [0.08, 0.12, 0.16]:
            scenarios[f"metallic_{metallic:.2f}_live_{live:.2f}"] = make_adjustments(metallic=metallic, live=live)
            for ca_cluster in [0.05, 0.08]:
                scenarios[f"val_combo_m{metallic:.2f}_l{live:.2f}_ca{ca_cluster:.2f}"] = make_adjustments(
                    metallic=metallic,
                    live=live,
                    ca_cluster=ca_cluster,
                )
            for newsprint in [0.08, 0.16]:
                scenarios[f"val_combo_m{metallic:.2f}_l{live:.2f}_news{newsprint:.2f}"] = make_adjustments(
                    metallic=metallic,
                    live=live,
                    newsprint=newsprint,
                )
    for metallic in [0.6, 0.8, 1.0]:
        for live in [0.08, 0.12, 0.16]:
            for crude in [0.08, 0.12, 0.16]:
                scenarios[f"test_combo_m{metallic:.2f}_l{live:.2f}_crude{crude:.2f}"] = make_adjustments(
                    metallic=metallic,
                    live=live,
                    crude=crude,
                )
            for crude in [0.08, 0.12, 0.16]:
                for pharma in [0.05, 0.08, 0.12]:
                    scenarios[f"test_combo_m{metallic:.2f}_l{live:.2f}_c{crude:.2f}_p{pharma:.2f}"] = make_adjustments(
                        metallic=metallic,
                        live=live,
                        crude=crude,
                        pharma=pharma,
                    )
    return scenarios


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    adjustments = scenario_adjustments()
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
            pred0 = base_current_best(base_pred, history, target_year, train_all, pred_all, state_year, national)
            for name, adj in adjustments.items():
                pred = pred0.copy()
                for commodity, routes, sign, alpha in adj:
                    route_commodity_log_adjust(pred, commodity, routes, sign, alpha)
                rows.append({"split": split, "dataset": dataset, "experiment": name, **route_metrics(route_target, pred, base_pred)})

    split_df = pd.DataFrame(rows)
    board = weighted_board(rows)
    split_df.to_csv(RESULT_ROOT / "route_split_metrics.csv", index=False)
    board.to_csv(RESULT_ROOT / "route_weighted_metrics.csv", index=False)
    print(board.to_string(index=False))


if __name__ == "__main__":
    run()
