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


RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round1951_lower_priority_commodity_refine"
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


def scenario_adjustments() -> dict[str, list[Adjustment]]:
    out: dict[str, list[Adjustment]] = {"current_best_top_contributor": []}

    for alpha in [0.20, 0.40, 0.60, 0.80, 1.00]:
        out[f"metallic_ores_mi_down_{alpha:.2f}"] = [("Metallic ores", [("Michigan", "Michigan")], -1.0, alpha)]
    for alpha in [0.05, 0.08, 0.12, 0.16]:
        out[f"misc_mfg_ca_tx_down_{alpha:.2f}"] = [
            ("Misc. mfg. prods.", [("California", "California"), ("Texas", "Texas")], -1.0, alpha)
        ]
        out[f"plastics_tx_down_{alpha:.2f}"] = [("Plastics/rubber", [("Texas", "Texas")], -1.0, alpha)]
        out[f"paper_furniture_machinery_ca_down_{alpha:.2f}"] = [
            ("Paper articles", [("California", "California")], -1.0, alpha),
            ("Furniture", [("California", "California")], -1.0, alpha),
            ("Machinery", [("California", "California")], -1.0, alpha),
        ]
        out[f"newsprint_ca_down_{alpha:.2f}"] = [("Newsprint/paper", [("California", "California")], -1.0, alpha)]
    for alpha in [0.05, 0.08, 0.12, 0.16]:
        out[f"live_animals_ia_nc_up_{alpha:.2f}"] = [
            ("Live animals/fish", [("Iowa", "Iowa"), ("North Carolina", "North Carolina")], 1.0, alpha)
        ]
        out[f"crude_tx_up_{alpha:.2f}"] = [("Crude petroleum", [("Texas", "Texas")], 1.0, alpha)]
        out[f"pharma_tx_ga_up_{alpha:.2f}"] = [
            ("Pharmaceuticals", [("Texas", "Texas"), ("Georgia", "Georgia")], 1.0, alpha)
        ]
    for alpha in [0.01, 0.02, 0.03, 0.05]:
        out[f"mixed_freight_tx_fl_down_{alpha:.2f}"] = [
            ("Mixed freight", [("Texas", "Texas"), ("Florida", "Florida")], -1.0, alpha)
        ]
        out[f"machinery_tx_ca_down_{alpha:.2f}"] = [
            ("Machinery", [("Texas", "Texas"), ("California", "California")], -1.0, alpha)
        ]

    out["combo_low_priority_down_a"] = [
        ("Metallic ores", [("Michigan", "Michigan")], -1.0, 0.60),
        ("Misc. mfg. prods.", [("California", "California"), ("Texas", "Texas")], -1.0, 0.08),
        ("Plastics/rubber", [("Texas", "Texas")], -1.0, 0.08),
        ("Paper articles", [("California", "California")], -1.0, 0.08),
        ("Furniture", [("California", "California")], -1.0, 0.08),
        ("Machinery", [("California", "California")], -1.0, 0.08),
    ]
    out["combo_low_priority_mixed_b"] = [
        ("Metallic ores", [("Michigan", "Michigan")], -1.0, 0.60),
        ("Live animals/fish", [("Iowa", "Iowa"), ("North Carolina", "North Carolina")], 1.0, 0.08),
        ("Crude petroleum", [("Texas", "Texas")], 1.0, 0.08),
        ("Pharmaceuticals", [("Texas", "Texas"), ("Georgia", "Georgia")], 1.0, 0.08),
    ]
    return out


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
