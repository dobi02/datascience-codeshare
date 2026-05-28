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
from faf4_faf5_3yr_tuning_round1950_top_contributor_refine import route_commodity_log_adjust
from faf4_faf5_3yr_tuning_round1952_low_priority_combo_search import base_current_best, make_adjustments


RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round1956_best_stack_combo_followup"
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


def prefix_adjustments() -> dict[str, list[Adjustment]]:
    base = make_adjustments(metallic=1.0, live=0.16, crude=0.16, pharma=0.12)
    out: dict[str, list[Adjustment]] = {}
    for ks_alpha in [0.28, 0.30, 0.32, 0.34]:
        for logs_alpha in [0.18, 0.20, 0.22, 0.24]:
            for ng_alpha in [0.02, 0.03, 0.04]:
                for coal_alpha in [0.70, 1.05, 1.40]:
                    out[f"ks{ks_alpha:.2f}_logs{logs_alpha:.2f}_ng{ng_alpha:.2f}_coal{coal_alpha:.2f}"] = base + [
                        ("Cereal grains", [("Kansas", "Kansas")], -1.0, ks_alpha),
                        ("Logs", [("Oregon", "Oregon"), ("Washington", "Washington"), ("Michigan", "Michigan")], -1.0, logs_alpha),
                        ("Natural gas/fossil", [("Texas", "Texas")], 1.0, ng_alpha),
                        ("Coal", [("Maryland", "Maryland")], 1.0, coal_alpha),
                    ]
    return out


def candidates() -> dict[str, list[Adjustment]]:
    out: dict[str, list[Adjustment]] = {"none": []}
    for alpha in [0.01, 0.02, 0.03, 0.04, 0.06]:
        gravel_down = ("Gravel", [("Texas", "Texas"), ("Wisconsin", "Wisconsin"), ("Iowa", "Iowa")], -1.0, alpha)
        gravel_up = ("Gravel", [("California", "California")], 1.0, alpha)
        natsand = (
            "Natural sands",
            [("Florida", "Florida"), ("California", "California")],
            1.0,
            alpha,
        )
        natsand_down = ("Natural sands", [("Texas", "Texas"), ("Missouri", "Missouri")], -1.0, alpha)
        cereal_mix = (
            "Cereal grains",
            [("Nebraska", "Nebraska"), ("North Dakota", "North Dakota"), ("Iowa", "Iowa")],
            1.0,
            alpha,
        )
        cereal_tx_down = ("Cereal grains", [("Texas", "Texas"), ("Minnesota", "Minnesota")], -1.0, alpha)
        logs_scattered = (
            "Logs",
            [("Florida", "Florida"), ("Texas", "Texas"), ("Arkansas", "Arkansas"), ("Georgia", "Georgia"), ("Mississippi", "Mississippi")],
            -1.0,
            alpha,
        )
        out[f"gravel_down_{alpha:.2f}"] = [gravel_down]
        out[f"gravel_split_{alpha:.2f}"] = [gravel_down, gravel_up]
        out[f"natsand_split_{alpha:.2f}"] = [natsand, natsand_down]
        out[f"cereal_mix_{alpha:.2f}"] = [cereal_mix, cereal_tx_down]
        out[f"logs_scattered_down_{alpha:.2f}"] = [logs_scattered]
        out[f"combo_gravel_natsand_{alpha:.2f}"] = [gravel_down, gravel_up, natsand, natsand_down]
        out[f"combo_gravel_cereal_{alpha:.2f}"] = [gravel_down, gravel_up, cereal_mix, cereal_tx_down]
        out[f"combo_gravel_logs_{alpha:.2f}"] = [gravel_down, gravel_up, logs_scattered]
        out[f"combo_all_except_fuel_{alpha:.2f}"] = [
            gravel_down,
            gravel_up,
            natsand,
            natsand_down,
            cereal_mix,
            cereal_tx_down,
            logs_scattered,
        ]
    for alpha in [0.0025, 0.005, 0.0075, 0.010, 0.0125]:
        fuel = ("Fuel oils", [("Texas", "Texas")], 1.0, alpha)
        gas = ("Gasoline", [("Texas", "Texas")], 1.0, alpha)
        out[f"fuel_gas_tiny_{alpha:.4f}"] = [fuel, gas]
        out[f"fuel_only_tiny_{alpha:.4f}"] = [fuel]
        out[f"gas_only_tiny_{alpha:.4f}"] = [gas]
    for alpha in [0.01, 0.02, 0.03]:
        out[f"combo_gravel_fuel_{alpha:.2f}"] = [
            ("Gravel", [("Texas", "Texas"), ("Wisconsin", "Wisconsin"), ("Iowa", "Iowa")], -1.0, alpha),
            ("Gravel", [("California", "California")], 1.0, alpha),
            ("Fuel oils", [("Texas", "Texas")], 1.0, alpha / 2),
            ("Gasoline", [("Texas", "Texas")], 1.0, alpha / 2),
        ]
    return out


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    rows = []
    prefixes = prefix_adjustments()
    cand_map = candidates()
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
            pred_base = base_current_best(base_pred, history, target_year, train_all, pred_all, state_year, national)
            for prefix_name, prefix_adj in prefixes.items():
                pred_prefix = pred_base.copy()
                for commodity, routes, sign, alpha in prefix_adj:
                    route_commodity_log_adjust(pred_prefix, commodity, routes, sign, alpha)
                for cand_name, cand_adj in cand_map.items():
                    pred = pred_prefix.copy()
                    for commodity, routes, sign, alpha in cand_adj:
                        route_commodity_log_adjust(pred, commodity, routes, sign, alpha)
                    rows.append(
                        {
                            "split": split,
                            "dataset": dataset,
                            "experiment": f"{prefix_name}__{cand_name}",
                            **route_metrics(route_target, pred, base_pred),
                        }
                    )
    split_df = pd.DataFrame(rows)
    board = weighted_board(rows)
    split_df.to_csv(RESULT_ROOT / "route_split_metrics.csv", index=False)
    board.to_csv(RESULT_ROOT / "route_weighted_metrics.csv", index=False)
    print(board.to_string(index=False))


if __name__ == "__main__":
    run()
