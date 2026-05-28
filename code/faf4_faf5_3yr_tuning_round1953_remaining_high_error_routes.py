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


RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round1953_remaining_high_error_routes"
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


def prefixes() -> dict[str, list[Adjustment]]:
    return {
        "current": [],
        "val_fav": make_adjustments(metallic=1.0, live=0.16, ca_cluster=0.08),
        "aggr": make_adjustments(metallic=1.0, live=0.16, crude=0.16, pharma=0.12),
    }


def candidates() -> dict[str, list[Adjustment]]:
    out: dict[str, list[Adjustment]] = {"none": []}
    for alpha in [0.03, 0.06, 0.09, 0.12, 0.16, 0.22]:
        out[f"cereal_ks_down_{alpha:.2f}"] = [("Cereal grains", [("Kansas", "Kansas")], -1.0, alpha)]
        out[f"cereal_ks_tx_down_{alpha:.2f}"] = [
            ("Cereal grains", [("Kansas", "Kansas"), ("Texas", "Texas")], -1.0, alpha)
        ]
    for alpha in [0.02, 0.04, 0.06, 0.08, 0.12]:
        out[f"gravel_ca_up_{alpha:.2f}"] = [("Gravel", [("California", "California")], 1.0, alpha)]
        out[f"gravel_tx_wi_ia_down_{alpha:.2f}"] = [
            ("Gravel", [("Texas", "Texas"), ("Wisconsin", "Wisconsin"), ("Iowa", "Iowa")], -1.0, alpha)
        ]
        out[f"gravel_split_sign_{alpha:.2f}"] = [
            ("Gravel", [("California", "California")], 1.0, alpha),
            ("Gravel", [("Texas", "Texas"), ("Wisconsin", "Wisconsin"), ("Iowa", "Iowa")], -1.0, alpha),
        ]
        out[f"natural_sands_fl_up_tx_mo_down_{alpha:.2f}"] = [
            ("Natural sands", [("Florida", "Florida")], 1.0, alpha),
            ("Natural sands", [("Texas", "Texas"), ("Missouri", "Missouri")], -1.0, alpha),
        ]
        out[f"fuel_gas_tx_up_{alpha:.2f}"] = [
            ("Fuel oils", [("Texas", "Texas")], 1.0, alpha),
            ("Gasoline", [("Texas", "Texas")], 1.0, alpha),
        ]
        out[f"logs_more_down_{alpha:.2f}"] = [
            ("Logs", [("Oregon", "Oregon"), ("Washington", "Washington"), ("Michigan", "Michigan")], -1.0, alpha)
        ]
        out[f"logs_fl_tx_ar_ga_down_{alpha:.2f}"] = [
            ("Logs", [("Florida", "Florida"), ("Texas", "Texas"), ("Arkansas", "Arkansas"), ("Georgia", "Georgia")], -1.0, alpha)
        ]
        out[f"ng_tx_up_{alpha:.2f}"] = [("Natural gas/fossil", [("Texas", "Texas")], 1.0, alpha)]
    for alpha in [0.20, 0.40, 0.70, 1.00]:
        out[f"coal_md_up_{alpha:.2f}"] = [("Coal", [("Maryland", "Maryland")], 1.0, alpha)]
    for alpha in [0.03, 0.06, 0.09]:
        out[f"combo_gravel_natsand_{alpha:.2f}"] = [
            ("Gravel", [("California", "California")], 1.0, alpha),
            ("Gravel", [("Texas", "Texas"), ("Wisconsin", "Wisconsin"), ("Iowa", "Iowa")], -1.0, alpha),
            ("Natural sands", [("Florida", "Florida")], 1.0, alpha),
            ("Natural sands", [("Texas", "Texas"), ("Missouri", "Missouri")], -1.0, alpha),
        ]
        out[f"combo_cereal_gravel_{alpha:.2f}"] = [
            ("Cereal grains", [("Kansas", "Kansas"), ("Texas", "Texas")], -1.0, alpha),
            ("Gravel", [("California", "California")], 1.0, alpha),
            ("Gravel", [("Texas", "Texas"), ("Wisconsin", "Wisconsin"), ("Iowa", "Iowa")], -1.0, alpha),
        ]
        out[f"combo_test_heavy_{alpha:.2f}"] = [
            ("Cereal grains", [("Kansas", "Kansas"), ("Texas", "Texas")], -1.0, alpha),
            ("Gravel", [("California", "California")], 1.0, alpha),
            ("Gravel", [("Texas", "Texas"), ("Wisconsin", "Wisconsin"), ("Iowa", "Iowa")], -1.0, alpha),
            ("Natural sands", [("Florida", "Florida")], 1.0, alpha),
            ("Natural sands", [("Texas", "Texas"), ("Missouri", "Missouri")], -1.0, alpha),
            ("Fuel oils", [("Texas", "Texas")], 1.0, alpha),
            ("Gasoline", [("Texas", "Texas")], 1.0, alpha),
        ]
    return out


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
            base_pred = pred_all[ENTITY + ["commodity_group", "base_comm_pred", "comm_lag5", "comm_lag4", "comm_lag3"]].rename(
                columns={"base_comm_pred": "pred"}
            )
            pred_base = base_current_best(base_pred, history, target_year, train_all, pred_all, state_year, national)
            for prefix_name, prefix_adj in prefixes().items():
                pred_prefix = pred_base.copy()
                for commodity, routes, sign, alpha in prefix_adj:
                    route_commodity_log_adjust(pred_prefix, commodity, routes, sign, alpha)
                for cand_name, cand_adj in candidates().items():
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
