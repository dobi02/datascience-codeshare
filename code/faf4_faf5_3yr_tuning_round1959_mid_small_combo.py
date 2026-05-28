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
from faf4_faf5_3yr_tuning_round1958_mid_small_commodity_routes import weighted_board, route_metrics


RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round1959_mid_small_combo"
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

Adjustment = tuple[str, list[tuple[str, str]], float, float]


def prefix() -> list[Adjustment]:
    return make_adjustments(metallic=1.0, live=0.16, crude=0.16, pharma=0.12) + [
        ("Cereal grains", [("Kansas", "Kansas")], -1.0, 0.30),
        ("Logs", [("Oregon", "Oregon"), ("Washington", "Washington"), ("Michigan", "Michigan")], -1.0, 0.20),
        ("Natural gas/fossil", [("Texas", "Texas")], 1.0, 0.04),
        ("Coal", [("Maryland", "Maryland")], 1.0, 1.05),
        ("Gravel", [("Texas", "Texas"), ("Wisconsin", "Wisconsin"), ("Iowa", "Iowa")], -1.0, 0.04),
        ("Gravel", [("California", "California")], 1.0, 0.04),
        ("Gasoline", [("Texas", "Texas")], 1.0, 0.022),
    ]


def animal(alpha: float) -> list[Adjustment]:
    return [("Animal feed", [("Iowa", "Iowa"), ("Louisiana", "Louisiana")], 1.0, alpha)]


def textile(alpha: float) -> list[Adjustment]:
    return [("Textiles/leather", [("California", "California")], -1.0, alpha)]


def basic(alpha: float) -> list[Adjustment]:
    return [("Basic chemicals", [("Wyoming", "Oregon")], -1.0, alpha)]


def fert(alpha: float) -> list[Adjustment]:
    return [
        ("Fertilizers", [("Florida", "Florida"), ("Texas", "Texas")], -1.0, alpha),
        ("Fertilizers", [("Oregon", "Oregon")], 1.0, alpha),
    ]


def base_metals(alpha: float) -> list[Adjustment]:
    return [("Base metals", [("Texas", "Texas")], -1.0, alpha)]


def candidates() -> dict[str, list[Adjustment]]:
    out: dict[str, list[Adjustment]] = {"current_best": []}
    for a in [0.04, 0.06, 0.08]:
        for t in [0.02, 0.03, 0.04]:
            out[f"animal{a:.2f}_textile{t:.2f}"] = animal(a) + textile(t)
    for a in [0.04, 0.06, 0.08]:
        for b in [0.06, 0.08, 0.12]:
            out[f"animal{a:.2f}_basic{b:.2f}"] = animal(a) + basic(b)
    for a in [0.04, 0.06, 0.08]:
        for f in [0.06, 0.08, 0.12]:
            out[f"animal{a:.2f}_fert{f:.2f}"] = animal(a) + fert(f)
    for a in [0.04, 0.06, 0.08]:
        for m in [0.02, 0.03, 0.04]:
            out[f"animal{a:.2f}_base{m:.2f}"] = animal(a) + base_metals(m)
    for a in [0.04, 0.06, 0.08]:
        out[f"combo_test_mid_{a:.2f}"] = animal(a) + textile(0.04) + basic(0.12)
        out[f"combo_val_mid_{a:.2f}"] = animal(a) + fert(0.12) + base_metals(0.04) + textile(0.04)
        out[f"combo_mid_full_{a:.2f}"] = animal(a) + textile(0.04) + basic(0.12) + fert(0.12) + base_metals(0.04)
    return out


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    rows = []
    prefix_adj = prefix()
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
            pred_prefix = base_current_best(base_pred, history, target_year, train_all, pred_all, state_year, national)
            for commodity, routes, sign, alpha in prefix_adj:
                route_commodity_log_adjust(pred_prefix, commodity, routes, sign, alpha)
            for name, adj in cand_map.items():
                pred = pred_prefix.copy()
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
