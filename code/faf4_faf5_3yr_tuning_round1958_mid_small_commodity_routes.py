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


RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round1958_mid_small_commodity_routes"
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


def current_aggressive_prefix() -> list[Adjustment]:
    return make_adjustments(metallic=1.0, live=0.16, crude=0.16, pharma=0.12) + [
        ("Cereal grains", [("Kansas", "Kansas")], -1.0, 0.30),
        ("Logs", [("Oregon", "Oregon"), ("Washington", "Washington"), ("Michigan", "Michigan")], -1.0, 0.20),
        ("Natural gas/fossil", [("Texas", "Texas")], 1.0, 0.04),
        ("Coal", [("Maryland", "Maryland")], 1.0, 1.05),
        ("Gravel", [("Texas", "Texas"), ("Wisconsin", "Wisconsin"), ("Iowa", "Iowa")], -1.0, 0.04),
        ("Gravel", [("California", "California")], 1.0, 0.04),
        ("Gasoline", [("Texas", "Texas")], 1.0, 0.022),
    ]


def candidates() -> dict[str, list[Adjustment]]:
    out: dict[str, list[Adjustment]] = {"current_best": []}
    for alpha in [0.02, 0.04, 0.06, 0.08, 0.12]:
        out[f"nonmetal_minerals_az_oh_ny_down_{alpha:.2f}"] = [
            ("Nonmetallic minerals", [("Arizona", "Arizona"), ("Ohio", "Ohio"), ("New York", "New York")], -1.0, alpha)
        ]
        out[f"wood_tx_nc_ca_up_{alpha:.2f}"] = [
            ("Wood prods.", [("Texas", "Texas"), ("North Carolina", "North Carolina"), ("California", "California")], 1.0, alpha)
        ]
        out[f"other_ag_ks_nd_down_la_up_{alpha:.2f}"] = [
            ("Other ag prods.", [("Kansas", "Kansas"), ("North Dakota", "North Dakota"), ("Washington", "Washington")], -1.0, alpha),
            ("Other ag prods.", [("Louisiana", "Louisiana")], 1.0, alpha),
        ]
        out[f"fertilizer_fl_tx_down_or_up_{alpha:.2f}"] = [
            ("Fertilizers", [("Florida", "Florida"), ("Texas", "Texas")], -1.0, alpha),
            ("Fertilizers", [("Oregon", "Oregon")], 1.0, alpha),
        ]
        out[f"foodstuffs_ca_tx_up_{alpha:.2f}"] = [
            ("Other foodstuffs", [("California", "California"), ("Texas", "Texas")], 1.0, alpha)
        ]
        out[f"basic_chem_wy_or_down_{alpha:.2f}"] = [
            ("Basic chemicals", [("Wyoming", "Oregon")], -1.0, alpha)
        ]
        out[f"animal_feed_ia_la_up_{alpha:.2f}"] = [
            ("Animal feed", [("Iowa", "Iowa"), ("Louisiana", "Louisiana")], 1.0, alpha)
        ]
    for alpha in [0.01, 0.02, 0.03, 0.04]:
        out[f"base_metals_tx_down_{alpha:.2f}"] = [("Base metals", [("Texas", "Texas")], -1.0, alpha)]
        out[f"base_metals_oh_mi_pa_up_{alpha:.2f}"] = [
            ("Base metals", [("Ohio", "Ohio"), ("Michigan", "Michigan"), ("Pennsylvania", "Pennsylvania")], 1.0, alpha)
        ]
        out[f"electronics_ca_up_{alpha:.2f}"] = [("Electronics", [("California", "California")], 1.0, alpha)]
        out[f"textiles_ca_down_{alpha:.2f}"] = [("Textiles/leather", [("California", "California")], -1.0, alpha)]
        out[f"motor_vehicles_mi_up_{alpha:.2f}"] = [("Motorized vehicles", [("Michigan", "Michigan")], 1.0, alpha)]
        out[f"articles_base_metal_tx_up_{alpha:.2f}"] = [("Articles base metal", [("Texas", "Texas")], 1.0, alpha)]

    out["combo_mid_a"] = [
        ("Nonmetallic minerals", [("Arizona", "Arizona"), ("Ohio", "Ohio"), ("New York", "New York")], -1.0, 0.06),
        ("Wood prods.", [("Texas", "Texas"), ("North Carolina", "North Carolina"), ("California", "California")], 1.0, 0.04),
        ("Other foodstuffs", [("California", "California"), ("Texas", "Texas")], 1.0, 0.04),
        ("Basic chemicals", [("Wyoming", "Oregon")], -1.0, 0.08),
    ]
    out["combo_mid_b"] = [
        ("Other ag prods.", [("Kansas", "Kansas"), ("North Dakota", "North Dakota"), ("Washington", "Washington")], -1.0, 0.04),
        ("Other ag prods.", [("Louisiana", "Louisiana")], 1.0, 0.04),
        ("Fertilizers", [("Florida", "Florida"), ("Texas", "Texas")], -1.0, 0.04),
        ("Fertilizers", [("Oregon", "Oregon")], 1.0, 0.04),
        ("Animal feed", [("Iowa", "Iowa"), ("Louisiana", "Louisiana")], 1.0, 0.04),
    ]
    out["combo_mid_c"] = [
        ("Base metals", [("Texas", "Texas")], -1.0, 0.02),
        ("Base metals", [("Ohio", "Ohio"), ("Michigan", "Michigan"), ("Pennsylvania", "Pennsylvania")], 1.0, 0.02),
        ("Electronics", [("California", "California")], 1.0, 0.02),
        ("Textiles/leather", [("California", "California")], -1.0, 0.02),
        ("Motorized vehicles", [("Michigan", "Michigan")], 1.0, 0.02),
    ]
    out["combo_mid_all"] = out["combo_mid_a"] + out["combo_mid_b"] + out["combo_mid_c"]
    return out


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    rows = []
    prefix = current_aggressive_prefix()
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
            for commodity, routes, sign, alpha in prefix:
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
