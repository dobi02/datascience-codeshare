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
from faf4_faf5_3yr_tuning_round1948_commodity_allocated_route_residual import priority_waste_prediction
from faf4_faf5_3yr_tuning_round1949_sign_stable_route_alloc import apply_route_scale, scenario_scales


RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round1950_top_contributor_refine"
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)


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


def route_commodity_log_adjust(pred: pd.DataFrame, commodity: str, routes: list[tuple[str, str]], sign: float, alpha: float) -> None:
    mask = pred["commodity"].eq(commodity)
    for origin, destination in routes:
        mask = mask & ~(pd.Series(False, index=pred.index))
    route_mask = pd.Series(False, index=pred.index)
    for origin, destination in routes:
        route_mask |= pred["origin"].eq(origin) & pred["destination"].eq(destination)
    final = pred["commodity"].eq(commodity) & route_mask
    vals = pred.loc[final, "pred"].to_numpy(float)
    pred.loc[final, "pred"] = np.clip(np.expm1(np.log1p(vals) + sign * alpha), 0.0, None)


def scenario_adjustments() -> dict[str, list[tuple[str, list[tuple[str, str]], float, float]]]:
    out = {"base_plus_stable_down_0980": []}
    cereal_down_routes = [("Kansas", "Kansas"), ("Nebraska", "Nebraska"), ("North Dakota", "North Dakota")]
    gravel_down_routes = [("Texas", "Texas"), ("Michigan", "Michigan")]
    gravel_up_routes = [("California", "California"), ("Florida", "Florida")]
    logs_down_routes = [("Oregon", "Oregon"), ("Washington", "Washington"), ("Michigan", "Michigan")]
    fuel_down_routes = [("Florida", "Florida"), ("California", "California")]
    gas_down_routes = [("California", "California"), ("Illinois", "Illinois")]
    for alpha in [0.01, 0.02, 0.03, 0.04]:
        out[f"cereal_core_down_{alpha:.2f}"] = [("Cereal grains", cereal_down_routes, -1.0, alpha)]
        out[f"gravel_tx_mi_down_{alpha:.2f}"] = [("Gravel", gravel_down_routes, -1.0, alpha)]
        out[f"gravel_ca_fl_up_{alpha:.2f}"] = [("Gravel", gravel_up_routes, 1.0, alpha)]
        out[f"logs_or_wa_mi_down_{alpha:.2f}"] = [("Logs", logs_down_routes, -1.0, alpha)]
        out[f"fuel_ca_fl_down_{alpha:.2f}"] = [("Fuel oils", fuel_down_routes, -1.0, alpha)]
        out[f"gas_ca_il_down_{alpha:.2f}"] = [("Gasoline", gas_down_routes, -1.0, alpha)]
    for alpha in [0.01, 0.02, 0.03]:
        out[f"combo_cereal_gravel_down_{alpha:.2f}"] = [
            ("Cereal grains", cereal_down_routes, -1.0, alpha),
            ("Gravel", gravel_down_routes, -1.0, alpha),
        ]
        out[f"combo_logs_fuel_gas_down_{alpha:.2f}"] = [
            ("Logs", logs_down_routes, -1.0, alpha),
            ("Fuel oils", fuel_down_routes, -1.0, alpha),
            ("Gasoline", gas_down_routes, -1.0, alpha),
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
            base_pred = pred_all[ENTITY + ["commodity_group", "base_comm_pred", "comm_lag5", "comm_lag4", "comm_lag3"]].rename(columns={"base_comm_pred": "pred"})
            pred0 = priority_waste_prediction(base_pred, history, target_year, train_all, pred_all, state_year, national)
            pred0 = apply_route_scale(pred0, scenario_scales()["base_plus_stable_down_0.980"])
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
