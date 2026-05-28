from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from faf4_faf5_3yr_tuning_round41_to_55_external_rule_priors import ROUTE, SPLITS, metrics, route_sum
from faf4_faf5_3yr_tuning_round471_to_500_commodity_error_guided import ENTITY, load_split
from faf4_faf5_3yr_tuning_round571_to_620_route_total_sources_scalar import scalar_normalize
from faf4_faf5_3yr_tuning_round661_to_720_structure_search import load_external_state_year
from faf4_faf5_3yr_tuning_round721_to_780_instability_residual import add_residual_target
from faf4_faf5_3yr_tuning_round781_to_840_focus_instability_residual import (
    fit_models as fit_route_models,
    focus_frame,
    route_pred_to_target,
    route_prediction,
    train_focus_frame,
)
from faf4_faf5_3yr_tuning_round901_to_960_commodity_specialized import commodity_frame, training_commodity_frame
from faf4_faf5_3yr_tuning_round1261_to_1320_fuel_oils_route_scale_gates import (
    TARGET_COMMODITY as FUEL_COMMODITY,
    add_fuel_features,
    add_fuel_features_by_row_year,
    add_scale_features as add_fuel_scale_features,
    fit_predict as fit_predict_fuel,
    gate_values as fuel_gate_values,
)
from faf4_faf5_3yr_tuning_round1441_to_1500_other_commodity_external_scale import (
    TARGET_COMMODITIES,
    corrected_values,
    gate_values,
    prepare_pred_frame,
    prepare_train_frame,
    target_metric,
    weighted_board,
    weighted_target_board,
)
from faf4_faf5_3yr_tuning_round1501_to_1560_large_route_weighting import fit_predict_weighted
from faf4_faf5_3yr_tuning_round1561_to_1620_top_route_residual import fit_predict_top, top_gate


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round1661_to_1700_three_commodity_stack"

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

ALL_TARGET_COMMODITIES = [FUEL_COMMODITY] + TARGET_COMMODITIES


def add_metric_rows(rows, experiment, split, dataset, route_target, commodity_target, commodity_pred) -> None:
    comm = commodity_target.merge(commodity_pred[ENTITY + ["pred"]], on=ENTITY, how="left").fillna({"pred": 0.0})
    rows.append({"experiment": experiment, "split": split, "dataset": dataset, "level": "commodity", **metrics(comm["tons"], comm["pred"])})
    route_pred = route_sum(commodity_pred.rename(columns={"pred": "pred_group"})).rename(columns={"pred": "pred"})
    route = route_target.rename(columns={"tons": "target"}).merge(route_pred, on=ROUTE, how="left").fillna({"pred": 0.0})
    rows.append({"experiment": experiment, "split": split, "dataset": dataset, "level": "route", **metrics(route["target"], route["pred"])})


def replace_commodity(pred: pd.DataFrame, commodity: str, values: np.ndarray) -> pd.DataFrame:
    out = pred.copy()
    mask = out["commodity"].eq(commodity)
    out.loc[mask, "pred"] = values
    return out


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    metric_rows = []
    target_rows = []
    leakage_rows = []

    for split in SPLITS:
        raw = load_split(split)
        for dataset, history, route_target, commodity_target in [
            ("val", raw["train"], raw["val"], raw["val_commodity"]),
            ("test", pd.concat([raw["train"], raw["context"]], ignore_index=True), raw["test"], raw["test_commodity"]),
        ]:
            target_year = int(route_target["year"].iloc[0])
            leakage_rows.append({"split": split, "dataset": dataset, "target_year": target_year, "max_feature_year": target_year - 3})
            train_all = training_commodity_frame(history, state_year, national)
            pred_all = commodity_frame(history, commodity_target[ENTITY], target_year, state_year, national)
            base_pred = pred_all[ENTITY + ["commodity_group", "base_comm_pred"]].rename(columns={"base_comm_pred": "pred"})

            route_train = add_residual_target(train_focus_frame(history, state_year, national), "prior_shrink075")
            route_frame = focus_frame(history, route_target[ROUTE], target_year, state_year, national)
            route_raw = fit_route_models(route_train, route_frame)["hgb_focus_resid"]
            route_pred = route_prediction(route_frame, route_raw, route_frame["commodity_instability_gate"].to_numpy(float), 0.16)
            route_model_target = route_pred_to_target(route_pred)

            fuel_train = add_fuel_scale_features(
                add_fuel_features_by_row_year(train_all[train_all["commodity"].eq(FUEL_COMMODITY)].copy(), history, state_year, national)
            )
            fuel_target = add_fuel_scale_features(
                add_fuel_features(pred_all[pred_all["commodity"].eq(FUEL_COMMODITY)].copy(), history, target_year, state_year, national)
            )
            fuel_raw = fit_predict_fuel(fuel_train, fuel_target, "fuel_scale", "lgbm")
            fuel_gate = fuel_gate_values(fuel_target, fuel_raw, "route_large")
            fuel_values_026 = corrected_values(
                base_pred.loc[base_pred["commodity"].eq(FUEL_COMMODITY), "pred"], fuel_raw, 0.26, fuel_gate
            )
            fuel_values_030 = corrected_values(
                base_pred.loc[base_pred["commodity"].eq(FUEL_COMMODITY), "pred"], fuel_raw, 0.30, fuel_gate
            )

            coal_train = prepare_train_frame(train_all[train_all["commodity"].eq("Coal")].copy(), "Coal", state_year, national)
            coal_target = prepare_pred_frame(pred_all[pred_all["commodity"].eq("Coal")].copy(), "Coal", target_year, state_year, national)
            coal_raw = fit_predict_weighted(coal_train, coal_target, "pow050_topboost")
            coal_gate = gate_values(coal_target, coal_raw, "comm_large")
            coal_values = corrected_values(base_pred.loc[base_pred["commodity"].eq("Coal"), "pred"], coal_raw, 0.32, coal_gate)

            gas_train = prepare_train_frame(train_all[train_all["commodity"].eq("Gasoline")].copy(), "Gasoline", state_year, national)
            gas_target = prepare_pred_frame(pred_all[pred_all["commodity"].eq("Gasoline")].copy(), "Gasoline", target_year, state_year, national)
            gas_raw = fit_predict_top(gas_train, gas_target, "subset_top5_pow050")
            gas_gate = top_gate(gas_target, gas_raw, "negative_any_top5")
            gas_values = corrected_values(base_pred.loc[base_pred["commodity"].eq("Gasoline"), "pred"], gas_raw, 0.16, gas_gate)

            candidates = {"base__route_focus_scaled": base_pred}
            fuel026 = replace_commodity(base_pred, FUEL_COMMODITY, fuel_values_026)
            fuel030 = replace_commodity(base_pred, FUEL_COMMODITY, fuel_values_030)
            coal = replace_commodity(base_pred, "Coal", coal_values)
            gas = replace_commodity(base_pred, "Gasoline", gas_values)
            coal_gas = replace_commodity(coal, "Gasoline", gas_values)
            candidates["fuel026_only"] = fuel026
            candidates["fuel030_only"] = fuel030
            candidates["coal_only"] = coal
            candidates["gasoline_only"] = gas
            candidates["coal_gasoline_combo"] = coal_gas
            candidates["fuel026_coal_combo"] = replace_commodity(fuel026, "Coal", coal_values)
            candidates["fuel030_coal_combo"] = replace_commodity(fuel030, "Coal", coal_values)
            candidates["fuel026_gasoline_combo"] = replace_commodity(fuel026, "Gasoline", gas_values)
            candidates["fuel030_gasoline_combo"] = replace_commodity(fuel030, "Gasoline", gas_values)
            candidates["fuel026_coal_gasoline_combo"] = replace_commodity(candidates["fuel026_coal_combo"], "Gasoline", gas_values)
            candidates["fuel030_coal_gasoline_combo"] = replace_commodity(candidates["fuel030_coal_combo"], "Gasoline", gas_values)

            for exp, pred in candidates.items():
                scaled = scalar_normalize(pred, route_model_target, strength=1.0, cap=(0.85, 1.15))
                add_metric_rows(metric_rows, exp, split, dataset, route_target, commodity_target, scaled)
                for commodity in ALL_TARGET_COMMODITIES:
                    target_rows.append(target_metric(split, dataset, exp, commodity, commodity_target, scaled))

    metric_df = pd.DataFrame(metric_rows)
    target_df = pd.DataFrame(target_rows)
    metric_df.to_csv(RESULT_ROOT / "split_metrics.csv", index=False)
    target_df.to_csv(RESULT_ROOT / "target_commodity_split_metrics.csv", index=False)
    pd.DataFrame(leakage_rows).to_csv(RESULT_ROOT / "leakage_audit.csv", index=False)
    for dataset in ["val", "test"]:
        for level in ["route", "commodity"]:
            board = weighted_board(metric_df, dataset, level)
            board.to_csv(RESULT_ROOT / f"{dataset}_{level}_weighted_leaderboard.csv", index=False)
            print(f"\n{dataset} {level} leaderboard")
            print(board.to_string(index=False))
    target_board = weighted_target_board(target_df)
    target_board.to_csv(RESULT_ROOT / "target_commodity_weighted_leaderboard.csv", index=False)
    print("\ntarget commodity leaderboard")
    print(target_board.groupby(["dataset", "commodity"]).head(5).to_string(index=False))


if __name__ == "__main__":
    run()
