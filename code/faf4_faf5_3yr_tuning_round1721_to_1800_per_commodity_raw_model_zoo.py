from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from faf4_faf5_3yr_tuning_round41_to_55_external_rule_priors import ROUTE, SPLITS, WEIGHTS, metrics, route_sum
from faf4_faf5_3yr_tuning_round471_to_500_commodity_error_guided import ENTITY, load_split
from faf4_faf5_3yr_tuning_round661_to_720_structure_search import load_external_state_year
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
)
from faf4_faf5_3yr_tuning_round1501_to_1560_large_route_weighting import fit_predict_weighted
from faf4_faf5_3yr_tuning_round1561_to_1620_top_route_residual import fit_predict_top, top_gate


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round1721_to_1800_per_commodity_raw_model_zoo"

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

ALL_TARGET_COMMODITIES = [FUEL_COMMODITY] + TARGET_COMMODITIES


def add_route_metric(rows, experiment: str, split: str, dataset: str, route_target: pd.DataFrame, pred: pd.DataFrame) -> None:
    route_pred = route_sum(pred.rename(columns={"pred": "pred_group"})).rename(columns={"pred": "pred"})
    route = route_target.rename(columns={"tons": "target"}).merge(route_pred, on=ROUTE, how="left").fillna({"pred": 0.0})
    rows.append({"experiment": experiment, "split": split, "dataset": dataset, "level": "route", **metrics(route["target"], route["pred"])})


def weighted_board(metric_df: pd.DataFrame, dataset: str, level: str) -> pd.DataFrame:
    rows = []
    scoped = metric_df[metric_df["dataset"].eq(dataset) & metric_df["level"].eq(level)]
    for exp, group in scoped.groupby("experiment"):
        if set(group["split"]) != set(SPLITS):
            continue
        row = {"experiment": exp, "dataset": dataset, "level": level}
        for metric in ["rmse", "mae", "wmape", "rmsle", "r2"]:
            row[f"weighted_{metric}"] = float(sum(WEIGHTS[s] * group.loc[group["split"].eq(s), metric].iloc[0] for s in SPLITS))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("weighted_rmse").reset_index(drop=True)


def weighted_target_board(target_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (dataset, commodity, exp), group in target_df.groupby(["dataset", "commodity", "experiment"]):
        if set(group["split"]) != set(SPLITS):
            continue
        row = {"dataset": dataset, "commodity": commodity, "experiment": exp}
        for metric in ["rmse", "mae", "wmape", "rmsle", "r2"]:
            row[f"weighted_{metric}"] = float(sum(WEIGHTS[s] * group.loc[group["split"].eq(s), metric].iloc[0] for s in SPLITS))
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["dataset", "commodity", "weighted_rmse"]).reset_index(drop=True)


def replace_commodity(pred: pd.DataFrame, commodity: str, values: np.ndarray) -> pd.DataFrame:
    out = pred.copy()
    out.loc[out["commodity"].eq(commodity), "pred"] = values
    return out


def append_candidate(
    metric_rows,
    target_rows,
    split: str,
    dataset: str,
    route_target: pd.DataFrame,
    commodity_target: pd.DataFrame,
    commodity: str,
    experiment: str,
    pred: pd.DataFrame,
) -> None:
    add_route_metric(metric_rows, experiment, split, dataset, route_target, pred)
    target_rows.append(target_metric(split, dataset, experiment, commodity, commodity_target, pred))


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

            add_route_metric(metric_rows, "base_raw_sum", split, dataset, route_target, base_pred)
            for commodity in ALL_TARGET_COMMODITIES:
                target_rows.append(target_metric(split, dataset, "base_raw_sum", commodity, commodity_target, base_pred))

            fuel_train = add_fuel_scale_features(
                add_fuel_features_by_row_year(train_all[train_all["commodity"].eq(FUEL_COMMODITY)].copy(), history, state_year, national)
            )
            fuel_target = add_fuel_scale_features(
                add_fuel_features(pred_all[pred_all["commodity"].eq(FUEL_COMMODITY)].copy(), history, target_year, state_year, national)
            )
            fuel_raw = fit_predict_fuel(fuel_train, fuel_target, "fuel_scale", "lgbm")
            for gate_name in ["route_large", "fuel_large", "fuel_or_route_large", "positive_large"]:
                gate = fuel_gate_values(fuel_target, fuel_raw, gate_name)
                for shrink in [0.18, 0.22, 0.26, 0.30]:
                    values = corrected_values(base_pred.loc[base_pred["commodity"].eq(FUEL_COMMODITY), "pred"], fuel_raw, shrink, gate)
                    exp = f"{FUEL_COMMODITY}__fuel_lgbm__{gate_name}__shrink_{shrink:.2f}__raw_sum"
                    append_candidate(
                        metric_rows,
                        target_rows,
                        split,
                        dataset,
                        route_target,
                        commodity_target,
                        FUEL_COMMODITY,
                        exp,
                        replace_commodity(base_pred, FUEL_COMMODITY, values),
                    )

            for commodity in TARGET_COMMODITIES:
                train = prepare_train_frame(train_all[train_all["commodity"].eq(commodity)].copy(), commodity, state_year, national)
                pred_target = prepare_pred_frame(pred_all[pred_all["commodity"].eq(commodity)].copy(), commodity, target_year, state_year, national)
                if len(train) < 80 or pred_target.empty:
                    continue
                model_outputs = {
                    "pow035_large2": fit_predict_weighted(train, pred_target, "pow035_large2"),
                    "pow050_topboost": fit_predict_weighted(train, pred_target, "pow050_topboost"),
                    "top_subset": fit_predict_top(train, pred_target, "subset_top5_pow050"),
                }
                for model_name, raw_resid in model_outputs.items():
                    if model_name == "top_subset":
                        gate_specs = ["route_top5", "comm_top5", "any_top5", "positive_any_top5", "negative_any_top5"]
                        gate_fn = top_gate
                    else:
                        gate_specs = ["route_large", "comm_large", "positive_large", "negative_large"]
                        gate_fn = gate_values
                    for gate_name in gate_specs:
                        gate = gate_fn(pred_target, raw_resid, gate_name)
                        for shrink in [0.12, 0.16, 0.24, 0.32]:
                            values = corrected_values(base_pred.loc[base_pred["commodity"].eq(commodity), "pred"], raw_resid, shrink, gate)
                            exp = f"{commodity}__{model_name}__{gate_name}__shrink_{shrink:.2f}__raw_sum"
                            append_candidate(
                                metric_rows,
                                target_rows,
                                split,
                                dataset,
                                route_target,
                                commodity_target,
                                commodity,
                                exp,
                                replace_commodity(base_pred, commodity, values),
                            )

    metric_df = pd.DataFrame(metric_rows)
    target_df = pd.DataFrame(target_rows)
    metric_df.to_csv(RESULT_ROOT / "split_route_metrics.csv", index=False)
    target_df.to_csv(RESULT_ROOT / "target_commodity_split_metrics.csv", index=False)
    pd.DataFrame(leakage_rows).to_csv(RESULT_ROOT / "leakage_audit.csv", index=False)

    for dataset in ["val", "test"]:
        board = weighted_board(metric_df, dataset, "route")
        board.to_csv(RESULT_ROOT / f"{dataset}_route_weighted_leaderboard.csv", index=False)
        print(f"\n{dataset} route leaderboard")
        print(board.head(40).to_string(index=False))
    target_board = weighted_target_board(target_df)
    target_board.to_csv(RESULT_ROOT / "target_commodity_weighted_leaderboard.csv", index=False)
    print("\ntarget commodity leaderboard")
    print(target_board.groupby(["dataset", "commodity"]).head(10).to_string(index=False))


if __name__ == "__main__":
    run()
