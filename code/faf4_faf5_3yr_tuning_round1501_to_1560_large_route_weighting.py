from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from faf4_faf5_3yr_tuning_round41_to_55_external_rule_priors import ROUTE, SPLITS, WEIGHTS, metrics, route_sum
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
from faf4_faf5_3yr_tuning_round1441_to_1500_other_commodity_external_scale import (
    TARGET_COMMODITIES,
    cols_for,
    corrected_values,
    gate_values,
    prepare_pred_frame,
    prepare_train_frame,
    target_metric,
    weighted_board,
    weighted_target_board,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round1501_to_1560_large_route_weighting"
RANDOM_STATE = 20260520

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)


def add_metric_rows(rows, experiment, split, dataset, route_target, commodity_target, commodity_pred) -> None:
    comm = commodity_target.merge(commodity_pred[ENTITY + ["pred"]], on=ENTITY, how="left").fillna({"pred": 0.0})
    rows.append({"experiment": experiment, "split": split, "dataset": dataset, "level": "commodity", **metrics(comm["tons"], comm["pred"])})
    route_pred = route_sum(commodity_pred.rename(columns={"pred": "pred_group"})).rename(columns={"pred": "pred"})
    route = route_target.rename(columns={"tons": "target"}).merge(route_pred, on=ROUTE, how="left").fillna({"pred": 0.0})
    rows.append({"experiment": experiment, "split": split, "dataset": dataset, "level": "route", **metrics(route["target"], route["pred"])})


def fit_predict_weighted(train: pd.DataFrame, pred: pd.DataFrame, weight_name: str) -> np.ndarray:
    cols = cols_for(train, "external_scale")
    X_train = train[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    X_pred = pred[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y = train["log_residual"].clip(-0.55, 0.55).to_numpy(float)
    target = np.maximum(train["target"].to_numpy(float), 1.0)
    large = train["comm_large_route_gate"].to_numpy(float)
    rank = train.groupby("target_year")["target"].rank(pct=True).to_numpy(float)
    top1 = (rank >= 0.99).astype(float)
    top5 = (rank >= 0.95).astype(float)

    if weight_name == "pow035_large2":
        weights = np.power(target, 0.35) * (1.0 + large)
    elif weight_name == "pow050_large3":
        weights = np.power(target, 0.50) * (1.0 + 2.0 * large)
    elif weight_name == "pow070_large3":
        weights = np.power(target, 0.70) * (1.0 + 2.0 * large)
    elif weight_name == "pow050_topboost":
        weights = np.power(target, 0.50) * (1.0 + 2.0 * large + 3.0 * top5 + 4.0 * top1)
    else:
        raise KeyError(weight_name)

    model = LGBMRegressor(
        objective="regression",
        n_estimators=170,
        learning_rate=0.022,
        num_leaves=7,
        max_depth=3,
        min_child_samples=35,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=18.0,
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbose=-1,
    )
    model.fit(X_train, y, sample_weight=weights)
    return np.clip(model.predict(X_pred), -0.30, 0.30)


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    metric_rows = []
    target_rows = []
    leakage_rows = []
    commodities = ["Coal", "Gravel", "Gasoline"]
    weight_names = ["pow035_large2", "pow050_large3", "pow070_large3", "pow050_topboost"]
    gates = ["route_large", "comm_large", "positive_large", "negative_large"]
    shrinks = [0.16, 0.24, 0.32]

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

            scaled_base = scalar_normalize(base_pred, route_model_target, strength=1.0, cap=(0.85, 1.15))
            add_metric_rows(metric_rows, "base__route_focus_scaled", split, dataset, route_target, commodity_target, scaled_base)
            for commodity in TARGET_COMMODITIES:
                target_rows.append(target_metric(split, dataset, "base__route_focus_scaled", commodity, commodity_target, scaled_base))

            for commodity in commodities:
                train = prepare_train_frame(train_all[train_all["commodity"].eq(commodity)].copy(), commodity, state_year, national)
                pred_target = prepare_pred_frame(pred_all[pred_all["commodity"].eq(commodity)].copy(), commodity, target_year, state_year, national)
                if len(train) < 80 or pred_target.empty:
                    continue
                raw_by_weight = {name: fit_predict_weighted(train, pred_target, name) for name in weight_names}
                for weight_name, raw_resid in raw_by_weight.items():
                    for gate_name in gates:
                        gate = gate_values(pred_target, raw_resid, gate_name)
                        for shrink in shrinks:
                            pred = base_pred.copy()
                            mask = pred["commodity"].eq(commodity)
                            pred.loc[mask, "pred"] = corrected_values(pred.loc[mask, "pred"], raw_resid, shrink, gate)
                            scaled = scalar_normalize(pred, route_model_target, strength=1.0, cap=(0.85, 1.15))
                            exp = f"{commodity}__lgbm_external_scale__{weight_name}__{gate_name}__shrink_{shrink:.2f}__route_focus_scaled"
                            add_metric_rows(metric_rows, exp, split, dataset, route_target, commodity_target, scaled)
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
            print(board.head(30).to_string(index=False))
    target_board = weighted_target_board(target_df)
    target_board.to_csv(RESULT_ROOT / "target_commodity_weighted_leaderboard.csv", index=False)
    print("\ntarget commodity leaderboard")
    print(target_board.groupby(["dataset", "commodity"]).head(8).to_string(index=False))


if __name__ == "__main__":
    run()
