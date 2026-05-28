from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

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
from faf4_faf5_3yr_tuning_round1441_to_1500_other_commodity_external_scale import (
    TARGET_COMMODITIES,
    corrected_values,
    prepare_pred_frame,
    prepare_train_frame,
    target_metric,
    weighted_board,
    weighted_target_board,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round1561_to_1620_top_route_residual"
RANDOM_STATE = 20260520

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

TOP_ROUTE_FEATURES = [
    "route_top1_gate",
    "route_top5_gate",
    "comm_top1_gate",
    "comm_top5_gate",
    "any_top1_gate",
    "any_top5_gate",
    "route_top5_external_signal",
    "comm_top5_external_signal",
]


def add_metric_rows(rows, experiment, split, dataset, route_target, commodity_target, commodity_pred) -> None:
    comm = commodity_target.merge(commodity_pred[ENTITY + ["pred"]], on=ENTITY, how="left").fillna({"pred": 0.0})
    rows.append({"experiment": experiment, "split": split, "dataset": dataset, "level": "commodity", **metrics(comm["tons"], comm["pred"])})
    route_pred = route_sum(commodity_pred.rename(columns={"pred": "pred_group"})).rename(columns={"pred": "pred"})
    route = route_target.rename(columns={"tons": "target"}).merge(route_pred, on=ROUTE, how="left").fillna({"pred": 0.0})
    rows.append({"experiment": experiment, "split": split, "dataset": dataset, "level": "route", **metrics(route["target"], route["pred"])})


def add_top_route_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    route_rank = out["route_base_rank_pct_local"].to_numpy(float)
    comm_rank = out["comm_base_rank_pct_local"].to_numpy(float)
    out["route_top1_gate"] = np.clip((route_rank - 0.985) / 0.015, 0.0, 1.0)
    out["route_top5_gate"] = np.clip((route_rank - 0.940) / 0.050, 0.0, 1.0)
    out["comm_top1_gate"] = np.clip((comm_rank - 0.985) / 0.015, 0.0, 1.0)
    out["comm_top5_gate"] = np.clip((comm_rank - 0.940) / 0.050, 0.0, 1.0)
    out["any_top1_gate"] = np.maximum(out["route_top1_gate"], out["comm_top1_gate"])
    out["any_top5_gate"] = np.maximum(out["route_top5_gate"], out["comm_top5_gate"])
    external = out.get("route_large_external_signal", 0.0)
    out["route_top5_external_signal"] = out["route_top5_gate"] * external
    out["comm_top5_external_signal"] = out["comm_top5_gate"] * external
    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def cols_for_top(frame: pd.DataFrame) -> list[str]:
    blocked = {"target", "log_residual", "target_year"}
    return [
        c
        for c in frame.columns
        if c not in blocked
        and c not in ENTITY
        and c != "commodity_group"
        and pd.api.types.is_numeric_dtype(frame[c])
    ]


def fit_predict_top(train: pd.DataFrame, pred: pd.DataFrame, variant: str) -> np.ndarray:
    train = add_top_route_features(train)
    pred = add_top_route_features(pred)
    target = np.maximum(train["target"].to_numpy(float), 1.0)
    rank = train.groupby("target_year")["target"].rank(pct=True).to_numpy(float)
    top1 = (rank >= 0.99).astype(float)
    top5 = (rank >= 0.95).astype(float)
    large = train["comm_large_route_gate"].to_numpy(float)

    if variant == "all_pow050_topboost":
        scoped = train
        weights = np.power(target, 0.50) * (1.0 + 2.0 * large + 3.0 * top5 + 5.0 * top1)
    elif variant == "subset_top5_pow050":
        mask = (rank >= 0.95) | (train["comm_large_route_gate"].to_numpy(float) >= 0.40)
        scoped = train.loc[mask].copy()
        scoped_target = np.maximum(scoped["target"].to_numpy(float), 1.0)
        scoped_rank = scoped.groupby("target_year")["target"].rank(pct=True).to_numpy(float)
        scoped_top1 = (scoped_rank >= 0.90).astype(float)
        weights = np.power(scoped_target, 0.50) * (1.0 + 4.0 * scoped_top1)
    else:
        raise KeyError(variant)

    cols = cols_for_top(scoped)
    X_train = scoped[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    X_pred = pred[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y = scoped["log_residual"].clip(-0.55, 0.55).to_numpy(float)

    model = LGBMRegressor(
        objective="regression",
        n_estimators=150,
        learning_rate=0.024,
        num_leaves=7,
        max_depth=3,
        min_child_samples=25,
        subsample=0.88,
        colsample_bytree=0.82,
        reg_lambda=20.0,
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbose=-1,
    )
    model.fit(X_train, y, sample_weight=weights)
    return np.clip(model.predict(X_pred), -0.30, 0.30)


def top_gate(frame: pd.DataFrame, raw_resid: np.ndarray, gate_name: str) -> np.ndarray:
    frame = add_top_route_features(frame)
    if gate_name == "route_top5":
        gate = frame["route_top5_gate"].to_numpy(float)
    elif gate_name == "comm_top5":
        gate = frame["comm_top5_gate"].to_numpy(float)
    elif gate_name == "any_top5":
        gate = frame["any_top5_gate"].to_numpy(float)
    elif gate_name == "positive_any_top5":
        gate = frame["any_top5_gate"].to_numpy(float) * (raw_resid > 0.0).astype(float)
    elif gate_name == "negative_any_top5":
        gate = frame["any_top5_gate"].to_numpy(float) * (raw_resid < 0.0).astype(float)
    else:
        raise KeyError(gate_name)
    return np.clip(gate, 0.0, 1.0)


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    metric_rows = []
    target_rows = []
    leakage_rows = []
    commodities = ["Coal", "Gravel", "Gasoline"]
    variants = ["all_pow050_topboost", "subset_top5_pow050"]
    gates = ["route_top5", "comm_top5", "any_top5", "positive_any_top5", "negative_any_top5"]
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
                raw_by_variant = {variant: fit_predict_top(train, pred_target, variant) for variant in variants}
                for variant, raw_resid in raw_by_variant.items():
                    for gate_name in gates:
                        gate = top_gate(pred_target, raw_resid, gate_name)
                        for shrink in shrinks:
                            pred = base_pred.copy()
                            mask = pred["commodity"].eq(commodity)
                            pred.loc[mask, "pred"] = corrected_values(pred.loc[mask, "pred"], raw_resid, shrink, gate)
                            scaled = scalar_normalize(pred, route_model_target, strength=1.0, cap=(0.85, 1.15))
                            exp = f"{commodity}__top_route_lgbm__{variant}__{gate_name}__shrink_{shrink:.2f}__route_focus_scaled"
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
