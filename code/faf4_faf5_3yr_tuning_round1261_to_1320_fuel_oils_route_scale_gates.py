from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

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
from faf4_faf5_3yr_tuning_round1201_to_1260_fuel_oils_boosting import (
    BASE_FEATURES,
    FUEL_FEATURES,
    ROUTE_FEATURES,
    TARGET_COMMODITY,
    add_fuel_features,
    weighted_board,
    weighted_target_board,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round1261_to_1320_fuel_oils_route_scale_gates"
RANDOM_STATE = 20260520

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

SCALE_FEATURES = [
    "log_route_base",
    "log_fuel_base",
    "route_base_rank_pct_local",
    "fuel_base_rank_pct_local",
    "fuel_x_route_rank",
    "fuel_large_route_gate",
    "route_large_gate",
    "fuel_large_gate",
    "shock_large_gate",
]


def add_scale_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    if "target_year" in out.columns:
        group_key = "target_year"
    else:
        out["_one_year"] = 0
        group_key = "_one_year"
    out["log_route_base"] = np.log1p(out["base_pred"].clip(lower=0.0)) if "base_pred" in out.columns else 0.0
    out["log_fuel_base"] = np.log1p(out["base_comm_pred"].clip(lower=0.0))
    out["route_base_rank_pct_local"] = out.groupby(group_key)["base_pred"].rank(pct=True) if "base_pred" in out.columns else 0.0
    out["fuel_base_rank_pct_local"] = out.groupby(group_key)["base_comm_pred"].rank(pct=True)
    out["fuel_x_route_rank"] = out["route_base_rank_pct_local"] * out["fuel_base_rank_pct_local"]
    out["route_large_gate"] = np.clip((out["route_base_rank_pct_local"] - 0.70) / 0.25, 0.0, 1.0)
    out["fuel_large_gate"] = np.clip((out["fuel_base_rank_pct_local"] - 0.70) / 0.25, 0.0, 1.0)
    out["fuel_large_route_gate"] = np.maximum(out["route_large_gate"], out["fuel_large_gate"])
    out["shock_large_gate"] = np.maximum(out["fuel_large_route_gate"], out.get("fuel_oils_shock", 0.0).astype(float))
    return out.drop(columns=["_one_year"], errors="ignore").replace([np.inf, -np.inf], np.nan).fillna(0.0)


def add_fuel_features_by_row_year(frame: pd.DataFrame, history: pd.DataFrame, state_year: pd.DataFrame, national: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    if "target_year" not in frame.columns:
        raise ValueError("training frame must include target_year")
    parts = []
    for target_year, part in frame.groupby("target_year", sort=True):
        parts.append(add_fuel_features(part.copy(), history, int(target_year), state_year, national))
    return pd.concat(parts, ignore_index=True)


def cols_for(frame: pd.DataFrame, family: str) -> list[str]:
    if family == "fuel_scale":
        candidates = BASE_FEATURES + FUEL_FEATURES + SCALE_FEATURES
    elif family == "full_scale":
        candidates = BASE_FEATURES + ROUTE_FEATURES + FUEL_FEATURES + SCALE_FEATURES
    else:
        raise KeyError(family)
    return [c for c in candidates if c in frame.columns and pd.api.types.is_numeric_dtype(frame[c])]


def fit_predict(train: pd.DataFrame, pred: pd.DataFrame, family: str, model_name: str) -> np.ndarray:
    cols = cols_for(train, family)
    X_train = train[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    X_pred = pred[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y = train["log_residual"].clip(-0.55, 0.55).to_numpy(float)
    weights = np.power(np.maximum(train["target"].to_numpy(float), 1.0), 0.35) * (1.0 + train["fuel_large_route_gate"].to_numpy(float))
    if model_name == "ridge":
        model = make_pipeline(StandardScaler(), Ridge(alpha=18.0))
        model.fit(X_train, y, ridge__sample_weight=weights)
    elif model_name == "hgb":
        model = HistGradientBoostingRegressor(
            loss="squared_error", learning_rate=0.03, max_iter=100, max_leaf_nodes=8,
            min_samples_leaf=35, l2_regularization=1.2, random_state=RANDOM_STATE,
        )
        model.fit(X_train, y, sample_weight=weights)
    elif model_name == "lgbm":
        model = LGBMRegressor(
            objective="regression", n_estimators=180, learning_rate=0.022, num_leaves=7,
            max_depth=3, min_child_samples=35, subsample=0.85, colsample_bytree=0.85,
            reg_lambda=16.0, random_state=RANDOM_STATE, n_jobs=1, verbose=-1,
        )
        model.fit(X_train, y, sample_weight=weights)
    else:
        raise KeyError(model_name)
    return np.clip(model.predict(X_pred), -0.30, 0.30)


def gate_values(frame: pd.DataFrame, raw_resid: np.ndarray, gate_name: str) -> np.ndarray:
    if gate_name == "all":
        gate = np.ones(len(frame), dtype=float)
    elif gate_name == "route_large":
        gate = frame["route_large_gate"].to_numpy(float)
    elif gate_name == "fuel_large":
        gate = frame["fuel_large_gate"].to_numpy(float)
    elif gate_name == "fuel_or_route_large":
        gate = frame["fuel_large_route_gate"].to_numpy(float)
    elif gate_name == "shock_or_large":
        gate = frame["shock_large_gate"].to_numpy(float)
    elif gate_name == "positive_large":
        gate = frame["fuel_large_route_gate"].to_numpy(float) * (raw_resid > 0.0).astype(float)
    elif gate_name == "positive_all":
        gate = (raw_resid > 0.0).astype(float)
    else:
        raise KeyError(gate_name)
    return np.clip(gate, 0.0, 1.0)


def corrected_values(base: pd.Series, raw_resid: np.ndarray, shrink: float, gate: np.ndarray) -> np.ndarray:
    pred = np.expm1(np.log1p(base.clip(lower=0.0).to_numpy(float)) + shrink * raw_resid * gate)
    cap = np.maximum(2.25 * base.to_numpy(float) + 10.0, 25.0)
    return np.clip(np.nan_to_num(pred, nan=0.0, posinf=1e12, neginf=0.0), 0.0, cap)


def add_metric_rows(rows, experiment, split, dataset, route_target, commodity_target, commodity_pred) -> None:
    comm = commodity_target.merge(commodity_pred[ENTITY + ["pred"]], on=ENTITY, how="left").fillna({"pred": 0.0})
    rows.append({"experiment": experiment, "split": split, "dataset": dataset, "level": "commodity", **metrics(comm["tons"], comm["pred"])})
    route_pred = route_sum(commodity_pred.rename(columns={"pred": "pred_group"})).rename(columns={"pred": "pred"})
    route = route_target.rename(columns={"tons": "target"}).merge(route_pred, on=ROUTE, how="left").fillna({"pred": 0.0})
    rows.append({"experiment": experiment, "split": split, "dataset": dataset, "level": "route", **metrics(route["target"], route["pred"])})


def target_metric(split: str, dataset: str, experiment: str, commodity_target: pd.DataFrame, pred: pd.DataFrame) -> dict[str, object]:
    actual = commodity_target[commodity_target["commodity"].eq(TARGET_COMMODITY)].merge(pred[ENTITY + ["pred"]], on=ENTITY, how="left").fillna({"pred": 0.0})
    return {"experiment": experiment, "split": split, "dataset": dataset, **metrics(actual["tons"], actual["pred"])}


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    metric_rows = []
    target_rows = []
    leakage_rows = []
    model_specs = [
        ("ridge_fuel_scale", "fuel_scale", "ridge"),
        ("ridge_full_scale", "full_scale", "ridge"),
        ("hgb_fuel_scale", "fuel_scale", "hgb"),
        ("lgbm_fuel_scale", "fuel_scale", "lgbm"),
    ]
    shrinks = [0.10, 0.14, 0.18, 0.22, 0.26, 0.30]
    gates = ["all", "route_large", "fuel_large", "fuel_or_route_large", "shock_or_large", "positive_large", "positive_all"]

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
            train = add_scale_features(add_fuel_features_by_row_year(train_all[train_all["commodity"].eq(TARGET_COMMODITY)].copy(), history, state_year, national))
            pred_target = add_scale_features(add_fuel_features(pred_all[pred_all["commodity"].eq(TARGET_COMMODITY)].copy(), history, target_year, state_year, national))
            base_pred = pred_all[ENTITY + ["commodity_group", "base_comm_pred"]].rename(columns={"base_comm_pred": "pred"})

            route_train = add_residual_target(train_focus_frame(history, state_year, national), "prior_shrink075")
            route_frame = focus_frame(history, route_target[ROUTE], target_year, state_year, national)
            route_raw = fit_route_models(route_train, route_frame)["hgb_focus_resid"]
            route_pred = route_prediction(route_frame, route_raw, route_frame["commodity_instability_gate"].to_numpy(float), 0.16)
            route_model_target = route_pred_to_target(route_pred)

            add_metric_rows(metric_rows, "base", split, dataset, route_target, commodity_target, base_pred)
            target_rows.append(target_metric(split, dataset, "base", commodity_target, base_pred))
            scaled_base = scalar_normalize(base_pred, route_model_target, strength=1.0, cap=(0.85, 1.15))
            add_metric_rows(metric_rows, "base__route_focus_scaled", split, dataset, route_target, commodity_target, scaled_base)
            target_rows.append(target_metric(split, dataset, "base__route_focus_scaled", commodity_target, scaled_base))

            raw_by_model = {label: fit_predict(train, pred_target, family, model_name) for label, family, model_name in model_specs}
            for label, raw_resid in raw_by_model.items():
                for gate_name in gates:
                    gate = gate_values(pred_target, raw_resid, gate_name)
                    for shrink in shrinks:
                        pred = base_pred.copy()
                        mask = pred["commodity"].eq(TARGET_COMMODITY)
                        pred.loc[mask, "pred"] = corrected_values(pred.loc[mask, "pred"], raw_resid, shrink, gate)
                        exp = f"fuel_oils__{label}__{gate_name}__shrink_{shrink:.2f}"
                        add_metric_rows(metric_rows, exp, split, dataset, route_target, commodity_target, pred)
                        target_rows.append(target_metric(split, dataset, exp, commodity_target, pred))

                        scaled = scalar_normalize(pred, route_model_target, strength=1.0, cap=(0.85, 1.15))
                        scaled_exp = f"{exp}__route_focus_scaled"
                        add_metric_rows(metric_rows, scaled_exp, split, dataset, route_target, commodity_target, scaled)
                        target_rows.append(target_metric(split, dataset, scaled_exp, commodity_target, scaled))

    metric_df = pd.DataFrame(metric_rows)
    target_df = pd.DataFrame(target_rows)
    metric_df.to_csv(RESULT_ROOT / "split_metrics.csv", index=False)
    target_df.to_csv(RESULT_ROOT / "target_fuel_oils_split_metrics.csv", index=False)
    pd.DataFrame(leakage_rows).to_csv(RESULT_ROOT / "leakage_audit.csv", index=False)
    for dataset in ["val", "test"]:
        for level in ["route", "commodity"]:
            board = weighted_board(metric_df, dataset, level)
            board.to_csv(RESULT_ROOT / f"{dataset}_{level}_weighted_leaderboard.csv", index=False)
            print(f"\n{dataset} {level} leaderboard")
            print(board.head(30).to_string(index=False))
    target_board = weighted_target_board(target_df)
    target_board.to_csv(RESULT_ROOT / "target_fuel_oils_weighted_leaderboard.csv", index=False)
    print("\ntarget Fuel oils leaderboard")
    print(target_board.groupby("dataset").head(30).to_string(index=False))


if __name__ == "__main__":
    run()
