from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from faf4_faf5_3yr_tuning_round41_to_55_external_rule_priors import ROUTE, SPLITS, WEIGHTS, factor_frame, metrics, route_sum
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


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round1441_to_1500_other_commodity_external_scale"
RANDOM_STATE = 20260520

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

TARGET_COMMODITIES = ["Gravel", "Natural sands", "Cereal grains", "Coal", "Gasoline", "Logs"]
COMMODITY_KIND = {
    "Gravel": "bulk_construction",
    "Natural sands": "bulk_construction",
    "Cereal grains": "ag_crop",
    "Logs": "ag_forest",
    "Coal": "coal_energy",
    "Gasoline": "fuel_consumer",
}
BASE_FEATURES = [
    "base_comm_pred",
    "comm_lag5",
    "comm_lag4",
    "comm_lag3",
    "comm_avg3",
    "comm_wmean3",
    "comm_median3",
    "comm_std3",
    "comm_recent_ratio",
    "comm_volatility",
    "comm_repair_recent",
    "recent_minus_median",
    "wmean_minus_median",
    "repair_minus_recent",
    "comm_share_of_route_base",
]
ROUTE_FEATURES = [
    "route_volatility",
    "external_abs_move_max",
    "external_signed_move_sum",
    "robust_repair_ratio",
    "shock_commodity_count",
    "commodity_entropy",
    "top_commodity_share",
    "focus_share_recent",
    "focus_shock_share",
    "focus_repair_ratio",
    "commodity_instability_gate",
    "focus_gate",
    "base_rank_pct",
]
EXTERNAL_BASE_FEATURES = [
    "origin_ratio_gdp",
    "destination_ratio_gdp",
    "od_avg_ratio_gdp",
    "origin_ratio_pop",
    "destination_ratio_pop",
    "od_avg_ratio_pop",
    "origin_ratio_income",
    "destination_ratio_income",
    "od_avg_ratio_income",
    "origin_ratio_pce_goods",
    "destination_ratio_pce_goods",
    "od_avg_ratio_pce_goods",
    "origin_ratio_pce_energy",
    "destination_ratio_pce_energy",
    "od_avg_ratio_pce_energy",
    "origin_ratio_hdd",
    "destination_ratio_hdd",
    "od_avg_ratio_hdd",
    "origin_ratio_pdsi",
    "destination_ratio_pdsi",
    "od_avg_ratio_pdsi",
    "origin_ratio_coal_prod",
    "destination_ratio_coal_elec",
    "origin_ratio_crop_corn",
    "origin_ratio_crop_wheat",
    "origin_ratio_crop_soybeans",
    "ratio_od_migration",
    "national_ratio_dap_price_usd_mt",
    "national_ratio_urea_price_usd_mt",
]
SCALE_FEATURES = [
    "log_route_base",
    "log_comm_base",
    "route_base_rank_pct_local",
    "comm_base_rank_pct_local",
    "comm_x_route_rank",
    "route_large_gate",
    "comm_large_gate",
    "comm_large_route_gate",
]
KIND_FEATURES = [
    "bulk_construct_signal",
    "ag_crop_signal",
    "ag_forest_signal",
    "coal_energy_signal",
    "fuel_consumer_signal",
    "external_gap_signal",
    "route_large_external_signal",
]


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


def add_basic_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    prev = out[["comm_lag5", "comm_lag4"]].median(axis=1).fillna(0.0)
    recent = out["comm_lag3"].fillna(0.0)
    out["comm_repair_recent"] = np.minimum(np.maximum(recent, 0.35 * prev), 2.75 * prev)
    out["recent_minus_median"] = out["comm_lag3"] - out["comm_median3"]
    out["wmean_minus_median"] = out["comm_wmean3"] - out["comm_median3"]
    out["repair_minus_recent"] = out["comm_repair_recent"] - out["comm_lag3"]
    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def add_external_features(frame: pd.DataFrame, target_year: int, state_year: pd.DataFrame, national: pd.DataFrame) -> pd.DataFrame:
    out = add_basic_features(frame)
    factors = factor_frame(out[ROUTE].drop_duplicates(), target_year, state_year, national)
    keep = [c for c in EXTERNAL_BASE_FEATURES if c in factors.columns]
    out = out.merge(factors[ROUTE + keep], on=ROUTE, how="left")
    for col in EXTERNAL_BASE_FEATURES:
        if col not in out.columns:
            out[col] = 1.0
    return out.replace([np.inf, -np.inf], np.nan).fillna(1.0)


def add_external_features_by_row_year(frame: pd.DataFrame, state_year: pd.DataFrame, national: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    parts = []
    for target_year, part in frame.groupby("target_year", sort=True):
        parts.append(add_external_features(part.copy(), int(target_year), state_year, national))
    return pd.concat(parts, ignore_index=True)


def add_scale_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    if "target_year" in out.columns:
        group_key = "target_year"
    else:
        out["_one_year"] = 0
        group_key = "_one_year"
    out["log_route_base"] = np.log1p(out["base_pred"].clip(lower=0.0)) if "base_pred" in out.columns else 0.0
    out["log_comm_base"] = np.log1p(out["base_comm_pred"].clip(lower=0.0))
    out["route_base_rank_pct_local"] = out.groupby(group_key)["base_pred"].rank(pct=True) if "base_pred" in out.columns else 0.0
    out["comm_base_rank_pct_local"] = out.groupby(group_key)["base_comm_pred"].rank(pct=True)
    out["comm_x_route_rank"] = out["route_base_rank_pct_local"] * out["comm_base_rank_pct_local"]
    out["route_large_gate"] = np.clip((out["route_base_rank_pct_local"] - 0.70) / 0.25, 0.0, 1.0)
    out["comm_large_gate"] = np.clip((out["comm_base_rank_pct_local"] - 0.70) / 0.25, 0.0, 1.0)
    out["comm_large_route_gate"] = np.maximum(out["route_large_gate"], out["comm_large_gate"])
    return out.drop(columns=["_one_year"], errors="ignore").replace([np.inf, -np.inf], np.nan).fillna(0.0)


def add_kind_features(frame: pd.DataFrame, commodity: str) -> pd.DataFrame:
    out = frame.copy()
    kind = COMMODITY_KIND.get(commodity, "")
    log_recent = np.log(out["comm_recent_ratio"].clip(0.05, 20.0))
    goods = np.log(out["od_avg_ratio_pce_goods"].clip(0.50, 2.0))
    pop = np.log(out["od_avg_ratio_pop"].clip(0.50, 2.0))
    energy = np.log(out["od_avg_ratio_pce_energy"].clip(0.50, 2.0))
    coal = np.log(out["origin_ratio_coal_prod"].clip(0.50, 2.0)) + np.log(out["destination_ratio_coal_elec"].clip(0.50, 2.0))
    crop = (
        np.log(out["origin_ratio_crop_corn"].clip(0.50, 2.0))
        + np.log(out["origin_ratio_crop_wheat"].clip(0.50, 2.0))
        + np.log(out["origin_ratio_crop_soybeans"].clip(0.50, 2.0))
    ) / 3.0
    pdsi = np.log(out["od_avg_ratio_pdsi"].clip(0.50, 2.0))
    out["bulk_construct_signal"] = goods + pop if kind == "bulk_construction" else 0.0
    out["ag_crop_signal"] = crop + pdsi if kind == "ag_crop" else 0.0
    out["ag_forest_signal"] = goods + pdsi if kind == "ag_forest" else 0.0
    out["coal_energy_signal"] = coal + energy if kind == "coal_energy" else 0.0
    out["fuel_consumer_signal"] = energy + pop if kind == "fuel_consumer" else 0.0
    selected = (
        out["bulk_construct_signal"]
        + out["ag_crop_signal"]
        + out["ag_forest_signal"]
        + out["coal_energy_signal"]
        + out["fuel_consumer_signal"]
    )
    out["external_gap_signal"] = log_recent - selected
    out["route_large_external_signal"] = out["route_large_gate"] * selected
    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def prepare_train_frame(frame: pd.DataFrame, commodity: str, state_year: pd.DataFrame, national: pd.DataFrame) -> pd.DataFrame:
    return add_kind_features(add_scale_features(add_external_features_by_row_year(frame, state_year, national)), commodity)


def prepare_pred_frame(frame: pd.DataFrame, commodity: str, target_year: int, state_year: pd.DataFrame, national: pd.DataFrame) -> pd.DataFrame:
    return add_kind_features(add_scale_features(add_external_features(frame, target_year, state_year, national)), commodity)


def cols_for(frame: pd.DataFrame, family: str) -> list[str]:
    if family == "external_scale":
        candidates = BASE_FEATURES + EXTERNAL_BASE_FEATURES + SCALE_FEATURES + KIND_FEATURES
    elif family == "full_external_scale":
        candidates = BASE_FEATURES + ROUTE_FEATURES + EXTERNAL_BASE_FEATURES + SCALE_FEATURES + KIND_FEATURES
    else:
        raise KeyError(family)
    return [c for c in candidates if c in frame.columns and pd.api.types.is_numeric_dtype(frame[c])]


def fit_predict(train: pd.DataFrame, pred: pd.DataFrame, family: str, model_name: str) -> np.ndarray:
    cols = cols_for(train, family)
    X_train = train[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    X_pred = pred[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y = train["log_residual"].clip(-0.55, 0.55).to_numpy(float)
    weights = np.power(np.maximum(train["target"].to_numpy(float), 1.0), 0.35) * (1.0 + train["comm_large_route_gate"].to_numpy(float))
    if model_name == "ridge":
        model = make_pipeline(StandardScaler(), Ridge(alpha=20.0))
        model.fit(X_train, y, ridge__sample_weight=weights)
    elif model_name == "lgbm":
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
    else:
        raise KeyError(model_name)
    return np.clip(model.predict(X_pred), -0.30, 0.30)


def gate_values(frame: pd.DataFrame, raw_resid: np.ndarray, gate_name: str) -> np.ndarray:
    if gate_name == "all":
        gate = np.ones(len(frame), dtype=float)
    elif gate_name == "route_large":
        gate = frame["route_large_gate"].to_numpy(float)
    elif gate_name == "comm_large":
        gate = frame["comm_large_gate"].to_numpy(float)
    elif gate_name == "comm_or_route_large":
        gate = frame["comm_large_route_gate"].to_numpy(float)
    elif gate_name == "positive_large":
        gate = frame["comm_large_route_gate"].to_numpy(float) * (raw_resid > 0.0).astype(float)
    elif gate_name == "negative_large":
        gate = frame["comm_large_route_gate"].to_numpy(float) * (raw_resid < 0.0).astype(float)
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


def target_metric(split: str, dataset: str, experiment: str, commodity: str, commodity_target: pd.DataFrame, pred: pd.DataFrame) -> dict[str, object]:
    actual = commodity_target[commodity_target["commodity"].eq(commodity)].merge(pred[ENTITY + ["pred"]], on=ENTITY, how="left").fillna({"pred": 0.0})
    return {"experiment": experiment, "split": split, "dataset": dataset, "commodity": commodity, **metrics(actual["tons"], actual["pred"])}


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


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    metric_rows = []
    target_rows = []
    leakage_rows = []
    model_specs = [
        ("lgbm_external_scale", "external_scale", "lgbm"),
    ]
    shrinks = [0.16, 0.24, 0.32]
    gates = ["route_large", "comm_large", "positive_large", "negative_large"]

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

            for commodity in TARGET_COMMODITIES:
                train = prepare_train_frame(train_all[train_all["commodity"].eq(commodity)].copy(), commodity, state_year, national)
                pred_target = prepare_pred_frame(pred_all[pred_all["commodity"].eq(commodity)].copy(), commodity, target_year, state_year, national)
                if len(train) < 80 or pred_target.empty:
                    continue
                raw_by_model = {label: fit_predict(train, pred_target, family, model_name) for label, family, model_name in model_specs}
                for label, raw_resid in raw_by_model.items():
                    for gate_name in gates:
                        gate = gate_values(pred_target, raw_resid, gate_name)
                        for shrink in shrinks:
                            pred = base_pred.copy()
                            mask = pred["commodity"].eq(commodity)
                            pred.loc[mask, "pred"] = corrected_values(pred.loc[mask, "pred"], raw_resid, shrink, gate)
                            scaled = scalar_normalize(pred, route_model_target, strength=1.0, cap=(0.85, 1.15))
                            exp = f"{commodity}__{label}__{gate_name}__shrink_{shrink:.2f}__route_focus_scaled"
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
            print(board.head(40).to_string(index=False))
    target_board = weighted_target_board(target_df)
    target_board.to_csv(RESULT_ROOT / "target_commodity_weighted_leaderboard.csv", index=False)
    print("\ntarget commodity leaderboard")
    print(target_board.groupby(["dataset", "commodity"]).head(8).to_string(index=False))


if __name__ == "__main__":
    run()
