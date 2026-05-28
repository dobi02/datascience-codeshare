from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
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
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round1201_to_1260_fuel_oils_boosting"
RANDOM_STATE = 20260520
TARGET_COMMODITY = "Fuel oils"

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)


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
FUEL_FEATURES = [
    "fuel_recent_share",
    "fuel_oils_recent_share",
    "gasoline_recent_share",
    "fuel_oils_vs_gasoline_recent",
    "fuel_oils_recent_ratio",
    "fuel_oils_shock",
    "fuel_route_shock_share",
    "origin_ratio_pce_energy",
    "destination_ratio_pce_energy",
    "od_avg_ratio_pce_energy",
    "destination_ratio_hdd",
    "od_avg_ratio_hdd",
    "od_avg_ratio_gdp",
    "fuel_energy_gap",
    "fuel_hdd_gap",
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


def fuel_route_features(history: pd.DataFrame, target_routes: pd.DataFrame, target_year: int) -> pd.DataFrame:
    years = [target_year - 5, target_year - 4, target_year - 3]
    recent_year = target_year - 3
    hist = history[history["year"].isin(years)]
    comm = (
        hist[hist["commodity"].isin(["Fuel oils", "Gasoline"])]
        .groupby(ROUTE + ["commodity", "year"], as_index=False)["tons"]
        .sum()
    )
    wide = comm.pivot_table(index=ROUTE + ["commodity"], columns="year", values="tons", aggfunc="sum").reindex(columns=years)
    if wide.empty:
        out = target_routes[ROUTE].copy()
        for col in FUEL_FEATURES[:7]:
            out[col] = 0.0
        return out
    recent = wide[recent_year].fillna(0.0)
    prev_med = wide[[years[0], years[1]]].median(axis=1, skipna=True).fillna(0.0)
    ratio = (recent + 1.0) / (prev_med + 1.0)
    tab = pd.DataFrame({
        "origin": wide.index.get_level_values("origin"),
        "destination": wide.index.get_level_values("destination"),
        "commodity": wide.index.get_level_values("commodity"),
        "recent": recent.to_numpy(float),
        "ratio": ratio.to_numpy(float),
        "shock": ((ratio < 0.35) | (ratio > 2.75)).astype(float).to_numpy(float),
    })
    route_total = hist.groupby(ROUTE, as_index=False)["tons"].sum().rename(columns={"tons": "route_recent_all"})
    pivot = tab.pivot_table(index=ROUTE, columns="commodity", values="recent", aggfunc="sum", fill_value=0.0).reset_index()
    for col in ["Fuel oils", "Gasoline"]:
        if col not in pivot.columns:
            pivot[col] = 0.0
    shock = tab.groupby(ROUTE, as_index=False).agg(fuel_route_shock_share=("shock", "mean"))
    fuel_ratio = tab[tab["commodity"].eq("Fuel oils")][ROUTE + ["ratio", "shock"]].rename(
        columns={"ratio": "fuel_oils_recent_ratio", "shock": "fuel_oils_shock"}
    )
    out = target_routes[ROUTE].merge(pivot, on=ROUTE, how="left").merge(route_total, on=ROUTE, how="left")
    out = out.merge(shock, on=ROUTE, how="left").merge(fuel_ratio, on=ROUTE, how="left")
    out["fuel_recent_share"] = (out["Fuel oils"].fillna(0.0) + out["Gasoline"].fillna(0.0)) / out["route_recent_all"].replace(0.0, np.nan)
    out["fuel_oils_recent_share"] = out["Fuel oils"].fillna(0.0) / out["route_recent_all"].replace(0.0, np.nan)
    out["gasoline_recent_share"] = out["Gasoline"].fillna(0.0) / out["route_recent_all"].replace(0.0, np.nan)
    out["fuel_oils_vs_gasoline_recent"] = (out["Fuel oils"].fillna(0.0) + 1.0) / (out["Gasoline"].fillna(0.0) + 1.0)
    return out[ROUTE + FUEL_FEATURES[:7]].replace([np.inf, -np.inf], np.nan).fillna(0.0)


def add_fuel_features(frame: pd.DataFrame, history: pd.DataFrame, target_year: int, state_year: pd.DataFrame, national: pd.DataFrame) -> pd.DataFrame:
    out = add_basic_features(frame)
    route_features = fuel_route_features(history, out[ROUTE].drop_duplicates(), target_year)
    factors = factor_frame(out[ROUTE].drop_duplicates(), target_year, state_year, national)
    keep = [c for c in FUEL_FEATURES[7:13] if c in factors.columns]
    out = out.merge(route_features, on=ROUTE, how="left").merge(factors[ROUTE + keep], on=ROUTE, how="left")
    for col in FUEL_FEATURES:
        if col not in out.columns:
            out[col] = 0.0 if col.startswith("fuel") else 1.0
    out["fuel_energy_gap"] = np.log(out["fuel_oils_recent_ratio"].clip(0.05, 20.0)) - np.log(out["od_avg_ratio_pce_energy"].clip(0.50, 2.0))
    out["fuel_hdd_gap"] = np.log(out["fuel_oils_recent_ratio"].clip(0.05, 20.0)) - np.log(out["od_avg_ratio_hdd"].clip(0.50, 2.0))
    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def cols_for(frame: pd.DataFrame, family: str) -> list[str]:
    if family == "base":
        candidates = BASE_FEATURES
    elif family == "fuel":
        candidates = BASE_FEATURES + FUEL_FEATURES
    elif family == "full":
        candidates = BASE_FEATURES + ROUTE_FEATURES + FUEL_FEATURES
    else:
        raise KeyError(family)
    return [c for c in candidates if c in frame.columns and pd.api.types.is_numeric_dtype(frame[c])]


def fit_predict(train: pd.DataFrame, pred: pd.DataFrame, family: str, model_name: str) -> np.ndarray:
    cols = cols_for(train, family)
    X_train = train[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    X_pred = pred[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y = train["log_residual"].clip(-0.55, 0.55).to_numpy(float)
    weights = np.power(np.maximum(train["target"].to_numpy(float), 1.0), 0.25)
    if model_name == "ridge":
        model = make_pipeline(StandardScaler(), Ridge(alpha=15.0))
        model.fit(X_train, y, ridge__sample_weight=weights)
    elif model_name == "hgb":
        model = HistGradientBoostingRegressor(
            loss="squared_error", learning_rate=0.035, max_iter=90, max_leaf_nodes=8,
            min_samples_leaf=30, l2_regularization=1.0, random_state=RANDOM_STATE,
        )
        model.fit(X_train, y, sample_weight=weights)
    elif model_name == "gbr":
        model = GradientBoostingRegressor(
            n_estimators=120, learning_rate=0.025, max_depth=2, min_samples_leaf=25,
            subsample=0.85, random_state=RANDOM_STATE,
        )
        model.fit(X_train, y, sample_weight=weights)
    elif model_name == "lgbm":
        model = LGBMRegressor(
            objective="regression", n_estimators=160, learning_rate=0.025, num_leaves=7,
            max_depth=3, min_child_samples=35, subsample=0.85, colsample_bytree=0.85,
            reg_lambda=12.0, random_state=RANDOM_STATE, n_jobs=1, verbose=-1,
        )
        model.fit(X_train, y, sample_weight=weights)
    else:
        raise KeyError(model_name)
    return np.clip(model.predict(X_pred), -0.30, 0.30)


def corrected_values(base: pd.Series, raw_resid: np.ndarray, shrink: float) -> np.ndarray:
    pred = np.expm1(np.log1p(base.clip(lower=0.0).to_numpy(float)) + shrink * raw_resid)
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


def weighted_target_board(target_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (dataset, exp), group in target_df.groupby(["dataset", "experiment"]):
        if set(group["split"]) != set(SPLITS):
            continue
        row = {"dataset": dataset, "experiment": exp}
        for metric in ["rmse", "mae", "wmape", "rmsle", "r2"]:
            row[f"weighted_{metric}"] = float(sum(WEIGHTS[s] * group.loc[group["split"].eq(s), metric].iloc[0] for s in SPLITS))
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["dataset", "weighted_rmse"]).reset_index(drop=True)


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    metric_rows = []
    target_rows = []
    leakage_rows = []
    model_specs = [
        ("ridge_base", "base", "ridge"),
        ("ridge_fuel", "fuel", "ridge"),
        ("ridge_full", "full", "ridge"),
        ("hgb_fuel", "fuel", "hgb"),
        ("hgb_full", "full", "hgb"),
        ("gbr_fuel", "fuel", "gbr"),
        ("lgbm_fuel", "fuel", "lgbm"),
        ("lgbm_full", "full", "lgbm"),
    ]
    shrinks = [0.05, 0.08, 0.10, 0.14, 0.18, 0.22]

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
            train = add_fuel_features(train_all[train_all["commodity"].eq(TARGET_COMMODITY)].copy(), history, target_year, state_year, national)
            pred_target = add_fuel_features(pred_all[pred_all["commodity"].eq(TARGET_COMMODITY)].copy(), history, target_year, state_year, national)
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
            raw_by_model["blend_ridge_lgbm_fuel"] = 0.50 * raw_by_model["ridge_fuel"] + 0.50 * raw_by_model["lgbm_fuel"]
            raw_by_model["blend_hgb_lgbm_fuel"] = 0.50 * raw_by_model["hgb_fuel"] + 0.50 * raw_by_model["lgbm_fuel"]

            for label, raw_resid in raw_by_model.items():
                for shrink in shrinks:
                    pred = base_pred.copy()
                    mask = pred["commodity"].eq(TARGET_COMMODITY)
                    pred.loc[mask, "pred"] = corrected_values(pred.loc[mask, "pred"], raw_resid, shrink)
                    exp = f"fuel_oils__{label}__shrink_{shrink:.2f}"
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
