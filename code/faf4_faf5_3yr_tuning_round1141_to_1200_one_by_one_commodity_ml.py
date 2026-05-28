from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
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


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round1141_to_1200_one_by_one_commodity_ml"
RANDOM_STATE = 20260520

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)


FOCUS_COMMODITIES = ["Natural sands", "Gravel", "Cereal grains", "Logs", "Fuel oils", "Gasoline", "Coal"]
COMMODITY_KIND = {
    "Natural sands": "bulk",
    "Gravel": "bulk",
    "Coal": "energy_bulk",
    "Cereal grains": "ag",
    "Logs": "ag",
    "Fuel oils": "fuel",
    "Gasoline": "fuel",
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
CUSTOM_FEATURES = [
    "recent_minus_median",
    "wmean_minus_median",
    "repair_minus_recent",
    "share_x_instability",
    "vol_x_route_vol",
    "recent_ratio_x_external",
    "kind_bulk_signal",
    "kind_ag_signal",
    "kind_fuel_signal",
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


def add_engineered_features(frame: pd.DataFrame, commodity: str | None = None) -> pd.DataFrame:
    out = frame.copy()
    prev = out[["comm_lag5", "comm_lag4"]].median(axis=1).fillna(0.0)
    recent = out["comm_lag3"].fillna(0.0)
    out["comm_repair_recent"] = np.minimum(np.maximum(recent, 0.35 * prev), 2.75 * prev)
    out["recent_minus_median"] = out["comm_lag3"] - out["comm_median3"]
    out["wmean_minus_median"] = out["comm_wmean3"] - out["comm_median3"]
    out["repair_minus_recent"] = out["comm_repair_recent"] - out["comm_lag3"]
    share = out.get("comm_share_of_route_base", pd.Series(0.0, index=out.index)).fillna(0.0)
    instability = out.get("commodity_instability_gate", pd.Series(0.0, index=out.index)).fillna(0.0)
    external = out.get("external_abs_move_max", pd.Series(0.0, index=out.index)).fillna(0.0)
    route_vol = out.get("route_volatility", pd.Series(0.0, index=out.index)).fillna(0.0)
    out["share_x_instability"] = share * instability
    out["vol_x_route_vol"] = out["comm_volatility"].fillna(0.0) * route_vol
    out["recent_ratio_x_external"] = np.log(out["comm_recent_ratio"].clip(0.05, 20.0)) * external
    kind = COMMODITY_KIND.get(commodity or "", "")
    out["kind_bulk_signal"] = 0.0
    out["kind_ag_signal"] = 0.0
    out["kind_fuel_signal"] = 0.0
    if kind in {"bulk", "energy_bulk"}:
        out["kind_bulk_signal"] = out["share_x_instability"] + out["vol_x_route_vol"]
    if kind == "ag":
        out["kind_ag_signal"] = out["recent_ratio_x_external"] + out["repair_minus_recent"] / (out["comm_avg3"].abs() + 1.0)
    if kind == "fuel":
        out["kind_fuel_signal"] = out["recent_ratio_x_external"] + out.get("focus_shock_share", 0.0)
    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def cols_for(frame: pd.DataFrame, family: str) -> list[str]:
    if family == "base":
        candidates = BASE_FEATURES
    elif family == "base_route":
        candidates = BASE_FEATURES + ROUTE_FEATURES
    elif family == "custom":
        candidates = BASE_FEATURES + ROUTE_FEATURES + CUSTOM_FEATURES
    else:
        raise KeyError(family)
    return [c for c in candidates if c in frame.columns and pd.api.types.is_numeric_dtype(frame[c])]


def predict_residual(train: pd.DataFrame, pred: pd.DataFrame, family: str, model_name: str) -> np.ndarray:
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
            loss="squared_error",
            learning_rate=0.035,
            max_iter=70,
            max_leaf_nodes=8,
            min_samples_leaf=35,
            l2_regularization=1.0,
            random_state=RANDOM_STATE,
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


def target_commodity_metric(split: str, dataset: str, experiment: str, commodity: str, commodity_target: pd.DataFrame, pred: pd.DataFrame) -> dict[str, object]:
    actual = commodity_target[commodity_target["commodity"].eq(commodity)].merge(pred[ENTITY + ["pred"]], on=ENTITY, how="left").fillna({"pred": 0.0})
    vals = metrics(actual["tons"], actual["pred"])
    return {"experiment": experiment, "split": split, "dataset": dataset, "commodity": commodity, **vals}


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    metric_rows = []
    target_rows = []
    leakage_rows = []
    model_specs = [
        ("bias", "base", "bias"),
        ("ridge_base", "base", "ridge"),
        ("ridge_custom", "custom", "ridge"),
        ("hgb_custom", "custom", "hgb"),
    ]
    shrinks = [0.05, 0.10, 0.20]

    for split in SPLITS:
        raw = load_split(split)
        route_model_cache: dict[str, pd.DataFrame] = {}
        for dataset, history, route_target, commodity_target in [
            ("val", raw["train"], raw["val"], raw["val_commodity"]),
            ("test", pd.concat([raw["train"], raw["context"]], ignore_index=True), raw["test"], raw["test_commodity"]),
        ]:
            target_year = int(route_target["year"].iloc[0])
            leakage_rows.append({"split": split, "dataset": dataset, "target_year": target_year, "max_feature_year": target_year - 3})
            train_all = training_commodity_frame(history, state_year, national)
            pred_all = commodity_frame(history, commodity_target[ENTITY], target_year, state_year, national)
            base_pred = pred_all[ENTITY + ["commodity_group", "base_comm_pred"]].rename(columns={"base_comm_pred": "pred"})
            add_metric_rows(metric_rows, "base_all_commodities", split, dataset, route_target, commodity_target, base_pred)

            if dataset not in route_model_cache:
                route_train = add_residual_target(train_focus_frame(history, state_year, national), "prior_shrink075")
                route_frame = focus_frame(history, route_target[ROUTE], target_year, state_year, national)
                route_raw = fit_route_models(route_train, route_frame)["hgb_focus_resid"]
                route_pred = route_prediction(route_frame, route_raw, route_frame["commodity_instability_gate"].to_numpy(float), 0.16)
                route_model_cache[dataset] = route_pred_to_target(route_pred)

            scaled_base = scalar_normalize(base_pred, route_model_cache[dataset], strength=1.0, cap=(0.85, 1.15))
            add_metric_rows(metric_rows, "base_all_commodities__route_focus_scaled", split, dataset, route_target, commodity_target, scaled_base)

            for commodity in FOCUS_COMMODITIES:
                train_comm = add_engineered_features(train_all[train_all["commodity"].eq(commodity)].copy(), commodity)
                pred_comm = add_engineered_features(pred_all[pred_all["commodity"].eq(commodity)].copy(), commodity)
                if len(train_comm) < 80 or pred_comm.empty:
                    continue

                raw_by_model: dict[str, np.ndarray] = {}
                for model_label, family, model_name in model_specs:
                    if model_name == "bias":
                        raw_by_model[model_label] = np.full(len(pred_comm), float(train_comm["log_residual"].clip(-0.35, 0.35).median()))
                        continue
                    if model_name == "hgb" and len(train_comm) < 300:
                        continue
                    raw_by_model[model_label] = predict_residual(train_comm, pred_comm, family, model_name)

                for model_label, raw_resid in raw_by_model.items():
                    for shrink in shrinks:
                        pred = base_pred.copy()
                        mask = pred["commodity"].eq(commodity)
                        pred.loc[mask, "pred"] = corrected_values(pred.loc[mask, "pred"], raw_resid, shrink)
                        exp = f"{commodity}__{model_label}__shrink_{shrink:.2f}"
                        add_metric_rows(metric_rows, exp, split, dataset, route_target, commodity_target, pred)
                        target_rows.append(target_commodity_metric(split, dataset, exp, commodity, commodity_target, pred))

                        scaled = scalar_normalize(pred, route_model_cache[dataset], strength=1.0, cap=(0.85, 1.15))
                        scaled_exp = f"{exp}__route_focus_scaled"
                        add_metric_rows(metric_rows, scaled_exp, split, dataset, route_target, commodity_target, scaled)
                        target_rows.append(target_commodity_metric(split, dataset, scaled_exp, commodity, commodity_target, scaled))

    metric_df = pd.DataFrame(metric_rows)
    metric_df.to_csv(RESULT_ROOT / "split_metrics.csv", index=False)
    pd.DataFrame(target_rows).to_csv(RESULT_ROOT / "target_commodity_metrics.csv", index=False)
    pd.DataFrame(leakage_rows).to_csv(RESULT_ROOT / "leakage_audit.csv", index=False)

    for dataset in ["val", "test"]:
        for level in ["route", "commodity"]:
            board = weighted_board(metric_df, dataset, level)
            board.to_csv(RESULT_ROOT / f"{dataset}_{level}_weighted_leaderboard.csv", index=False)
            print(f"\n{dataset} {level} leaderboard")
            print(board.head(30).to_string(index=False))

    target_df = pd.DataFrame(target_rows)
    summary_rows = []
    for (dataset, commodity, experiment), group in target_df.groupby(["dataset", "commodity", "experiment"]):
        if set(group["split"]) != set(SPLITS):
            continue
        summary_rows.append({
            "dataset": dataset,
            "commodity": commodity,
            "experiment": experiment,
            "weighted_rmse": float(sum(WEIGHTS[s] * group.loc[group["split"].eq(s), "rmse"].iloc[0] for s in SPLITS)),
            "weighted_mae": float(sum(WEIGHTS[s] * group.loc[group["split"].eq(s), "mae"].iloc[0] for s in SPLITS)),
            "weighted_wmape": float(sum(WEIGHTS[s] * group.loc[group["split"].eq(s), "wmape"].iloc[0] for s in SPLITS)),
        })
    target_summary = pd.DataFrame(summary_rows).sort_values(["dataset", "commodity", "weighted_rmse"])
    target_summary.to_csv(RESULT_ROOT / "target_commodity_weighted_summary.csv", index=False)
    print("\ntarget commodity weighted summary")
    print(target_summary.groupby(["dataset", "commodity"]).head(3).to_string(index=False))


if __name__ == "__main__":
    run()
