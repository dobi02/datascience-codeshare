from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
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
from faf4_faf5_3yr_tuning_round1201_to_1260_fuel_oils_boosting import BASE_FEATURES, FUEL_FEATURES, ROUTE_FEATURES, TARGET_COMMODITY, add_fuel_features
from faf4_faf5_3yr_tuning_round1261_to_1320_fuel_oils_route_scale_gates import (
    SCALE_FEATURES,
    add_fuel_features_by_row_year,
    add_scale_features,
    weighted_board,
    weighted_target_board,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round1321_to_1380_fuel_oils_residual_memory"
RANDOM_STATE = 20260520

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

MEMORY_FEATURES = [
    "fuel_mem_count",
    "fuel_mem_last_log_resid",
    "fuel_mem_mean_log_resid",
    "fuel_mem_wmean_log_resid",
    "fuel_mem_last_abs_log_resid",
    "fuel_mem_same_sign_share",
    "fuel_mem_last_error",
    "fuel_mem_last_actual",
    "fuel_mem_last_base",
    "fuel_mem_under_gate",
    "fuel_mem_over_gate",
    "fuel_mem_conf_gate",
]


def fuel_base_for_year(history: pd.DataFrame, routes: pd.DataFrame, target_year: int) -> pd.DataFrame:
    years = [target_year - 5, target_year - 4, target_year - 3]
    hist = (
        history[history["year"].isin(years) & history["commodity"].eq(TARGET_COMMODITY)]
        .groupby(ROUTE + ["year"], as_index=False)["tons"]
        .sum()
        .pivot_table(index=ROUTE, columns="year", values="tons", aggfunc="sum")
        .reindex(columns=years)
    )
    if hist.empty:
        out = routes[ROUTE].drop_duplicates().copy()
        out["base"] = 0.0
        return out
    base = hist.median(axis=1, skipna=True).fillna(0.0).reset_index(name="base")
    return routes[ROUTE].drop_duplicates().merge(base, on=ROUTE, how="left").fillna({"base": 0.0})


def fuel_actual_for_year(history: pd.DataFrame, target_year: int) -> pd.DataFrame:
    return (
        history[history["year"].eq(target_year) & history["commodity"].eq(TARGET_COMMODITY)]
        .groupby(ROUTE, as_index=False)["tons"]
        .sum()
        .rename(columns={"tons": "actual"})
    )


def residual_memory_table(history: pd.DataFrame, routes: pd.DataFrame, target_year: int) -> pd.DataFrame:
    cutoff = target_year - 3
    min_year = int(history["year"].min()) + 5
    rows = []
    for past_year in range(min_year, cutoff + 1):
        actual = fuel_actual_for_year(history, past_year)
        if actual.empty:
            continue
        base = fuel_base_for_year(history, actual[ROUTE], past_year)
        part = actual.merge(base, on=ROUTE, how="left").fillna({"base": 0.0})
        part["past_year"] = past_year
        part["log_resid"] = np.log1p(part["actual"].clip(lower=0.0)) - np.log1p(part["base"].clip(lower=0.0))
        part["error"] = part["actual"] - part["base"]
        rows.append(part)
    if not rows:
        out = routes[ROUTE].drop_duplicates().copy()
        for col in MEMORY_FEATURES:
            out[col] = 0.0
        return out
    mem = pd.concat(rows, ignore_index=True).sort_values(ROUTE + ["past_year"])
    last = mem.groupby(ROUTE, as_index=False).tail(1)[ROUTE + ["log_resid", "error", "actual", "base"]].rename(
        columns={
            "log_resid": "fuel_mem_last_log_resid",
            "error": "fuel_mem_last_error",
            "actual": "fuel_mem_last_actual",
            "base": "fuel_mem_last_base",
        }
    )
    agg = mem.groupby(ROUTE, as_index=False).agg(
        fuel_mem_count=("log_resid", "size"),
        fuel_mem_mean_log_resid=("log_resid", "mean"),
        fuel_mem_same_sign_share=("log_resid", lambda s: float(max((s > 0).mean(), (s < 0).mean()))),
    )
    recent = mem.groupby(ROUTE).tail(3).copy()
    recent["w"] = recent.groupby(ROUTE).cumcount() + 1.0
    wmean = (
        recent.assign(weighted=lambda d: d["log_resid"] * d["w"])
        .groupby(ROUTE, as_index=False)
        .agg(weighted=("weighted", "sum"), weight=("w", "sum"))
    )
    wmean["fuel_mem_wmean_log_resid"] = wmean["weighted"] / wmean["weight"].replace(0.0, np.nan)
    out = routes[ROUTE].drop_duplicates().merge(agg, on=ROUTE, how="left").merge(last, on=ROUTE, how="left").merge(
        wmean[ROUTE + ["fuel_mem_wmean_log_resid"]], on=ROUTE, how="left"
    )
    out["fuel_mem_last_abs_log_resid"] = out["fuel_mem_last_log_resid"].abs()
    out["fuel_mem_under_gate"] = np.clip(out["fuel_mem_wmean_log_resid"] / 0.20, 0.0, 1.0)
    out["fuel_mem_over_gate"] = np.clip(-out["fuel_mem_wmean_log_resid"] / 0.20, 0.0, 1.0)
    out["fuel_mem_conf_gate"] = np.clip((out["fuel_mem_count"].fillna(0.0) - 1.0) / 2.0, 0.0, 1.0) * out["fuel_mem_same_sign_share"].fillna(0.0)
    for col in MEMORY_FEATURES:
        if col not in out.columns:
            out[col] = 0.0
    return out[ROUTE + MEMORY_FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0.0)


def add_memory_features(frame: pd.DataFrame, history: pd.DataFrame, target_year: int) -> pd.DataFrame:
    memory = residual_memory_table(history, frame[ROUTE].drop_duplicates(), target_year)
    return frame.merge(memory, on=ROUTE, how="left").replace([np.inf, -np.inf], np.nan).fillna(0.0)


def add_memory_features_by_row_year(frame: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    parts = []
    for target_year, part in frame.groupby("target_year", sort=True):
        parts.append(add_memory_features(part.copy(), history, int(target_year)))
    return pd.concat(parts, ignore_index=True)


def cols_for(frame: pd.DataFrame, family: str) -> list[str]:
    if family == "memory":
        candidates = BASE_FEATURES + FUEL_FEATURES + SCALE_FEATURES + MEMORY_FEATURES
    elif family == "full_memory":
        candidates = BASE_FEATURES + ROUTE_FEATURES + FUEL_FEATURES + SCALE_FEATURES + MEMORY_FEATURES
    else:
        raise KeyError(family)
    return [c for c in candidates if c in frame.columns and pd.api.types.is_numeric_dtype(frame[c])]


def fit_predict(train: pd.DataFrame, pred: pd.DataFrame, family: str, model_name: str) -> np.ndarray:
    cols = cols_for(train, family)
    X_train = train[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    X_pred = pred[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y = train["log_residual"].clip(-0.55, 0.55).to_numpy(float)
    weights = np.power(np.maximum(train["target"].to_numpy(float), 1.0), 0.35) * (
        1.0 + train["fuel_large_route_gate"].to_numpy(float) + train["fuel_mem_conf_gate"].to_numpy(float)
    )
    if model_name == "ridge":
        model = make_pipeline(StandardScaler(), Ridge(alpha=18.0))
        model.fit(X_train, y, ridge__sample_weight=weights)
    elif model_name == "lgbm":
        model = LGBMRegressor(
            objective="regression",
            n_estimators=180,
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
    if gate_name == "route_large":
        gate = frame["route_large_gate"].to_numpy(float)
    elif gate_name == "memory_conf":
        gate = frame["fuel_mem_conf_gate"].to_numpy(float)
    elif gate_name == "route_or_memory":
        gate = np.maximum(frame["route_large_gate"].to_numpy(float), frame["fuel_mem_conf_gate"].to_numpy(float))
    elif gate_name == "sign_agree":
        model_sign = np.sign(raw_resid)
        mem_sign = np.sign(frame["fuel_mem_wmean_log_resid"].to_numpy(float))
        gate = np.maximum(frame["route_large_gate"].to_numpy(float), frame["fuel_mem_conf_gate"].to_numpy(float) * (model_sign == mem_sign))
    elif gate_name == "under_only":
        gate = frame["fuel_mem_under_gate"].to_numpy(float) * (raw_resid > 0.0).astype(float)
    elif gate_name == "over_only":
        gate = frame["fuel_mem_over_gate"].to_numpy(float) * (raw_resid < 0.0).astype(float)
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
        ("ridge_memory", "memory", "ridge"),
        ("lgbm_memory", "memory", "lgbm"),
        ("lgbm_full_memory", "full_memory", "lgbm"),
    ]
    shrinks = [0.14, 0.18, 0.22, 0.26, 0.30, 0.34]
    gates = ["route_large", "memory_conf", "route_or_memory", "sign_agree", "under_only", "over_only"]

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
            train = add_memory_features_by_row_year(
                add_scale_features(add_fuel_features_by_row_year(train_all[train_all["commodity"].eq(TARGET_COMMODITY)].copy(), history, state_year, national)),
                history,
            )
            pred_target = add_memory_features(
                add_scale_features(add_fuel_features(pred_all[pred_all["commodity"].eq(TARGET_COMMODITY)].copy(), history, target_year, state_year, national)),
                history,
                target_year,
            )
            base_pred = pred_all[ENTITY + ["commodity_group", "base_comm_pred"]].rename(columns={"base_comm_pred": "pred"})

            route_train = add_residual_target(train_focus_frame(history, state_year, national), "prior_shrink075")
            route_frame = focus_frame(history, route_target[ROUTE], target_year, state_year, national)
            route_raw = fit_route_models(route_train, route_frame)["hgb_focus_resid"]
            route_pred = route_prediction(route_frame, route_raw, route_frame["commodity_instability_gate"].to_numpy(float), 0.16)
            route_model_target = route_pred_to_target(route_pred)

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
                        scaled = scalar_normalize(pred, route_model_target, strength=1.0, cap=(0.85, 1.15))
                        exp = f"fuel_oils__{label}__{gate_name}__shrink_{shrink:.2f}__route_focus_scaled"
                        add_metric_rows(metric_rows, exp, split, dataset, route_target, commodity_target, scaled)
                        target_rows.append(target_metric(split, dataset, exp, commodity_target, scaled))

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
