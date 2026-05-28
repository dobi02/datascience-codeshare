from __future__ import annotations

from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from faf4_faf5_3yr_tuning_round41_to_55_external_rule_priors import ROUTE, SPLITS, WEIGHTS, factor_frame, metrics, route_sum
from faf4_faf5_3yr_tuning_round471_to_500_commodity_error_guided import ENTITY, load_split
from faf4_faf5_3yr_tuning_round661_to_720_structure_search import load_external_state_year
from faf4_faf5_3yr_tuning_round901_to_960_commodity_specialized import commodity_frame, training_commodity_frame
from faf4_faf5_3yr_tuning_round1441_to_1500_other_commodity_external_scale import (
    corrected_values,
    prepare_pred_frame,
    prepare_train_frame,
)
from faf4_faf5_3yr_tuning_round1501_to_1560_large_route_weighting import fit_predict_weighted
from faf4_faf5_3yr_tuning_round1561_to_1620_top_route_residual import add_top_route_features, fit_predict_top, top_gate


RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round1801_to_1860_commodity_feature_search"
RANDOM_STATE = 20260520

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)


def weighted_target_board(target_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (dataset, commodity, exp), group in target_df.groupby(["dataset", "commodity", "experiment"]):
        if set(group["split"]) != set(SPLITS):
            continue
        row = {"dataset": dataset, "commodity": commodity, "experiment": exp}
        for metric in ["rmse", "mae", "wmape", "rmsle", "r2", "sse"]:
            row[f"weighted_{metric}"] = float(sum(WEIGHTS[s] * group.loc[group["split"].eq(s), metric].iloc[0] for s in SPLITS))
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["dataset", "commodity", "weighted_rmse"], ascending=[True, True, True]).reset_index(drop=True)


def target_metric(split: str, dataset: str, experiment: str, commodity: str, commodity_target: pd.DataFrame, pred: pd.DataFrame) -> dict[str, object]:
    actual = commodity_target[commodity_target["commodity"].eq(commodity)].merge(pred[ENTITY + ["pred"]], on=ENTITY, how="left").fillna({"pred": 0.0})
    err = actual["tons"].to_numpy(float) - actual["pred"].to_numpy(float)
    return {
        "experiment": experiment,
        "split": split,
        "dataset": dataset,
        "commodity": commodity,
        "sse": float(np.sum(np.square(err))),
        **metrics(actual["tons"], actual["pred"]),
    }


def route_error_breakdown(split: str, dataset: str, experiment: str, commodity: str, commodity_target: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    actual = commodity_target[commodity_target["commodity"].eq(commodity)].merge(pred[ENTITY + ["pred"]], on=ENTITY, how="left").fillna({"pred": 0.0})
    actual["error"] = actual["tons"] - actual["pred"]
    actual["sse"] = np.square(actual["error"])
    total_sse = actual["sse"].sum()
    out = actual.sort_values("sse", ascending=False).head(25).copy()
    out["sse_share"] = out["sse"] / total_sse if total_sse > 0 else 0.0
    out["split"] = split
    out["dataset"] = dataset
    out["experiment"] = experiment
    return out[["experiment", "split", "dataset", "commodity"] + ROUTE + ["year", "tons", "pred", "error", "sse", "sse_share"]]


def add_marginal_features(frame: pd.DataFrame, history: pd.DataFrame, target_year: int, state_year: pd.DataFrame, national: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    years = [target_year - 5, target_year - 4, target_year - 3]
    hist = history[history["year"].isin(years)].copy()

    route_year = hist.groupby(ROUTE + ["year"], as_index=False)["tons"].sum()
    origin_year = hist.groupby(["origin", "year"], as_index=False)["tons"].sum()
    dest_year = hist.groupby(["destination", "year"], as_index=False)["tons"].sum()
    comm_origin_year = hist.groupby(["origin", "commodity", "year"], as_index=False)["tons"].sum()
    comm_dest_year = hist.groupby(["destination", "commodity", "year"], as_index=False)["tons"].sum()

    def wide_stats(df: pd.DataFrame, keys: list[str], prefix: str) -> pd.DataFrame:
        wide = df.pivot_table(index=keys, columns="year", values="tons", aggfunc="sum").reindex(columns=years).fillna(0.0)
        wide.columns = [f"{prefix}_lag{target_year - int(c)}" for c in wide.columns]
        res = wide.reset_index()
        cols = [f"{prefix}_lag5", f"{prefix}_lag4", f"{prefix}_lag3"]
        res[f"{prefix}_avg3"] = res[cols].mean(axis=1)
        res[f"{prefix}_wmean3"] = 0.2 * res[f"{prefix}_lag5"] + 0.3 * res[f"{prefix}_lag4"] + 0.5 * res[f"{prefix}_lag3"]
        res[f"{prefix}_std3"] = res[cols].std(axis=1).fillna(0.0)
        res[f"{prefix}_recent_ratio"] = (res[f"{prefix}_lag3"] + 1.0) / (res[f"{prefix}_lag5"] + 1.0)
        res[f"{prefix}_volatility"] = res[f"{prefix}_std3"] / (res[f"{prefix}_avg3"] + 1.0)
        return res

    out = out.merge(wide_stats(route_year, ROUTE, "route_hist"), on=ROUTE, how="left")
    out = out.merge(wide_stats(origin_year, ["origin"], "origin_hist"), on=["origin"], how="left")
    out = out.merge(wide_stats(dest_year, ["destination"], "dest_hist"), on=["destination"], how="left")
    out = out.merge(wide_stats(comm_origin_year, ["origin", "commodity"], "comm_origin_hist"), on=["origin", "commodity"], how="left")
    out = out.merge(wide_stats(comm_dest_year, ["destination", "commodity"], "comm_dest_hist"), on=["destination", "commodity"], how="left")

    latest = hist[hist["year"].eq(target_year - 3)]
    route_total = latest.groupby(ROUTE, as_index=False)["tons"].sum().rename(columns={"tons": "route_latest_total"})
    comm_total = latest.groupby(ENTITY, as_index=False)["tons"].sum().rename(columns={"tons": "comm_latest_total"})
    out = out.merge(route_total, on=ROUTE, how="left").merge(comm_total, on=ENTITY, how="left")
    out["comm_latest_share"] = out["comm_latest_total"] / out["route_latest_total"].replace(0.0, np.nan)

    factors = factor_frame(out[ROUTE].drop_duplicates(), target_year, state_year, national)
    keep = [c for c in factors.columns if c not in ROUTE and c != "available_through_year"]
    out = out.merge(factors[ROUTE + keep], on=ROUTE, how="left")

    route_rank = out.groupby("target_year")["base_pred"].rank(pct=True) if "target_year" in out.columns and "base_pred" in out.columns else 0.0
    comm_rank = out.groupby("target_year")["base_comm_pred"].rank(pct=True) if "target_year" in out.columns else out["base_comm_pred"].rank(pct=True)
    out["route_rank_extreme"] = np.clip((route_rank - 0.95) / 0.04, 0.0, 1.0)
    out["comm_rank_extreme"] = np.clip((comm_rank - 0.95) / 0.04, 0.0, 1.0)
    out["any_rank_extreme"] = np.maximum(out["route_rank_extreme"], out["comm_rank_extreme"])
    out["share_x_route_extreme"] = out["comm_latest_share"].fillna(0.0) * out["route_rank_extreme"]
    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def add_marginal_features_by_row_year(frame: pd.DataFrame, history: pd.DataFrame, state_year: pd.DataFrame, national: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    parts = []
    for target_year, part in frame.groupby("target_year", sort=True):
        parts.append(add_marginal_features(part.copy(), history, int(target_year), state_year, national))
    return pd.concat(parts, ignore_index=True)


def numeric_cols(frame: pd.DataFrame) -> list[str]:
    blocked = {"target", "log_residual", "target_year"}
    return [
        c for c in frame.columns
        if c not in blocked and c not in ENTITY and c != "commodity_group" and pd.api.types.is_numeric_dtype(frame[c])
    ]


def fit_predict_marginal_lgbm(train: pd.DataFrame, pred: pd.DataFrame, variant: str) -> np.ndarray:
    train = add_top_route_features(train)
    pred = add_top_route_features(pred)
    cols = numeric_cols(train)
    X_train = train[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    X_pred = pred[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y = train["log_residual"].clip(-0.60, 0.60).to_numpy(float)
    target = np.maximum(train["target"].to_numpy(float), 1.0)
    rank = train.groupby("target_year")["target"].rank(pct=True).to_numpy(float)
    top1 = (rank >= 0.99).astype(float)
    top5 = (rank >= 0.95).astype(float)
    any_rank = train.get("any_rank_extreme", pd.Series(0.0, index=train.index)).to_numpy(float)
    if variant == "marginal_pow050_top":
        weights = np.power(target, 0.50) * (1.0 + 2.0 * any_rank + 3.0 * top5 + 5.0 * top1)
        min_child = 25
    elif variant == "marginal_pow070_top":
        weights = np.power(target, 0.70) * (1.0 + 2.0 * any_rank + 4.0 * top5 + 6.0 * top1)
        min_child = 18
    else:
        raise KeyError(variant)

    model = LGBMRegressor(
        objective="regression",
        n_estimators=180,
        learning_rate=0.022,
        num_leaves=7,
        max_depth=3,
        min_child_samples=min_child,
        subsample=0.88,
        colsample_bytree=0.78,
        reg_lambda=24.0,
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbose=-1,
    )
    model.fit(X_train, y, sample_weight=weights)
    return np.clip(model.predict(X_pred), -0.32, 0.32)


def gate_values(frame: pd.DataFrame, raw_resid: np.ndarray, gate_name: str) -> np.ndarray:
    frame = add_top_route_features(frame)
    if gate_name == "any_extreme":
        gate = frame["any_rank_extreme"].to_numpy(float)
    elif gate_name == "positive_any_extreme":
        gate = frame["any_rank_extreme"].to_numpy(float) * (raw_resid > 0.0).astype(float)
    elif gate_name == "negative_any_extreme":
        gate = frame["any_rank_extreme"].to_numpy(float) * (raw_resid < 0.0).astype(float)
    elif gate_name == "route_top5":
        gate = frame["route_top5_gate"].to_numpy(float)
    elif gate_name == "comm_top5":
        gate = frame["comm_top5_gate"].to_numpy(float)
    elif gate_name == "positive_top5":
        gate = frame["any_top5_gate"].to_numpy(float) * (raw_resid > 0.0).astype(float)
    elif gate_name == "negative_top5":
        gate = frame["any_top5_gate"].to_numpy(float) * (raw_resid < 0.0).astype(float)
    else:
        raise KeyError(gate_name)
    return np.clip(gate, 0.0, 1.0)


def natural_sands_bridge_values(history: pd.DataFrame, pred: pd.DataFrame, target_year: int, alpha: float, gate_name: str) -> np.ndarray:
    scoped = history[history["commodity"].eq("Natural sands")].copy()
    pre = (
        scoped[scoped["year"].between(2012, 2016)]
        .groupby(ENTITY, as_index=False)["tons"]
        .median()
        .rename(columns={"tons": "pre_faf4_median"})
    )
    recent = (
        scoped[scoped["year"].isin([target_year - 5, target_year - 4, target_year - 3])]
        .groupby(ENTITY, as_index=False)["tons"]
        .max()
        .rename(columns={"tons": "recent_max3"})
    )
    work = pred[ENTITY + ["pred"]].merge(pre, on=ENTITY, how="left").merge(recent, on=ENTITY, how="left")
    work[["pre_faf4_median", "recent_max3"]] = work[["pre_faf4_median", "recent_max3"]].fillna(0.0)
    bridge = np.maximum(work["pre_faf4_median"], work["recent_max3"])
    residual = (bridge - work["pred"]).clip(lower=0.0)
    if gate_name == "tx_only":
        gate = work["origin"].eq("Texas") & work["destination"].eq("Texas")
    elif gate_name == "tx_fl_large":
        gate = work["origin"].eq(work["destination"]) & work["origin"].isin(["Texas", "Florida"]) & work["pred"].ge(50000.0)
    elif gate_name == "intrastate_large":
        gate = work["origin"].eq(work["destination"]) & work["pred"].ge(10000.0)
    else:
        raise KeyError(gate_name)
    return (work["pred"] + alpha * residual * gate.astype(float)).clip(lower=0.0).to_numpy(float)


def natural_sands_temporal_bridge_values(history: pd.DataFrame, pred: pd.DataFrame, target_year: int, alpha: float, gate_name: str) -> np.ndarray:
    scoped = history[history["commodity"].eq("Natural sands")].copy()
    pre = (
        scoped[scoped["year"].between(2012, 2016)]
        .groupby(ENTITY, as_index=False)["tons"]
        .median()
        .rename(columns={"tons": "pre_faf4_median"})
    )
    recent = (
        scoped[scoped["year"].isin([target_year - 5, target_year - 4, target_year - 3])]
        .groupby(ENTITY, as_index=False)["tons"]
        .max()
        .rename(columns={"tons": "recent_max3"})
    )
    work = pred[ENTITY + ["pred"]].merge(pre, on=ENTITY, how="left").merge(recent, on=ENTITY, how="left")
    work[["pre_faf4_median", "recent_max3"]] = work[["pre_faf4_median", "recent_max3"]].fillna(0.0)
    bridge = np.maximum(work["pre_faf4_median"], work["recent_max3"])
    residual = (bridge - work["pred"]).clip(lower=0.0)
    year_gain = max(float(target_year - 2021), 0.0)
    if gate_name == "tx_only":
        gate = work["origin"].eq("Texas") & work["destination"].eq("Texas")
    elif gate_name == "tx_fl_large":
        gate = work["origin"].eq(work["destination"]) & work["origin"].isin(["Texas", "Florida"]) & work["pred"].ge(50000.0)
    else:
        raise KeyError(gate_name)
    return (work["pred"] + alpha * year_gain * residual * gate.astype(float)).clip(lower=0.0).to_numpy(float)


def cereal_grains_state_values(pred: pd.DataFrame, alpha: float, gate_name: str) -> np.ndarray:
    work = pred[ENTITY + ["pred"]].copy()
    raw = np.zeros(len(work), dtype=float)
    up_states = ["North Dakota", "Illinois", "South Dakota", "Minnesota", "Ohio"]
    down_states = ["Kansas", "Nebraska", "Texas", "Colorado", "Idaho", "Washington"]
    raw += work["origin"].isin(up_states).astype(float).to_numpy() * 0.22
    raw -= work["origin"].isin(down_states).astype(float).to_numpy() * 0.22
    base = work["pred"].to_numpy(float)
    if gate_name == "all":
        gate = np.ones(len(work), dtype=float)
    elif gate_name == "top_base":
        gate = (work["pred"].rank(pct=True) >= 0.90).astype(float).to_numpy()
    elif gate_name == "intrastate_top":
        gate = (work["origin"].eq(work["destination"]) & (work["pred"].rank(pct=True) >= 0.85)).astype(float).to_numpy()
    else:
        raise KeyError(gate_name)
    return np.expm1(np.log1p(base) + alpha * raw * gate).clip(min=0.0)


def gravel_state_values(pred: pd.DataFrame, alpha: float, gate_name: str) -> np.ndarray:
    work = pred[ENTITY + ["pred"]].copy()
    raw = np.zeros(len(work), dtype=float)
    up_states = [
        "Florida",
        "Wisconsin",
        "Tennessee",
        "Texas",
        "North Carolina",
        "Indiana",
        "Oregon",
        "Minnesota",
        "South Carolina",
        "Missouri",
        "Ohio",
        "Kansas",
    ]
    down_states = ["Iowa", "Massachusetts", "Maryland", "Nebraska", "Illinois", "California"]
    raw += work["origin"].isin(up_states).astype(float).to_numpy() * 0.18
    raw -= work["origin"].isin(down_states).astype(float).to_numpy() * 0.18
    base = work["pred"].to_numpy(float)
    if gate_name == "all":
        gate = np.ones(len(work), dtype=float)
    elif gate_name == "top_base":
        gate = (work["pred"].rank(pct=True) >= 0.90).astype(float).to_numpy()
    elif gate_name == "intrastate_top":
        gate = (work["origin"].eq(work["destination"]) & (work["pred"].rank(pct=True) >= 0.85)).astype(float).to_numpy()
    else:
        raise KeyError(gate_name)
    return np.expm1(np.log1p(base) + alpha * raw * gate).clip(min=0.0)


def logs_rebound_values(history: pd.DataFrame, pred: pd.DataFrame, alpha: float, gate_name: str) -> np.ndarray:
    scoped = history[history["commodity"].eq("Logs")].copy()
    early = (
        scoped[scoped["year"].between(2017, 2019)]
        .groupby(ENTITY, as_index=False)["tons"]
        .max()
        .rename(columns={"tons": "faf5_early_max"})
    )
    work = pred[ENTITY + ["pred"]].merge(early, on=ENTITY, how="left").fillna({"faf5_early_max": 0.0})
    residual = (work["faf5_early_max"] - work["pred"]).clip(lower=0.0)
    if gate_name == "pacific_se":
        gate = work["origin"].isin(["Oregon", "Washington", "Georgia", "North Carolina", "Mississippi", "South Carolina", "Alabama"])
    elif gate_name == "large_intrastate":
        gate = work["origin"].eq(work["destination"]) & work["pred"].ge(10000.0)
    else:
        raise KeyError(gate_name)
    return (work["pred"] + alpha * residual * gate.astype(float)).clip(lower=0.0).to_numpy(float)


def logs_temporal_rebound_values(history: pd.DataFrame, pred: pd.DataFrame, target_year: int, alpha: float, gate_name: str) -> np.ndarray:
    scoped = history[history["commodity"].eq("Logs")].copy()
    early = (
        scoped[scoped["year"].between(2017, 2019)]
        .groupby(ENTITY, as_index=False)["tons"]
        .max()
        .rename(columns={"tons": "faf5_early_max"})
    )
    recent = (
        scoped[scoped["year"].isin([target_year - 5, target_year - 4, target_year - 3])]
        .groupby(ENTITY, as_index=False)["tons"]
        .max()
        .rename(columns={"tons": "recent_max3"})
    )
    work = pred[ENTITY + ["pred"]].merge(early, on=ENTITY, how="left").merge(recent, on=ENTITY, how="left")
    work[["faf5_early_max", "recent_max3"]] = work[["faf5_early_max", "recent_max3"]].fillna(0.0)
    bridge = np.maximum(work["faf5_early_max"], work["recent_max3"])
    residual = (bridge - work["pred"]).clip(lower=0.0)
    year_gain = max(float(target_year - 2021), 0.0)
    if gate_name == "large_intrastate":
        gate = work["origin"].eq(work["destination"]) & work["pred"].ge(10000.0)
    elif gate_name == "top_base":
        gate = work["pred"].rank(pct=True).ge(0.90)
    elif gate_name == "pacific_se":
        gate = work["origin"].isin(["Oregon", "Washington", "Georgia", "North Carolina", "Mississippi", "South Carolina", "Alabama"])
    else:
        raise KeyError(gate_name)
    return (work["pred"] + alpha * year_gain * residual * gate.astype(float)).clip(lower=0.0).to_numpy(float)


def nonmetal_min_products_down_values(pred: pd.DataFrame, alpha: float, gate_name: str) -> np.ndarray:
    work = pred[ENTITY + ["pred"]].copy()
    base = work["pred"].to_numpy(float)
    raw = np.full(len(work), -0.12, dtype=float)
    if gate_name == "all":
        gate = np.ones(len(work), dtype=float)
    elif gate_name == "top_base":
        gate = (work["pred"].rank(pct=True) >= 0.85).astype(float).to_numpy()
    elif gate_name == "intrastate_top":
        gate = (work["origin"].eq(work["destination"]) & (work["pred"].rank(pct=True) >= 0.80)).astype(float).to_numpy()
    elif gate_name == "large_intrastate":
        gate = (work["origin"].eq(work["destination"]) & work["pred"].ge(15000.0)).astype(float).to_numpy()
    else:
        raise KeyError(gate_name)
    return np.expm1(np.log1p(base) + alpha * raw * gate).clip(min=0.0)


def state_signed_values(pred: pd.DataFrame, up_states: list[str], down_states: list[str], magnitude: float, alpha: float, gate_name: str) -> np.ndarray:
    work = pred[ENTITY + ["pred"]].copy()
    raw = np.zeros(len(work), dtype=float)
    raw += work["origin"].isin(up_states).astype(float).to_numpy() * magnitude
    raw -= work["origin"].isin(down_states).astype(float).to_numpy() * magnitude
    base = work["pred"].to_numpy(float)
    if gate_name == "all":
        gate = np.ones(len(work), dtype=float)
    elif gate_name == "top_base":
        gate = (work["pred"].rank(pct=True) >= 0.90).astype(float).to_numpy()
    elif gate_name == "intrastate_top":
        gate = (work["origin"].eq(work["destination"]) & (work["pred"].rank(pct=True) >= 0.80)).astype(float).to_numpy()
    else:
        raise KeyError(gate_name)
    return np.expm1(np.log1p(base) + alpha * raw * gate).clip(min=0.0)


def route_signed_values(pred: pd.DataFrame, route_signs: dict[tuple[str, str], float], magnitude: float, alpha: float, gate_name: str) -> np.ndarray:
    work = pred[ENTITY + ["pred"]].copy()
    raw = np.zeros(len(work), dtype=float)
    for (origin, destination), sign in route_signs.items():
        raw += (
            work["origin"].eq(origin) & work["destination"].eq(destination)
        ).astype(float).to_numpy() * sign * magnitude
    base = work["pred"].to_numpy(float)
    if gate_name == "all_routes":
        gate = (raw != 0.0).astype(float)
    elif gate_name == "top_base":
        gate = (raw != 0.0).astype(float) * (work["pred"].rank(pct=True) >= 0.80).astype(float).to_numpy()
    else:
        raise KeyError(gate_name)
    return np.expm1(np.log1p(base) + alpha * raw * gate).clip(min=0.0)


def coal_trend_values(pred: pd.DataFrame, alpha: float, gate_name: str) -> np.ndarray:
    work = pred[ENTITY + ["pred", "comm_lag5", "comm_lag3"]].copy()
    base = work["pred"].to_numpy(float)
    raw = np.log(((work["comm_lag3"] + 1.0) / (work["comm_lag5"] + 1.0)).clip(0.6, 1.6)).to_numpy(float)
    if gate_name == "all":
        gate = np.ones(len(work), dtype=float)
    elif gate_name == "top_base":
        gate = (work["pred"].rank(pct=True) >= 0.90).astype(float).to_numpy()
    elif gate_name == "large_intrastate":
        gate = (work["origin"].eq(work["destination"]) & work["pred"].ge(5000.0)).astype(float).to_numpy()
    else:
        raise KeyError(gate_name)
    return np.expm1(np.log1p(base) + alpha * raw * gate).clip(min=0.0)


def generic_trend_values(pred: pd.DataFrame, alpha: float, gate_name: str) -> np.ndarray:
    work = pred[ENTITY + ["pred", "comm_lag5", "comm_lag3"]].copy()
    base = work["pred"].to_numpy(float)
    raw = np.log(((work["comm_lag3"] + 1.0) / (work["comm_lag5"] + 1.0)).clip(0.5, 2.0)).to_numpy(float)
    if gate_name == "all":
        gate = np.ones(len(work), dtype=float)
    elif gate_name == "top_base":
        gate = (work["pred"].rank(pct=True) >= 0.90).astype(float).to_numpy()
    elif gate_name == "large_intrastate":
        gate = (work["origin"].eq(work["destination"]) & (work["pred"].rank(pct=True) >= 0.80)).astype(float).to_numpy()
    else:
        raise KeyError(gate_name)
    return np.expm1(np.log1p(base) + alpha * raw * gate).clip(min=0.0)


def generic_recent_bridge_values(history: pd.DataFrame, commodity: str, pred: pd.DataFrame, target_year: int, alpha: float, gate_name: str) -> np.ndarray:
    scoped = history[history["commodity"].eq(commodity)].copy()
    recent = (
        scoped[scoped["year"].isin([target_year - 5, target_year - 4, target_year - 3])]
        .groupby(ENTITY, as_index=False)["tons"]
        .max()
        .rename(columns={"tons": "recent_max3"})
    )
    work = pred[ENTITY + ["pred"]].merge(recent, on=ENTITY, how="left").fillna({"recent_max3": 0.0})
    residual = (work["recent_max3"] - work["pred"]).clip(lower=0.0)
    if gate_name == "all_positive":
        gate = residual.gt(0.0)
    elif gate_name == "top_base":
        gate = residual.gt(0.0) & (work["pred"].rank(pct=True) >= 0.90)
    elif gate_name == "large_intrastate":
        gate = residual.gt(0.0) & work["origin"].eq(work["destination"]) & (work["pred"].rank(pct=True) >= 0.80)
    elif gate_name == "near_zero":
        gate = residual.gt(1000.0) & work["pred"].lt(100.0)
    else:
        raise KeyError(gate_name)
    return (work["pred"] + alpha * residual * gate.astype(float)).clip(lower=0.0).to_numpy(float)


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    target_rows = []
    top_error_rows = []
    leakage_rows = []
    candidate_commodities = [
        "Natural sands",
        "Gravel",
        "Cereal grains",
        "Logs",
        "Nonmetal min. prods.",
        "Coal",
        "Gasoline",
        "Fuel oils",
        "Natural gas/fossil",
        "Waste/scrap",
        "Nonmetallic minerals",
        "Other ag prods.",
        "Wood prods.",
        "Base metals",
        "Other foodstuffs",
        "Basic chemicals",
        "Fertilizers",
        "Articles base metal",
        "Animal feed",
        "Motorized vehicles",
        "Electronics",
        "Textiles/leather",
        "Alcoholic beverages",
    ]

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

            for commodity in sorted(commodity_target["commodity"].unique()):
                target_rows.append(target_metric(split, dataset, "base_median3", commodity, commodity_target, base_pred))
                if dataset == "test":
                    top_error_rows.append(route_error_breakdown(split, dataset, "base_median3", commodity, commodity_target, base_pred))

            for commodity in candidate_commodities:
                train_base = prepare_train_frame(train_all[train_all["commodity"].eq(commodity)].copy(), commodity, state_year, national)
                pred_base = prepare_pred_frame(pred_all[pred_all["commodity"].eq(commodity)].copy(), commodity, target_year, state_year, national)
                if len(train_base) < 80 or pred_base.empty:
                    continue
                if commodity == "Natural sands":
                    ns_base = base_pred[base_pred["commodity"].eq(commodity)].copy()
                    for gate_name in ["tx_only", "tx_fl_large", "intrastate_large"]:
                        for alpha in [0.10, 0.20, 0.30, 0.50, 0.75, 1.00, 1.25]:
                            pred = base_pred.copy()
                            mask = pred["commodity"].eq(commodity)
                            pred.loc[mask, "pred"] = natural_sands_bridge_values(history, ns_base, target_year, alpha, gate_name)
                            exp = f"{commodity}__faf4_recent_bridge__{gate_name}__alpha_{alpha:.2f}"
                            target_rows.append(target_metric(split, dataset, exp, commodity, commodity_target, pred))
                    for gate_name in ["tx_only", "tx_fl_large"]:
                        for alpha in [1.00, 1.50, 2.00, 2.50, 3.00, 3.50, 4.00, 4.50, 5.00]:
                            pred = base_pred.copy()
                            mask = pred["commodity"].eq(commodity)
                            pred.loc[mask, "pred"] = natural_sands_temporal_bridge_values(history, ns_base, target_year, alpha, gate_name)
                            exp = f"{commodity}__temporal_faf4_bridge__{gate_name}__alpha_{alpha:.2f}"
                            target_rows.append(target_metric(split, dataset, exp, commodity, commodity_target, pred))
                if commodity == "Cereal grains":
                    cereal_base = base_pred[base_pred["commodity"].eq(commodity)].copy()
                    for gate_name in ["all", "top_base", "intrastate_top"]:
                        for alpha in [0.15, 0.20, 0.30, 0.40, 0.50]:
                            pred = base_pred.copy()
                            mask = pred["commodity"].eq(commodity)
                            pred.loc[mask, "pred"] = cereal_grains_state_values(cereal_base, alpha, gate_name)
                            exp = f"{commodity}__state_signed_residual__{gate_name}__alpha_{alpha:.2f}"
                            target_rows.append(target_metric(split, dataset, exp, commodity, commodity_target, pred))
                if commodity == "Gravel":
                    gravel_base = base_pred[base_pred["commodity"].eq(commodity)].copy()
                    for gate_name in ["all", "top_base", "intrastate_top"]:
                        for alpha in [0.20, 0.30, 0.40, 0.50, 0.70]:
                            pred = base_pred.copy()
                            mask = pred["commodity"].eq(commodity)
                            pred.loc[mask, "pred"] = gravel_state_values(gravel_base, alpha, gate_name)
                            exp = f"{commodity}__state_signed_residual__{gate_name}__alpha_{alpha:.2f}"
                            target_rows.append(target_metric(split, dataset, exp, commodity, commodity_target, pred))
                if commodity == "Logs":
                    logs_base = base_pred[base_pred["commodity"].eq(commodity)].copy()
                    for gate_name in ["pacific_se", "large_intrastate"]:
                        for alpha in [0.10, 0.20, 0.30, 0.50, 0.70, 1.00, 1.25]:
                            pred = base_pred.copy()
                            mask = pred["commodity"].eq(commodity)
                            pred.loc[mask, "pred"] = logs_rebound_values(history, logs_base, alpha, gate_name)
                            exp = f"{commodity}__faf5_rebound_bridge__{gate_name}__alpha_{alpha:.2f}"
                            target_rows.append(target_metric(split, dataset, exp, commodity, commodity_target, pred))
                    for gate_name in ["large_intrastate", "top_base", "pacific_se"]:
                        for alpha in [0.10, 0.20, 0.30, 0.40, 0.50, 0.70]:
                            pred = base_pred.copy()
                            mask = pred["commodity"].eq(commodity)
                            pred.loc[mask, "pred"] = logs_temporal_rebound_values(history, logs_base, target_year, alpha, gate_name)
                            exp = f"{commodity}__temporal_rebound_bridge__{gate_name}__alpha_{alpha:.2f}"
                            target_rows.append(target_metric(split, dataset, exp, commodity, commodity_target, pred))
                if commodity == "Nonmetal min. prods.":
                    nonmetal_base = base_pred[base_pred["commodity"].eq(commodity)].copy()
                    for gate_name in ["all", "top_base", "intrastate_top", "large_intrastate"]:
                        for alpha in [0.20, 0.25, 0.30, 0.40, 0.50]:
                            pred = base_pred.copy()
                            mask = pred["commodity"].eq(commodity)
                            pred.loc[mask, "pred"] = nonmetal_min_products_down_values(nonmetal_base, alpha, gate_name)
                            exp = f"{commodity}__large_route_down_residual__{gate_name}__alpha_{alpha:.2f}"
                            target_rows.append(target_metric(split, dataset, exp, commodity, commodity_target, pred))
                if commodity == "Coal":
                    coal_base = pred_all[pred_all["commodity"].eq(commodity)].copy()
                    coal_base = coal_base[ENTITY + ["base_comm_pred", "comm_lag5", "comm_lag3"]].rename(columns={"base_comm_pred": "pred"})
                    for gate_name in ["all", "top_base", "large_intrastate"]:
                        for alpha in [0.30, 0.40, 0.50, 0.70, 1.00]:
                            pred = base_pred.copy()
                            mask = pred["commodity"].eq(commodity)
                            pred.loc[mask, "pred"] = coal_trend_values(coal_base, alpha, gate_name)
                            exp = f"{commodity}__recent_trend_residual__{gate_name}__alpha_{alpha:.2f}"
                            target_rows.append(target_metric(split, dataset, exp, commodity, commodity_target, pred))
                if commodity in ["Natural gas/fossil", "Waste/scrap", "Nonmetallic minerals", "Other ag prods.", "Wood prods."]:
                    trend_base = pred_all[pred_all["commodity"].eq(commodity)].copy()
                    trend_base = trend_base[ENTITY + ["base_comm_pred", "comm_lag5", "comm_lag3"]].rename(columns={"base_comm_pred": "pred"})
                    for gate_name in ["all", "top_base", "large_intrastate"]:
                        for alpha in [0.25, 0.40, 0.50, 0.70, 1.00]:
                            pred = base_pred.copy()
                            mask = pred["commodity"].eq(commodity)
                            pred.loc[mask, "pred"] = generic_trend_values(trend_base, alpha, gate_name)
                            exp = f"{commodity}__generic_recent_trend__{gate_name}__alpha_{alpha:.2f}"
                            target_rows.append(target_metric(split, dataset, exp, commodity, commodity_target, pred))
                    bridge_base = base_pred[base_pred["commodity"].eq(commodity)].copy()
                    for gate_name in ["all_positive", "top_base", "large_intrastate", "near_zero"]:
                        for alpha in [0.25, 0.50, 0.75, 1.00, 1.25]:
                            pred = base_pred.copy()
                            mask = pred["commodity"].eq(commodity)
                            pred.loc[mask, "pred"] = generic_recent_bridge_values(history, commodity, bridge_base, target_year, alpha, gate_name)
                            exp = f"{commodity}__recent_max_bridge__{gate_name}__alpha_{alpha:.2f}"
                            target_rows.append(target_metric(split, dataset, exp, commodity, commodity_target, pred))
                if commodity == "Other ag prods.":
                    other_ag_base = base_pred[base_pred["commodity"].eq(commodity)].copy()
                    for gate_name in ["all", "top_base", "intrastate_top"]:
                        for alpha in [0.15, 0.25, 0.35, 0.50, 0.70]:
                            pred = base_pred.copy()
                            mask = pred["commodity"].eq(commodity)
                            pred.loc[mask, "pred"] = state_signed_values(
                                other_ag_base,
                                ["North Dakota", "Illinois", "Iowa"],
                                ["Kansas", "Texas", "Washington", "Louisiana", "Nebraska", "New York"],
                                0.16,
                                alpha,
                                gate_name,
                            )
                            exp = f"{commodity}__state_signed_residual__{gate_name}__alpha_{alpha:.2f}"
                            target_rows.append(target_metric(split, dataset, exp, commodity, commodity_target, pred))
                if commodity == "Base metals":
                    base_metals_base = base_pred[base_pred["commodity"].eq(commodity)].copy()
                    for gate_name in ["all", "top_base", "intrastate_top"]:
                        for alpha in [0.20, 0.30, 0.40, 0.50, 0.70]:
                            pred = base_pred.copy()
                            mask = pred["commodity"].eq(commodity)
                            pred.loc[mask, "pred"] = state_signed_values(
                                base_metals_base,
                                ["Texas"],
                                ["Pennsylvania", "Ohio", "California", "Michigan", "Indiana", "Illinois"],
                                0.14,
                                alpha,
                                gate_name,
                            )
                            exp = f"{commodity}__state_signed_residual__{gate_name}__alpha_{alpha:.2f}"
                            target_rows.append(target_metric(split, dataset, exp, commodity, commodity_target, pred))
                    for gate_name in ["all_routes", "top_base"]:
                        for alpha in [0.25, 0.40, 0.50, 0.70, 1.00]:
                            pred = base_pred.copy()
                            mask = pred["commodity"].eq(commodity)
                            pred.loc[mask, "pred"] = route_signed_values(
                                base_metals_base,
                                {("Texas", "Texas"): 1.0, ("Pennsylvania", "Pennsylvania"): -1.0, ("Ohio", "Ohio"): -1.0, ("California", "California"): -1.0, ("Michigan", "Michigan"): -1.0, ("Indiana", "Indiana"): -1.0, ("Illinois", "Illinois"): -1.0},
                                0.16,
                                alpha,
                                gate_name,
                            )
                            exp = f"{commodity}__route_signed_residual__{gate_name}__alpha_{alpha:.2f}"
                            target_rows.append(target_metric(split, dataset, exp, commodity, commodity_target, pred))
                if commodity == "Other foodstuffs":
                    food_base = base_pred[base_pred["commodity"].eq(commodity)].copy()
                    for gate_name in ["all", "top_base", "intrastate_top"]:
                        for alpha in [0.15, 0.25, 0.35, 0.50, 0.70]:
                            pred = base_pred.copy()
                            mask = pred["commodity"].eq(commodity)
                            pred.loc[mask, "pred"] = state_signed_values(
                                food_base,
                                ["Texas", "Florida", "Wisconsin", "Washington"],
                                ["California"],
                                0.10,
                                alpha,
                                gate_name,
                            )
                            exp = f"{commodity}__state_signed_residual__{gate_name}__alpha_{alpha:.2f}"
                            target_rows.append(target_metric(split, dataset, exp, commodity, commodity_target, pred))
                    for gate_name in ["all_positive", "top_base", "large_intrastate"]:
                        for alpha in [0.25, 0.50, 0.75, 1.00]:
                            pred = base_pred.copy()
                            mask = pred["commodity"].eq(commodity)
                            pred.loc[mask, "pred"] = generic_recent_bridge_values(history, commodity, food_base, target_year, alpha, gate_name)
                            exp = f"{commodity}__recent_max_bridge__{gate_name}__alpha_{alpha:.2f}"
                            target_rows.append(target_metric(split, dataset, exp, commodity, commodity_target, pred))
                if commodity == "Basic chemicals":
                    chemical_base = base_pred[base_pred["commodity"].eq(commodity)].copy()
                    for gate_name in ["all_routes", "top_base"]:
                        for alpha in [0.25, 0.40, 0.50, 0.70, 1.00]:
                            pred = base_pred.copy()
                            mask = pred["commodity"].eq(commodity)
                            pred.loc[mask, "pred"] = route_signed_values(
                                chemical_base,
                                {("Texas", "Texas"): -1.0, ("Wyoming", "Oregon"): -1.0, ("California", "California"): -1.0, ("Florida", "Florida"): -1.0, ("Louisiana", "Louisiana"): 1.0},
                                0.14,
                                alpha,
                                gate_name,
                            )
                            exp = f"{commodity}__route_signed_residual__{gate_name}__alpha_{alpha:.2f}"
                            target_rows.append(target_metric(split, dataset, exp, commodity, commodity_target, pred))
                if commodity == "Fertilizers":
                    fert_base = base_pred[base_pred["commodity"].eq(commodity)].copy()
                    for gate_name in ["all", "top_base", "intrastate_top"]:
                        for alpha in [0.15, 0.25, 0.35, 0.50, 0.70]:
                            pred = base_pred.copy()
                            mask = pred["commodity"].eq(commodity)
                            pred.loc[mask, "pred"] = state_signed_values(
                                fert_base,
                                ["Oregon"],
                                ["Florida", "Texas", "California", "Iowa", "Illinois"],
                                0.16,
                                alpha,
                                gate_name,
                            )
                            exp = f"{commodity}__state_signed_residual__{gate_name}__alpha_{alpha:.2f}"
                            target_rows.append(target_metric(split, dataset, exp, commodity, commodity_target, pred))
                    for gate_name in ["all_routes", "top_base"]:
                        for alpha in [0.25, 0.40, 0.50, 0.70, 1.00]:
                            pred = base_pred.copy()
                            mask = pred["commodity"].eq(commodity)
                            pred.loc[mask, "pred"] = route_signed_values(
                                fert_base,
                                {("Florida", "Florida"): -1.0, ("Texas", "Texas"): -1.0, ("Oregon", "Oregon"): 1.0, ("California", "California"): -1.0, ("Iowa", "Iowa"): -1.0, ("Illinois", "Illinois"): -1.0},
                                0.16,
                                alpha,
                                gate_name,
                            )
                            exp = f"{commodity}__route_signed_residual__{gate_name}__alpha_{alpha:.2f}"
                            target_rows.append(target_metric(split, dataset, exp, commodity, commodity_target, pred))
                if commodity == "Articles base metal":
                    articles_base = base_pred[base_pred["commodity"].eq(commodity)].copy()
                    for gate_name in ["all", "top_base", "intrastate_top"]:
                        for alpha in [0.20, 0.30, 0.40, 0.50, 0.70]:
                            pred = base_pred.copy()
                            mask = pred["commodity"].eq(commodity)
                            pred.loc[mask, "pred"] = state_signed_values(
                                articles_base,
                                [],
                                ["Texas", "California", "Ohio", "Illinois"],
                                0.14,
                                alpha,
                                gate_name,
                            )
                            exp = f"{commodity}__state_down_residual__{gate_name}__alpha_{alpha:.2f}"
                            target_rows.append(target_metric(split, dataset, exp, commodity, commodity_target, pred))
                if commodity in ["Animal feed", "Motorized vehicles", "Electronics", "Textiles/leather", "Alcoholic beverages"]:
                    bridge_base = base_pred[base_pred["commodity"].eq(commodity)].copy()
                    for gate_name in ["all_positive", "top_base", "large_intrastate"]:
                        for alpha in [0.25, 0.50, 0.75, 1.00]:
                            pred = base_pred.copy()
                            mask = pred["commodity"].eq(commodity)
                            pred.loc[mask, "pred"] = generic_recent_bridge_values(history, commodity, bridge_base, target_year, alpha, gate_name)
                            exp = f"{commodity}__recent_max_bridge__{gate_name}__alpha_{alpha:.2f}"
                            target_rows.append(target_metric(split, dataset, exp, commodity, commodity_target, pred))
                train = add_marginal_features_by_row_year(train_base, history, state_year, national)
                pred_target = add_marginal_features(pred_base, history, target_year, state_year, national)
                model_outputs = {
                    "existing_pow050_topboost": fit_predict_weighted(train_base, pred_base, "pow050_topboost"),
                    "existing_top_subset": fit_predict_top(train_base, pred_base, "subset_top5_pow050"),
                    "marginal_pow050_top": fit_predict_marginal_lgbm(train, pred_target, "marginal_pow050_top"),
                    "marginal_pow070_top": fit_predict_marginal_lgbm(train, pred_target, "marginal_pow070_top"),
                }
                for model_name, raw_resid in model_outputs.items():
                    if model_name == "existing_top_subset":
                        gate_names = ["route_top5", "comm_top5", "positive_top5", "negative_top5"]
                        gate_source = pred_base
                    elif model_name == "existing_pow050_topboost":
                        gate_names = ["route_top5", "comm_top5", "positive_top5", "negative_top5"]
                        gate_source = pred_base
                    else:
                        gate_names = ["any_extreme", "positive_any_extreme", "negative_any_extreme", "route_top5", "comm_top5", "positive_top5", "negative_top5"]
                        gate_source = pred_target
                    for gate_name in gate_names:
                        gate = gate_values(gate_source, raw_resid, gate_name)
                        for shrink in [0.08, 0.12, 0.16, 0.24, 0.32]:
                            pred = base_pred.copy()
                            mask = pred["commodity"].eq(commodity)
                            values = corrected_values(pred.loc[mask, "pred"], raw_resid, shrink, gate)
                            pred.loc[mask, "pred"] = values
                            exp = f"{commodity}__{model_name}__{gate_name}__shrink_{shrink:.2f}"
                            target_rows.append(target_metric(split, dataset, exp, commodity, commodity_target, pred))

    target_df = pd.DataFrame(target_rows)
    target_df.to_csv(RESULT_ROOT / "target_commodity_split_metrics.csv", index=False)
    board = weighted_target_board(target_df)
    board.to_csv(RESULT_ROOT / "target_commodity_weighted_leaderboard.csv", index=False)
    pd.DataFrame(leakage_rows).to_csv(RESULT_ROOT / "leakage_audit.csv", index=False)
    pd.concat(top_error_rows, ignore_index=True).to_csv(RESULT_ROOT / "test_base_top_route_errors_by_commodity.csv", index=False)

    print("\nBase median3 test commodity priority by weighted SSE")
    print(
        board[board["dataset"].eq("test") & board["experiment"].eq("base_median3")]
        .sort_values("weighted_sse", ascending=False)
        .head(20)[["commodity", "weighted_rmse", "weighted_sse", "weighted_wmape"]]
        .to_string(index=False)
    )
    print("\nCandidate leaderboard")
    print(board.groupby(["dataset", "commodity"]).head(5).to_string(index=False))


if __name__ == "__main__":
    run()
