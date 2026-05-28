from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor

from faf4_faf5_3yr_tuning_round41_to_55_external_rule_priors import ROUTE, SPLITS, WEIGHTS, add_group, metrics, route_sum
from faf4_faf5_3yr_tuning_round471_to_500_commodity_error_guided import ENTITY, commodity_median_base, load_split
from faf4_faf5_3yr_tuning_round571_to_620_route_total_sources_scalar import scalar_normalize
from faf4_faf5_3yr_tuning_round661_to_720_structure_search import load_external_state_year
from faf4_faf5_3yr_tuning_round721_to_780_instability_residual import add_residual_target
from faf4_faf5_3yr_tuning_round781_to_840_focus_instability_residual import (
    FOCUS_COMMODITIES,
    fit_models as fit_route_models,
    focus_frame,
    route_pred_to_target,
    route_prediction,
    train_focus_frame,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round901_to_960_commodity_specialized"
RANDOM_STATE = 20260515

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)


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


def years_for(target_year: int) -> list[int]:
    return [target_year - 5, target_year - 4, target_year - 3]


def commodity_lag_features(history: pd.DataFrame, target_entities: pd.DataFrame, target_year: int) -> pd.DataFrame:
    years = years_for(target_year)
    hist = (
        history[history["year"].isin(years)]
        .groupby(ENTITY + ["year"], as_index=False)
        .agg(tons=("tons", "sum"), value=("value", "sum"), tmiles=("tmiles", "sum"))
    )
    tons = hist.pivot_table(index=ENTITY, columns="year", values="tons", aggfunc="sum").reindex(columns=years)
    values = hist.pivot_table(index=ENTITY, columns="year", values="value", aggfunc="sum").reindex(columns=years)
    tmiles = hist.pivot_table(index=ENTITY, columns="year", values="tmiles", aggfunc="sum").reindex(columns=years)
    base = target_entities[ENTITY].drop_duplicates().merge(tons.reset_index(), on=ENTITY, how="left")
    for year in years:
        base[year] = base[year].fillna(0.0)
    base = base.rename(columns={years[0]: "comm_lag5", years[1]: "comm_lag4", years[2]: "comm_lag3"})
    lag_cols = ["comm_lag5", "comm_lag4", "comm_lag3"]
    base["comm_avg3"] = base[lag_cols].mean(axis=1)
    base["comm_wmean3"] = 0.2 * base["comm_lag5"] + 0.3 * base["comm_lag4"] + 0.5 * base["comm_lag3"]
    base["comm_median3"] = base[lag_cols].median(axis=1)
    base["comm_std3"] = base[lag_cols].std(axis=1).fillna(0.0)
    base["comm_recent_ratio"] = (base["comm_lag3"] + 1.0) / (base["comm_lag5"] + 1.0)
    base["comm_volatility"] = base["comm_std3"] / (base["comm_avg3"] + 1.0)

    uv_recent = values[years[-1]] / tons[years[-1]].replace(0.0, np.nan)
    tm_recent = tmiles[years[-1]] / tons[years[-1]].replace(0.0, np.nan)
    extra = pd.DataFrame({"unit_value_recent": uv_recent, "tmiles_per_ton_recent": tm_recent}).reset_index()
    base = base.merge(extra, on=ENTITY, how="left")
    base = add_group(base)
    base["is_focus_commodity"] = base["commodity"].isin(FOCUS_COMMODITIES).astype(int)
    return base.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def route_context_features(history: pd.DataFrame, target_routes: pd.DataFrame, target_year: int, state_year: pd.DataFrame, national: pd.DataFrame) -> pd.DataFrame:
    frame = focus_frame(history, target_routes, target_year, state_year, national)
    keep = [
        "base_pred", "prior_shrink075", "prior_current", "route_volatility", "external_abs_move_max",
        "external_signed_move_sum", "robust_repair_ratio", "shock_commodity_count", "commodity_entropy",
        "top_commodity_share", "focus_share_recent", "focus_shock_share", "focus_repair_ratio",
        "commodity_instability_gate", "focus_gate", "base_rank_pct",
    ]
    return frame[ROUTE + [c for c in keep if c in frame.columns]]


def commodity_frame(history: pd.DataFrame, target_entities: pd.DataFrame, target_year: int, state_year: pd.DataFrame, national: pd.DataFrame) -> pd.DataFrame:
    base = commodity_median_base(history, target_entities, target_year).rename(columns={"median3": "base_comm_pred"})
    lag = commodity_lag_features(history, target_entities, target_year)
    route_ctx = route_context_features(history, target_entities[ROUTE].drop_duplicates(), target_year, state_year, national)
    out = base.merge(lag, on=ENTITY + ["commodity_group"], how="left").merge(route_ctx, on=ROUTE, how="left")
    out["comm_share_of_route_base"] = out["base_comm_pred"] / out.groupby(ROUTE)["base_comm_pred"].transform("sum").replace(0.0, np.nan)
    out["target_year"] = target_year
    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def commodity_actual(history: pd.DataFrame, target_year: int) -> pd.DataFrame:
    return history[history["year"].eq(target_year)].groupby(ENTITY, as_index=False)["tons"].sum().rename(columns={"tons": "target"})


def training_commodity_frame(history: pd.DataFrame, state_year: pd.DataFrame, national: pd.DataFrame) -> pd.DataFrame:
    rows = []
    min_year = int(history["year"].min())
    max_year = int(history["year"].max())
    for target_year in range(min_year + 5, max_year + 1):
        actual = commodity_actual(history, target_year)
        if actual.empty:
            continue
        frame = commodity_frame(history, actual[ENTITY], target_year, state_year, national)
        rows.append(frame.merge(actual, on=ENTITY, how="left"))
    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if not out.empty:
        out["target"] = out["target"].fillna(0.0)
        out["log_residual"] = np.log1p(out["target"].clip(lower=0.0)) - np.log1p(out["base_comm_pred"].clip(lower=0.0))
    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def feature_columns(frame: pd.DataFrame) -> list[str]:
    blocked = {"target", "log_residual"}
    return [
        c for c in frame.columns
        if c not in blocked and c not in ENTITY and c != "commodity_group" and pd.api.types.is_numeric_dtype(frame[c])
    ]


def add_commodity_code(train: pd.DataFrame, pred: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    all_commodities = pd.Index(pd.concat([train["commodity"], pred["commodity"]], ignore_index=True).astype(str).unique()).sort_values()
    codes = {name: i for i, name in enumerate(all_commodities)}
    train = train.copy()
    pred = pred.copy()
    train["commodity_code"] = train["commodity"].astype(str).map(codes).fillna(-1).astype(float)
    pred["commodity_code"] = pred["commodity"].astype(str).map(codes).fillna(-1).astype(float)
    return train, pred


def fit_global_model(train: pd.DataFrame, pred: pd.DataFrame, model_name: str) -> np.ndarray:
    train, pred = add_commodity_code(train, pred)
    cols = feature_columns(train)
    X_train = train[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    X_pred = pred[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y = train["log_residual"].clip(-0.80, 0.80).to_numpy(float)
    weights = np.power(np.maximum(train["target"].to_numpy(float), 1.0), 0.35) * (1.0 + train["is_focus_commodity"].to_numpy(float))
    if model_name == "global_hgb":
        model = HistGradientBoostingRegressor(
            loss="squared_error", learning_rate=0.045, max_iter=90, max_leaf_nodes=15,
            l2_regularization=0.40, min_samples_leaf=40, random_state=RANDOM_STATE,
        )
    elif model_name == "global_extra":
        model = ExtraTreesRegressor(
            n_estimators=70, max_depth=8, min_samples_leaf=12, max_features=0.75,
            random_state=RANDOM_STATE, n_jobs=-1,
        )
    else:
        raise KeyError(model_name)
    model.fit(X_train, y, sample_weight=weights)
    return np.clip(model.predict(X_pred), -0.60, 0.60)


def fit_group_models(train: pd.DataFrame, pred: pd.DataFrame, model_name: str) -> np.ndarray:
    train, pred = add_commodity_code(train, pred)
    raw = np.zeros(len(pred), dtype=float)
    cols = feature_columns(train)
    global_fallback = fit_global_model(train, pred, "global_hgb")
    for group_name, group_train in train.groupby("commodity_group"):
        pred_mask = pred["commodity_group"].eq(group_name).to_numpy()
        if not pred_mask.any() or len(group_train) < 200:
            raw[pred_mask] = global_fallback[pred_mask]
            continue
        X_train = group_train[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        X_pred = pred.loc[pred_mask, cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        y = group_train["log_residual"].clip(-0.80, 0.80).to_numpy(float)
        weights = np.power(np.maximum(group_train["target"].to_numpy(float), 1.0), 0.35)
        if model_name == "group_hgb":
            model = HistGradientBoostingRegressor(
                loss="squared_error", learning_rate=0.045, max_iter=80, max_leaf_nodes=12,
                l2_regularization=0.60, min_samples_leaf=35, random_state=RANDOM_STATE,
            )
        elif model_name == "group_rf":
            model = RandomForestRegressor(
                n_estimators=60, max_depth=7, min_samples_leaf=10, max_features=0.75,
                random_state=RANDOM_STATE, n_jobs=-1,
            )
        else:
            raise KeyError(model_name)
        model.fit(X_train, y, sample_weight=weights)
        raw[pred_mask] = np.clip(model.predict(X_pred), -0.60, 0.60)
    return raw


def apply_commodity_residual(pred_frame: pd.DataFrame, raw_resid: np.ndarray, shrink: float, mode: str) -> pd.DataFrame:
    out = pred_frame[ENTITY + ["commodity_group", "base_comm_pred", "is_focus_commodity", "commodity_instability_gate"]].copy()
    if mode == "all":
        gate = np.ones(len(out), dtype=float)
    elif mode == "focus_only":
        gate = out["is_focus_commodity"].to_numpy(float)
    elif mode == "commodity_instability":
        gate = out["commodity_instability_gate"].to_numpy(float).clip(0.0, 1.0)
    elif mode == "focus_or_instability":
        gate = np.maximum(out["is_focus_commodity"].to_numpy(float), out["commodity_instability_gate"].to_numpy(float).clip(0.0, 1.0))
    else:
        raise KeyError(mode)
    pred = np.expm1(np.log1p(out["base_comm_pred"].to_numpy(float).clip(min=0.0)) + shrink * raw_resid * gate)
    out["pred"] = np.maximum(np.nan_to_num(pred, nan=0.0, posinf=1e12, neginf=0.0), 0.0)
    return out[ENTITY + ["commodity_group", "pred"]]


def add_metric_rows(rows, experiment, split, dataset, route_target, commodity_target, commodity_pred) -> None:
    comm = commodity_target.merge(commodity_pred[ENTITY + ["pred"]], on=ENTITY, how="left").fillna({"pred": 0.0})
    rows.append({"experiment": experiment, "split": split, "dataset": dataset, "level": "commodity", **metrics(comm["tons"], comm["pred"])})
    route_pred = route_sum(commodity_pred.rename(columns={"pred": "pred_group"})).rename(columns={"pred": "pred"})
    route = route_target.rename(columns={"tons": "target"}).merge(route_pred, on=ROUTE, how="left").fillna({"pred": 0.0})
    rows.append({"experiment": experiment, "split": split, "dataset": dataset, "level": "route", **metrics(route["target"], route["pred"])})


def commodity_breakdown(split: str, dataset: str, experiment: str, commodity_target: pd.DataFrame, commodity_pred: pd.DataFrame) -> pd.DataFrame:
    comm = commodity_target.merge(commodity_pred[ENTITY + ["pred"]], on=ENTITY, how="left").fillna({"pred": 0.0})
    comm["error"] = comm["tons"] - comm["pred"]
    out = comm.groupby("commodity", as_index=False).agg(
        n=("tons", "size"),
        actual=("tons", "sum"),
        pred=("pred", "sum"),
        rmse=("error", lambda s: float(np.sqrt(np.mean(np.square(s))))),
        mae=("error", lambda s: float(np.mean(np.abs(s)))),
        sse=("error", lambda s: float(np.sum(np.square(s)))),
    )
    out["split"] = split
    out["dataset"] = dataset
    out["experiment"] = experiment
    return out[["experiment", "split", "dataset", "commodity", "n", "actual", "pred", "rmse", "mae", "sse"]]


def route_breakdown(split: str, dataset: str, experiment: str, route_target: pd.DataFrame, commodity_pred: pd.DataFrame) -> pd.DataFrame:
    route_pred = route_sum(commodity_pred.rename(columns={"pred": "pred_group"})).rename(columns={"pred": "pred"})
    route = route_target.rename(columns={"tons": "target"}).merge(route_pred, on=ROUTE, how="left").fillna({"pred": 0.0})
    route["route_rmse"] = (route["target"] - route["pred"]).abs()
    route["abs_error"] = route["route_rmse"]
    route["split"] = split
    route["dataset"] = dataset
    route["experiment"] = experiment
    return route[["experiment", "split", "dataset"] + ROUTE + ["target", "pred", "route_rmse", "abs_error"]]


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    metric_rows = []
    commodity_breakdowns = []
    route_breakdowns = []
    leakage_rows = []
    model_names = ["global_hgb", "group_hgb"]
    modes = ["all", "focus_only", "focus_or_instability"]
    shrinks = [0.15, 0.25]

    for split in SPLITS:
        raw = load_split(split)
        cases = [
            ("val", raw["train"], raw["val"], raw["val_commodity"]),
            ("test", pd.concat([raw["train"], raw["context"]], ignore_index=True), raw["test"], raw["test_commodity"]),
        ]
        for dataset, history, route_target, commodity_target in cases:
            target_year = int(route_target["year"].iloc[0])
            train = training_commodity_frame(history, state_year, national)
            pred_frame = commodity_frame(history, commodity_target[ENTITY], target_year, state_year, national)
            leakage_rows.append({"split": split, "dataset": dataset, "target_year": target_year, "max_feature_year": target_year - 3})

            base_pred = pred_frame[ENTITY + ["commodity_group", "base_comm_pred"]].rename(columns={"base_comm_pred": "pred"})
            add_metric_rows(metric_rows, "commodity_median_base", split, dataset, route_target, commodity_target, base_pred)

            raw_by_model = {}
            for model_name in model_names:
                raw_by_model[model_name] = fit_group_models(train, pred_frame, model_name) if model_name.startswith("group") else fit_global_model(train, pred_frame, model_name)

            for model_name, raw_resid in raw_by_model.items():
                for mode in modes:
                    for shrink in shrinks:
                        pred = apply_commodity_residual(pred_frame, raw_resid, shrink, mode)
                        exp = f"{model_name}__{mode}__shrink_{shrink:.2f}"
                        add_metric_rows(metric_rows, exp, split, dataset, route_target, commodity_target, pred)
                        if dataset == "val" and shrink in {0.25}:
                            commodity_breakdowns.append(commodity_breakdown(split, dataset, exp, commodity_target, pred))
                            route_breakdowns.append(route_breakdown(split, dataset, exp, route_target, pred))

    metric_df = pd.DataFrame(metric_rows)
    metric_df.to_csv(RESULT_ROOT / "split_metrics.csv", index=False)
    pd.DataFrame(leakage_rows).to_csv(RESULT_ROOT / "leakage_audit.csv", index=False)
    pd.concat(commodity_breakdowns, ignore_index=True).to_csv(RESULT_ROOT / "val_commodity_rmse_breakdown.csv", index=False)
    pd.concat(route_breakdowns, ignore_index=True).to_csv(RESULT_ROOT / "val_route_rmse_breakdown.csv", index=False)
    for dataset in ["val", "test"]:
        for level in ["route", "commodity"]:
            board = weighted_board(metric_df, dataset, level)
            board.to_csv(RESULT_ROOT / f"{dataset}_{level}_weighted_leaderboard.csv", index=False)
            print(f"\n{dataset} {level} leaderboard")
            print(board.head(40).to_string(index=False))


if __name__ == "__main__":
    run()
