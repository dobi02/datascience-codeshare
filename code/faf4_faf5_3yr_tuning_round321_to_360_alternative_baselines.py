from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from faf4_faf5_3yr_tuning_round14_external_residual import load_external_state_year, load_split
from faf4_faf5_3yr_tuning_round41_to_55_external_rule_priors import (
    GROUPS,
    ROUTE,
    SPLITS,
    WEIGHTS,
    add_group,
    apply_rule_combo,
    factor_frame,
    group_base,
    metrics,
    route_sum,
)
from faf4_faf5_3yr_tuning_round66_to_75_external_expanded_factors import add_expanded_factors
from faf4_faf5_3yr_tuning_round76_to_95_external_prior_refinement import top5_motor_rules, weighted_board
from faf4_faf5_3yr_tuning_round286_to_320_feature_engineered_residual import add_engineered_features, numeric_columns


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round321_to_360_alternative_baselines"
RANDOM_STATE = 20260514


def _window_years(target_year: int) -> list[int]:
    return [target_year - 5, target_year - 4, target_year - 3]


def _route_grid(target_routes: pd.DataFrame) -> pd.DataFrame:
    return target_routes[ROUTE].drop_duplicates().merge(pd.DataFrame({"commodity_group": GROUPS}), how="cross")


def _commodity_table(history: pd.DataFrame, target_year: int) -> pd.DataFrame:
    years = _window_years(target_year)
    hist = add_group(history[history["year"].isin(years)])
    return (
        hist.groupby(ROUTE + ["commodity_group", "commodity", "year"], as_index=False)["tons"]
        .sum()
        .pivot_table(index=ROUTE + ["commodity_group", "commodity"], columns="year", values="tons", aggfunc="sum")
        .reindex(columns=years)
    )


def _complete_group(target_routes: pd.DataFrame, pred: pd.DataFrame, col: str = "base_group_pred") -> pd.DataFrame:
    out = _route_grid(target_routes).merge(pred, on=ROUTE + ["commodity_group"], how="left")
    out[col] = out[col].fillna(0.0).clip(lower=0.0)
    return out


def commodity_quantile_base(history: pd.DataFrame, target_routes: pd.DataFrame, target_year: int, q: float) -> pd.DataFrame:
    table = _commodity_table(history, target_year)
    if table.empty:
        pred = pd.DataFrame(columns=ROUTE + ["commodity_group", "base_group_pred"])
    else:
        pred = (
            table.quantile(q, axis=1, interpolation="linear")
            .fillna(0.0)
            .groupby(level=ROUTE + ["commodity_group"])
            .sum()
            .reset_index(name="base_group_pred")
        )
    return _complete_group(target_routes, pred)


def commodity_weighted_mean_base(history: pd.DataFrame, target_routes: pd.DataFrame, target_year: int) -> pd.DataFrame:
    years = _window_years(target_year)
    weights = pd.Series([0.20, 0.30, 0.50], index=years)
    table = _commodity_table(history, target_year)
    if table.empty:
        pred = pd.DataFrame(columns=ROUTE + ["commodity_group", "base_group_pred"])
    else:
        valid_weight = table.notna().mul(weights, axis=1).sum(axis=1).replace(0.0, np.nan)
        values = table.fillna(0.0).mul(weights, axis=1).sum(axis=1) / valid_weight
        pred = values.fillna(0.0).groupby(level=ROUTE + ["commodity_group"]).sum().reset_index(name="base_group_pred")
    return _complete_group(target_routes, pred)


def group_median_base(history: pd.DataFrame, target_routes: pd.DataFrame, target_year: int) -> pd.DataFrame:
    years = _window_years(target_year)
    hist = add_group(history[history["year"].isin(years)])
    table = (
        hist.groupby(ROUTE + ["commodity_group", "year"], as_index=False)["tons"]
        .sum()
        .pivot_table(index=ROUTE + ["commodity_group"], columns="year", values="tons", aggfunc="sum")
        .reindex(columns=years)
    )
    if table.empty:
        pred = pd.DataFrame(columns=ROUTE + ["commodity_group", "base_group_pred"])
    else:
        pred = table.median(axis=1, skipna=True).fillna(0.0).reset_index(name="base_group_pred")
    return _complete_group(target_routes, pred)


def route_total_series(history: pd.DataFrame, target_year: int, method: str) -> pd.DataFrame:
    years = _window_years(target_year)
    table = (
        history[history["year"].isin(years)]
        .groupby(ROUTE + ["year"], as_index=False)["tons"]
        .sum()
        .pivot_table(index=ROUTE, columns="year", values="tons", aggfunc="sum")
        .reindex(columns=years)
    )
    if table.empty:
        return pd.DataFrame(columns=ROUTE + ["route_total_pred"])
    if method == "avg3":
        values = table.mean(axis=1, skipna=True)
    elif method == "wmean":
        weights = pd.Series([0.20, 0.30, 0.50], index=years)
        valid_weight = table.notna().mul(weights, axis=1).sum(axis=1).replace(0.0, np.nan)
        values = table.fillna(0.0).mul(weights, axis=1).sum(axis=1) / valid_weight
    else:
        values = table.median(axis=1, skipna=True)
    return values.fillna(0.0).reset_index(name="route_total_pred")


def scale_group_to_route(base_group: pd.DataFrame, route_total: pd.DataFrame) -> pd.DataFrame:
    out = base_group.merge(route_total, on=ROUTE, how="left")
    out["current_total"] = out.groupby(ROUTE)["base_group_pred"].transform("sum")
    ratio = (out["route_total_pred"].fillna(out["current_total"]) + 1.0) / (out["current_total"] + 1.0)
    out["base_group_pred"] = (out["base_group_pred"] * ratio).clip(lower=0.0)
    return out[ROUTE + ["commodity_group", "base_group_pred"]]


def route_blend_base(history: pd.DataFrame, target_routes: pd.DataFrame, target_year: int, alpha: float, route_method: str) -> pd.DataFrame:
    commodity = group_base(history, target_routes, target_year)
    route_target = route_total_series(history, target_year, route_method)
    route_target = target_routes[ROUTE].merge(route_target, on=ROUTE, how="left").fillna({"route_total_pred": 0.0})
    commodity_total = route_sum(commodity.rename(columns={"base_group_pred": "pred_group"})).rename(columns={"pred": "commodity_total"})
    route_target = route_target.merge(commodity_total, on=ROUTE, how="left").fillna({"commodity_total": 0.0})
    route_target["route_total_pred"] = (1.0 - alpha) * route_target["commodity_total"] + alpha * route_target["route_total_pred"]
    return scale_group_to_route(commodity, route_target[ROUTE + ["route_total_pred"]])


def group_blend_base(history: pd.DataFrame, target_routes: pd.DataFrame, target_year: int, alpha: float) -> pd.DataFrame:
    commodity = group_base(history, target_routes, target_year)
    group = group_median_base(history, target_routes, target_year)
    out = commodity.merge(group, on=ROUTE + ["commodity_group"], how="left", suffixes=("_commodity", "_group"))
    out["base_group_pred"] = (1.0 - alpha) * out["base_group_pred_commodity"] + alpha * out["base_group_pred_group"].fillna(0.0)
    return out[ROUTE + ["commodity_group", "base_group_pred"]]


def total_share_base(history: pd.DataFrame, target_routes: pd.DataFrame, target_year: int, route_method: str, share_method: str) -> pd.DataFrame:
    years = _window_years(target_year)
    hist = add_group(history[history["year"].isin(years)])
    group_year = hist.groupby(ROUTE + ["commodity_group", "year"], as_index=False)["tons"].sum()
    route_year = hist.groupby(ROUTE + ["year"], as_index=False)["tons"].sum().rename(columns={"tons": "route_tons"})
    shares = group_year.merge(route_year, on=ROUTE + ["year"], how="left")
    shares["share"] = shares["tons"] / shares["route_tons"].replace(0.0, np.nan)
    table = (
        shares.pivot_table(index=ROUTE + ["commodity_group"], columns="year", values="share", aggfunc="sum")
        .reindex(columns=years)
    )
    if table.empty:
        share_pred = _route_grid(target_routes)
        share_pred["share_pred"] = 1.0 / len(GROUPS)
    else:
        if share_method == "avg":
            share_pred = table.mean(axis=1, skipna=True).fillna(0.0).reset_index(name="share_pred")
        else:
            share_pred = table.median(axis=1, skipna=True).fillna(0.0).reset_index(name="share_pred")
        share_pred = _route_grid(target_routes).merge(share_pred, on=ROUTE + ["commodity_group"], how="left").fillna({"share_pred": 0.0})
    share_sum = share_pred.groupby(ROUTE)["share_pred"].transform("sum")
    share_pred["share_pred"] = np.where(share_sum > 0.0, share_pred["share_pred"] / share_sum, 1.0 / len(GROUPS))
    total = target_routes[ROUTE].merge(route_total_series(history, target_year, route_method), on=ROUTE, how="left").fillna({"route_total_pred": 0.0})
    out = share_pred.merge(total, on=ROUTE, how="left")
    out["base_group_pred"] = out["route_total_pred"] * out["share_pred"]
    return out[ROUTE + ["commodity_group", "base_group_pred"]]


def make_base(history: pd.DataFrame, target_routes: pd.DataFrame, target_year: int, name: str) -> pd.DataFrame:
    if name == "commodity_median3":
        return group_base(history, target_routes, target_year)
    if name == "commodity_q55":
        return commodity_quantile_base(history, target_routes, target_year, 0.55)
    if name == "commodity_q60":
        return commodity_quantile_base(history, target_routes, target_year, 0.60)
    if name == "commodity_wmean_recent":
        return commodity_weighted_mean_base(history, target_routes, target_year)
    if name == "route_blend10_avg3":
        return route_blend_base(history, target_routes, target_year, 0.10, "avg3")
    if name == "route_blend20_avg3":
        return route_blend_base(history, target_routes, target_year, 0.20, "avg3")
    if name == "route_blend10_wmean":
        return route_blend_base(history, target_routes, target_year, 0.10, "wmean")
    if name == "group_blend10":
        return group_blend_base(history, target_routes, target_year, 0.10)
    if name == "group_blend20":
        return group_blend_base(history, target_routes, target_year, 0.20)
    if name == "total_share_median":
        return total_share_base(history, target_routes, target_year, "median", "median")
    if name == "total_share_avg":
        return total_share_base(history, target_routes, target_year, "avg3", "avg")
    if name == "total_share_wmean":
        return total_share_base(history, target_routes, target_year, "wmean", "avg")
    raise KeyError(name)


BASELINES = [
    "commodity_median3",
    "commodity_q55",
    "commodity_q60",
    "commodity_wmean_recent",
    "route_blend10_avg3",
    "route_blend20_avg3",
    "route_blend10_wmean",
    "group_blend10",
    "group_blend20",
    "total_share_median",
    "total_share_avg",
    "total_share_wmean",
]


def route_frame_custom(
    history: pd.DataFrame,
    target_routes: pd.DataFrame,
    target_year: int,
    state_year: pd.DataFrame,
    national: pd.DataFrame,
    baseline_name: str,
) -> pd.DataFrame:
    hist_cut = history[history["year"].le(target_year - 3)]
    base_group = make_base(hist_cut, target_routes, target_year, baseline_name)
    factors = add_expanded_factors(factor_frame(target_routes, target_year, state_year, national), target_year)
    base = route_sum(base_group.rename(columns={"base_group_pred": "pred_group"})).rename(columns={"pred": "base_pred"})
    prior075 = route_sum(apply_rule_combo(base_group, factors, top5_motor_rules(0.75, 0.1875, 0.1875))).rename(columns={"pred": "prior_shrink075"})
    prior100 = route_sum(apply_rule_combo(base_group, factors, top5_motor_rules(1.0, 0.25, 0.25))).rename(columns={"pred": "prior_current"})
    out = target_routes[ROUTE].merge(base, on=ROUTE, how="left").merge(prior075, on=ROUTE, how="left").merge(prior100, on=ROUTE, how="left")
    out = out.merge(factors, on=ROUTE, how="left")
    for col in ["base_pred", "prior_shrink075", "prior_current"]:
        out[col] = out[col].fillna(0.0).clip(lower=0.0)
        out[f"log_{col}"] = np.log1p(out[col])
    out["prior_current_delta_log"] = out["log_prior_current"] - out["log_base_pred"]
    out["prior_shrink_delta_log"] = out["log_prior_shrink075"] - out["log_base_pred"]
    out["is_intrastate"] = (out["origin"] == out["destination"]).astype(int)
    out["target_year"] = target_year
    out["feature_year"] = target_year - 3
    out["baseline_name"] = baseline_name
    return out


def route_actual(history: pd.DataFrame, target_year: int) -> pd.DataFrame:
    return history[history["year"].eq(target_year)].groupby(ROUTE, as_index=False)["tons"].sum().rename(columns={"tons": "target"})


def training_examples_custom(history: pd.DataFrame, state_year: pd.DataFrame, national: pd.DataFrame, baseline_name: str) -> pd.DataFrame:
    rows = []
    min_year = int(history["year"].min())
    max_year = int(history["year"].max())
    for target_year in range(min_year + 5, max_year + 1):
        target = route_actual(history, target_year)
        if target.empty:
            continue
        frame = route_frame_custom(history, target[ROUTE], target_year, state_year, national, baseline_name)
        frame = frame.merge(target, on=ROUTE, how="left")
        rows.append(frame)
    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if not out.empty:
        out["anchor_pred"] = out["prior_shrink075"]
        out["log_residual"] = np.log1p(out["target"].clip(lower=0.0)) - np.log1p(out["anchor_pred"].clip(lower=0.0))
    return out


def fit_fe_lgb(train: pd.DataFrame, pred: pd.DataFrame) -> np.ndarray:
    train_fe = add_engineered_features(train)
    pred_fe = add_engineered_features(pred)
    nums = numeric_columns(train_fe)
    X_train = train_fe[nums].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    X_pred = pred_fe[nums].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    model = LGBMRegressor(
        n_estimators=220,
        learning_rate=0.020,
        num_leaves=15,
        max_depth=4,
        min_child_samples=50,
        subsample=0.80,
        colsample_bytree=0.80,
        reg_alpha=1.5,
        reg_lambda=10.0,
        objective="regression",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=-1,
    )
    y = train_fe["log_residual"].clip(-0.50, 0.50)
    weights = np.power(np.maximum(train_fe["target"].to_numpy(float), 1.0), 0.65)
    model.fit(X_train, y, sample_weight=weights)
    return np.clip(model.predict(X_pred), -0.55, 0.55)


def movement_gate(frame: pd.DataFrame, kind: str) -> np.ndarray:
    ratio_cols = [c for c in frame.columns if c.startswith(("origin_ratio_", "destination_ratio_", "od_avg_ratio_", "national_ratio_", "origin_pcechg_", "destination_pcechg_", "od_avg_pcechg_"))]
    if ratio_cols:
        vals = frame[ratio_cols].fillna(1.0).clip(0.70, 1.40).to_numpy(float)
        move = np.max(np.abs(np.log(vals)), axis=1)
    else:
        move = np.zeros(len(frame))
    base_gate = np.clip(move / 0.20, 0.0, 1.0)
    if kind == "external_square":
        return base_gate**2
    if kind == "external_linear":
        return base_gate
    rank = frame["base_pred"].rank(pct=True).to_numpy(float)
    if kind == "top_external":
        return base_gate * (rank >= 0.90)
    if kind == "directional_under":
        prior_up = (frame["prior_shrink075"].to_numpy(float) + 1.0) > (frame["base_pred"].to_numpy(float) + 1.0)
        return base_gate * prior_up.astype(float) * np.clip((rank - 0.70) / 0.25, 0.0, 1.0)
    raise KeyError(kind)


def apply_log_residual(frame: pd.DataFrame, raw_resid: np.ndarray, gate: np.ndarray, shrink: float) -> pd.DataFrame:
    anchor = frame["prior_shrink075"].to_numpy(float)
    pred = np.expm1(np.log1p(np.maximum(anchor, 0.0)) + shrink * raw_resid * gate)
    out = frame[ROUTE].copy()
    out["pred"] = np.maximum(np.nan_to_num(pred, nan=0.0, posinf=1e12, neginf=0.0), 0.0)
    return out


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    metric_rows = []
    leakage_rows = []
    residual_shrinks = [0.015, 0.020, 0.025, 0.030, 0.035, 0.040, 0.050, 0.060]
    gates = ["external_linear", "external_square", "top_external", "directional_under"]

    for split in SPLITS:
        raw = load_split(split)
        cases = [
            ("val", raw["train"], raw["val"].rename(columns={"tons": "target"})),
            ("test", pd.concat([raw["train"], raw["context"]], ignore_index=True), raw["test"].rename(columns={"tons": "target"})),
        ]
        for baseline_name in BASELINES:
            train_examples_by_dataset: dict[str, pd.DataFrame] = {}
            raw_resid_by_dataset: dict[str, np.ndarray] = {}
            for dataset, history, target in cases:
                target_year = int(target["year"].iloc[0])
                pred_frame = route_frame_custom(history, target[ROUTE], target_year, state_year, national, baseline_name)
                leakage_rows.append({
                    "split": split,
                    "dataset": dataset,
                    "baseline": baseline_name,
                    "target_year": target_year,
                    "max_feature_year": int(pred_frame["available_through_year"].max()),
                })

                for pred_col, suffix in [("base_pred", "base"), ("prior_shrink075", "prior075"), ("prior_current", "prior100")]:
                    pred = pred_frame[ROUTE + [pred_col]].rename(columns={pred_col: "pred"})
                    merged = target.merge(pred, on=ROUTE, how="left")
                    metric_rows.append({"experiment": f"{baseline_name}__{suffix}", "split": split, "dataset": dataset, "shrink": 0.0, "gate": "none", **metrics(merged["target"], merged["pred"])})

                train_ex = training_examples_custom(history, state_year, national, baseline_name)
                if train_ex.empty:
                    continue
                pred_frame = pred_frame.copy()
                pred_frame["anchor_pred"] = pred_frame["prior_shrink075"]
                train_examples_by_dataset[dataset] = train_ex
                raw_resid_by_dataset[dataset] = fit_fe_lgb(train_ex, pred_frame)

                for gate_name in gates:
                    gate = movement_gate(pred_frame, gate_name)
                    for shrink in residual_shrinks:
                        pred = apply_log_residual(pred_frame, raw_resid_by_dataset[dataset], gate, shrink)
                        merged = target.merge(pred, on=ROUTE, how="left")
                        metric_rows.append({
                            "experiment": f"{baseline_name}__prior075_fe_lgb__{gate_name}__shrink_{shrink:.3f}",
                            "split": split,
                            "dataset": dataset,
                            "shrink": shrink,
                            "gate": gate_name,
                            **metrics(merged["target"], merged["pred"]),
                        })

    metric_df = pd.DataFrame(metric_rows)
    metric_df.to_csv(RESULT_ROOT / "split_metrics.csv", index=False)
    pd.DataFrame(leakage_rows).to_csv(RESULT_ROOT / "leakage_audit.csv", index=False)
    for dataset in ["val", "test"]:
        board = weighted_board(metric_df, dataset)
        board.to_csv(RESULT_ROOT / f"{dataset}_weighted_leaderboard.csv", index=False)
        print(f"\n{dataset} leaderboard")
        print(board.head(80).to_string(index=False))


if __name__ == "__main__":
    run()
