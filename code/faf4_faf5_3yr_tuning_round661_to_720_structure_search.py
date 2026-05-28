from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from faf4_faf5_3yr_tuning_round14_external_residual import load_external_state_year, load_split
from faf4_faf5_3yr_tuning_round41_to_55_external_rule_priors import ROUTE, SPLITS, WEIGHTS, metrics
from faf4_faf5_3yr_tuning_round321_to_360_alternative_baselines import route_frame_custom, training_examples_custom


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round661_to_720_structure_search"
RANDOM_STATE = 20260514

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)


def weighted_board(metric_df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    rows = []
    scoped = metric_df[metric_df["dataset"].eq(dataset)]
    for exp, group in scoped.groupby("experiment"):
        if set(group["split"]) != set(SPLITS):
            continue
        row = {"experiment": exp, "dataset": dataset}
        for metric in ["rmse", "mae", "wmape", "rmsle", "r2"]:
            row[f"weighted_{metric}"] = float(sum(WEIGHTS[s] * group.loc[group["split"].eq(s), metric].iloc[0] for s in SPLITS))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("weighted_rmse").reset_index(drop=True)


def route_actual(history: pd.DataFrame, target_year: int) -> pd.DataFrame:
    return history[history["year"].eq(target_year)].groupby(ROUTE, as_index=False)["tons"].sum().rename(columns={"target": "target", "tons": "target"})


def window_years(target_year: int) -> list[int]:
    return [target_year - 5, target_year - 4, target_year - 3]


def route_series(history: pd.DataFrame, target_routes: pd.DataFrame, target_year: int) -> pd.DataFrame:
    years = window_years(target_year)
    table = (
        history[history["year"].isin(years)]
        .groupby(ROUTE + ["year"], as_index=False)["tons"]
        .sum()
        .pivot_table(index=ROUTE, columns="year", values="tons", aggfunc="sum")
        .reindex(columns=years)
    )
    out = target_routes[ROUTE].merge(table.reset_index(), on=ROUTE, how="left")
    for year in years:
        out[year] = out[year].fillna(0.0)
    out = out.rename(columns={years[0]: "route_t_lag5", years[1]: "route_t_lag4", years[2]: "route_t_lag3"})
    lag_cols = ["route_t_lag5", "route_t_lag4", "route_t_lag3"]
    out["route_avg3"] = out[lag_cols].mean(axis=1)
    out["route_wmean3"] = 0.2 * out["route_t_lag5"] + 0.3 * out["route_t_lag4"] + 0.5 * out["route_t_lag3"]
    out["route_median3"] = out[lag_cols].median(axis=1)
    out["route_std3"] = out[lag_cols].std(axis=1).fillna(0.0)
    out["route_trend_5to3"] = out["route_t_lag3"] - out["route_t_lag5"]
    out["route_recent_ratio"] = (out["route_t_lag3"] + 1.0) / (out["route_t_lag5"] + 1.0)
    out["route_volatility"] = out["route_std3"] / (out["route_avg3"] + 1.0)
    out["is_intrastate"] = (out["origin"] == out["destination"]).astype(int)
    return out


def commodity_structure_features(history: pd.DataFrame, target_routes: pd.DataFrame, target_year: int) -> pd.DataFrame:
    years = window_years(target_year)
    recent_year = target_year - 3
    hist = history[history["year"].isin(years)].copy()
    comm_year = hist.groupby(ROUTE + ["commodity", "year"], as_index=False).agg(tons=("tons", "sum"), value=("value", "sum"), tmiles=("tmiles", "sum"))
    wide = comm_year.pivot_table(index=ROUTE + ["commodity"], columns="year", values="tons", aggfunc="sum").reindex(columns=years)
    recent = wide[recent_year].fillna(0.0)
    prev_med = wide[[years[0], years[1]]].median(axis=1, skipna=True).fillna(0.0)
    ratio = (recent + 1.0) / (prev_med + 1.0)
    repaired_recent = np.minimum(np.maximum(recent, 0.35 * prev_med), 2.75 * prev_med)
    repair = pd.DataFrame({
        "commodity": wide.index.get_level_values("commodity"),
        "robust_recent": repaired_recent.to_numpy(float),
        "recent": recent.to_numpy(float),
        "shock": ((ratio < 0.35) | (ratio > 2.75)).to_numpy(float),
    }, index=wide.index.droplevel("commodity")).reset_index()
    route_repair = repair.groupby(ROUTE, as_index=False).agg(
        robust_recent_route=("robust_recent", "sum"),
        raw_recent_route=("recent", "sum"),
        shock_commodity_count=("shock", "sum"),
    )
    route_repair["robust_repair_ratio"] = (route_repair["robust_recent_route"] + 1.0) / (route_repair["raw_recent_route"] + 1.0)

    recent_comm = comm_year[comm_year["year"].eq(recent_year)].copy()
    recent_comm["unit_value"] = recent_comm["value"] / recent_comm["tons"].replace(0.0, np.nan)
    recent_comm["tmiles_per_ton"] = recent_comm["tmiles"] / recent_comm["tons"].replace(0.0, np.nan)
    route_total = recent_comm.groupby(ROUTE)["tons"].transform("sum")
    recent_comm["share"] = recent_comm["tons"] / route_total.replace(0.0, np.nan)
    recent_comm["share"] = recent_comm["share"].fillna(0.0)
    entropy = (
        recent_comm.assign(ent=lambda x: -np.clip(x["share"], 1e-12, 1.0) * np.log(np.clip(x["share"], 1e-12, 1.0)))
        .groupby(ROUTE, as_index=False)
        .agg(
            commodity_entropy=("ent", "sum"),
            active_commodity_count=("tons", lambda s: float((s > 0).sum())),
            top_commodity_share=("share", "max"),
            unit_value_wavg=("unit_value", "mean"),
            tmiles_per_ton_wavg=("tmiles_per_ton", "mean"),
        )
    )
    out = target_routes[ROUTE].merge(route_repair, on=ROUTE, how="left").merge(entropy, on=ROUTE, how="left")
    return out.fillna(0.0)


def flow_network_features(history: pd.DataFrame, target_routes: pd.DataFrame, target_year: int) -> pd.DataFrame:
    recent_year = target_year - 3
    recent = history[history["year"].eq(recent_year)].groupby(ROUTE, as_index=False)["tons"].sum()
    out_tot = recent.groupby("origin", as_index=False)["tons"].sum().rename(columns={"origin": "state", "tons": "state_out_tons"})
    in_tot = recent.groupby("destination", as_index=False)["tons"].sum().rename(columns={"destination": "state", "tons": "state_in_tons"})
    state = out_tot.merge(in_tot, on="state", how="outer").fillna(0.0)
    state["state_flow_balance"] = (state["state_out_tons"] - state["state_in_tons"]) / (state["state_out_tons"] + state["state_in_tons"] + 1.0)
    frame = target_routes[ROUTE].copy()
    frame = frame.merge(state.add_prefix("origin_").rename(columns={"origin_state": "origin"}), on="origin", how="left")
    frame = frame.merge(state.add_prefix("destination_").rename(columns={"destination_state": "destination"}), on="destination", how="left")
    frame["od_flow_pressure"] = frame["origin_state_flow_balance"].fillna(0.0) - frame["destination_state_flow_balance"].fillna(0.0)
    return frame.fillna(0.0)


def add_external_movement_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    ratio_cols = [
        c
        for c in out.columns
        if c.startswith(("origin_ratio_", "destination_ratio_", "od_avg_ratio_", "national_ratio_", "origin_pcechg_", "destination_pcechg_", "od_avg_pcechg_"))
    ]
    if ratio_cols:
        vals = out[ratio_cols].fillna(1.0).clip(0.65, 1.50).to_numpy(float)
        logs = np.log(vals)
        out["external_abs_move_max"] = np.max(np.abs(logs), axis=1)
        out["external_abs_move_mean"] = np.mean(np.abs(logs), axis=1)
        out["external_signed_move_sum"] = np.sum(logs, axis=1)
    else:
        out["external_abs_move_max"] = 0.0
        out["external_abs_move_mean"] = 0.0
        out["external_signed_move_sum"] = 0.0
    out["prior075_ratio"] = (out["prior_shrink075"] + 1.0) / (out["base_pred"] + 1.0)
    out["prior100_ratio"] = (out["prior_current"] + 1.0) / (out["base_pred"] + 1.0)
    return out


def route_model_frame(history: pd.DataFrame, target_routes: pd.DataFrame, target_year: int, state_year: pd.DataFrame, national: pd.DataFrame) -> pd.DataFrame:
    base = route_frame_custom(history, target_routes, target_year, state_year, national, "route_blend20_avg3")
    base = add_external_movement_features(base)
    out = base.merge(route_series(history, target_routes, target_year), on=ROUTE, how="left")
    out = out.merge(commodity_structure_features(history, target_routes, target_year), on=ROUTE, how="left")
    out = out.merge(flow_network_features(history, target_routes, target_year), on=ROUTE, how="left")
    out["target_year"] = target_year
    out["base_rank_pct"] = out["base_pred"].rank(pct=True)
    out["large_intrastate"] = ((out["is_intrastate_x"].fillna(out["is_intrastate_y"]).fillna(0.0) > 0.5) & (out["base_rank_pct"] >= 0.90)).astype(int)
    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def training_frame(history: pd.DataFrame, state_year: pd.DataFrame, national: pd.DataFrame) -> pd.DataFrame:
    rows = []
    min_year = int(history["year"].min())
    max_year = int(history["year"].max())
    for target_year in range(min_year + 5, max_year + 1):
        target = route_actual(history, target_year)
        if target.empty:
            continue
        frame = route_model_frame(history, target[ROUTE], target_year, state_year, national)
        rows.append(frame.merge(target, on=ROUTE, how="left"))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def numeric_columns(frame: pd.DataFrame) -> list[str]:
    blocked = {"target", "available_through_year"}
    return [c for c in frame.columns if c not in blocked and c not in ROUTE and pd.api.types.is_numeric_dtype(frame[c])]


def repair_baseline(frame: pd.DataFrame, strength: float) -> pd.DataFrame:
    repaired = frame["prior_shrink075"] * (1.0 + strength * (frame["robust_repair_ratio"].clip(0.70, 1.30) - 1.0))
    out = frame[ROUTE].copy()
    out["pred"] = repaired.clip(lower=0.0)
    return out


def direct_model_predictions(train: pd.DataFrame, pred_frame: pd.DataFrame) -> dict[str, np.ndarray]:
    cols = numeric_columns(train)
    X_train = train[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    X_pred = pred_frame[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y = np.log1p(train["target"].clip(lower=0.0).to_numpy(float))
    weights = np.power(np.maximum(train["target"].to_numpy(float), 1.0), 0.60)

    keep = np.ones(len(train), dtype=bool)

    models = {
        "hgb_direct_log": HistGradientBoostingRegressor(
            loss="squared_error",
            learning_rate=0.045,
            max_iter=140,
            max_leaf_nodes=15,
            l2_regularization=0.20,
            min_samples_leaf=30,
            random_state=RANDOM_STATE,
        ),
        "hgb_direct_poisson": HistGradientBoostingRegressor(
            loss="poisson",
            learning_rate=0.040,
            max_iter=120,
            max_leaf_nodes=15,
            l2_regularization=0.30,
            min_samples_leaf=35,
            random_state=RANDOM_STATE,
        ),
        "rf_direct_log": RandomForestRegressor(
            n_estimators=90,
            max_depth=8,
            min_samples_leaf=10,
            max_features=0.70,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "extratrees_direct_log": ExtraTreesRegressor(
            n_estimators=110,
            max_depth=8,
            min_samples_leaf=8,
            max_features=0.70,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "ridge_direct_log": make_pipeline(StandardScaler(), Ridge(alpha=20.0)),
    }

    preds: dict[str, np.ndarray] = {}
    for name, model in models.items():
        if "poisson" in name:
            model.fit(X_train.loc[keep], np.expm1(y[keep]), sample_weight=weights[keep])
            preds[name] = np.log1p(np.maximum(model.predict(X_pred), 0.0))
        else:
            if name in {"ridge_direct_log"}:
                model.fit(X_train.loc[keep], y[keep])
            else:
                model.fit(X_train.loc[keep], y[keep], sample_weight=weights[keep])
            preds[name] = model.predict(X_pred)
    preds["ens_tree_direct_log"] = np.mean([preds["hgb_direct_log"], preds["rf_direct_log"], preds["extratrees_direct_log"]], axis=0)
    preds["ens_all_direct_log"] = np.mean(list(preds.values()), axis=0)
    return preds


def analog_ratio_prediction(train: pd.DataFrame, pred_frame: pd.DataFrame, k: int, shrink: float) -> pd.DataFrame:
    cols = [
        c
        for c in numeric_columns(train)
        if c
        in {
            "base_pred",
            "prior_shrink075",
            "route_recent_ratio",
            "route_volatility",
            "commodity_entropy",
            "top_commodity_share",
            "shock_commodity_count",
            "external_abs_move_max",
            "external_signed_move_sum",
            "od_flow_pressure",
            "robust_repair_ratio",
            "base_rank_pct",
        }
    ]
    train_x = train[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    pred_x = pred_frame[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    mean = train_x.mean()
    std = train_x.std().replace(0.0, 1.0)
    train_z = ((train_x - mean) / std).to_numpy(float)
    pred_z = ((pred_x - mean) / std).to_numpy(float)
    train_ratio = np.log((train["target"].to_numpy(float) + 1.0) / (train["prior_shrink075"].to_numpy(float) + 1.0))
    out_ratio = np.zeros(len(pred_frame), dtype=float)
    batch = 512
    for start in range(0, len(pred_z), batch):
        stop = min(start + batch, len(pred_z))
        dist = ((pred_z[start:stop, None, :] - train_z[None, :, :]) ** 2).sum(axis=2)
        idx = np.argpartition(dist, kth=min(k, len(train_z) - 1), axis=1)[:, :k]
        weight = 1.0 / (np.take_along_axis(dist, idx, axis=1) + 1e-6)
        ratios = train_ratio[idx]
        out_ratio[start:stop] = (weight * ratios).sum(axis=1) / weight.sum(axis=1)
    pred = np.expm1(np.log1p(pred_frame["prior_shrink075"].clip(lower=0.0).to_numpy(float)) + shrink * np.clip(out_ratio, -0.60, 0.60))
    out = pred_frame[ROUTE].copy()
    out["pred"] = np.maximum(pred, 0.0)
    return out


def blended_direct_prediction(frame: pd.DataFrame, raw_log_pred: np.ndarray, blend: float) -> pd.DataFrame:
    direct = np.expm1(raw_log_pred)
    prior = frame["prior_shrink075"].to_numpy(float)
    pred = (1.0 - blend) * prior + blend * np.maximum(direct, 0.0)
    out = frame[ROUTE].copy()
    out["pred"] = np.maximum(pred, 0.0)
    return out


def add_metric(metric_rows: list[dict], experiment: str, split: str, dataset: str, target: pd.DataFrame, pred: pd.DataFrame) -> None:
    merged = target.merge(pred, on=ROUTE, how="left").fillna({"pred": 0.0})
    metric_rows.append({"experiment": experiment, "split": split, "dataset": dataset, **metrics(merged["target"], merged["pred"])})


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    metric_rows = []
    leakage_rows = []

    repair_strengths = [0.25, 0.50, 0.75]
    direct_blends = [0.15, 0.30, 0.50]
    analog_specs = [(25, 0.20)]

    for split in SPLITS:
        raw = load_split(split)
        cases = [
            ("val", raw["train"], raw["val"].rename(columns={"tons": "target"})),
            ("test", pd.concat([raw["train"], raw["context"]], ignore_index=True), raw["test"].rename(columns={"tons": "target"})),
        ]
        for dataset, history, target in cases:
            target_year = int(target["year"].iloc[0])
            train = training_frame(history, state_year, national)
            pred_frame = route_model_frame(history, target[ROUTE], target_year, state_year, national)
            leakage_rows.append({
                "split": split,
                "dataset": dataset,
                "target_year": target_year,
                "max_available_through_year": int(pred_frame["available_through_year"].max()),
                "allowed_feature_year": target_year - 3,
            })

            for col in ["base_pred", "prior_shrink075", "prior_current"]:
                add_metric(metric_rows, col, split, dataset, target, pred_frame[ROUTE + [col]].rename(columns={col: "pred"}))

            for strength in repair_strengths:
                add_metric(
                    metric_rows,
                    f"robust_recent_repair_prior075__strength_{strength:.2f}",
                    split,
                    dataset,
                    target,
                    repair_baseline(pred_frame, strength),
                )

            raw_direct = direct_model_predictions(train, pred_frame)
            for model_name, raw_log in raw_direct.items():
                for blend in direct_blends:
                    add_metric(
                        metric_rows,
                        f"{model_name}__blend_{blend:.2f}",
                        split,
                        dataset,
                        target,
                        blended_direct_prediction(pred_frame, raw_log, blend),
                    )

            for k, shrink in analog_specs:
                add_metric(
                    metric_rows,
                    f"analog_knn_ratio__k_{k:02d}__shrink_{shrink:.2f}",
                    split,
                    dataset,
                    target,
                    analog_ratio_prediction(train, pred_frame, k=k, shrink=shrink),
                )

    metric_df = pd.DataFrame(metric_rows)
    metric_df.to_csv(RESULT_ROOT / "split_metrics.csv", index=False)
    pd.DataFrame(leakage_rows).to_csv(RESULT_ROOT / "leakage_audit.csv", index=False)
    for dataset in ["val", "test"]:
        board = weighted_board(metric_df, dataset)
        board.to_csv(RESULT_ROOT / f"{dataset}_weighted_leaderboard.csv", index=False)
        print(f"\n{dataset} leaderboard")
        print(board.head(50).to_string(index=False))


if __name__ == "__main__":
    run()
