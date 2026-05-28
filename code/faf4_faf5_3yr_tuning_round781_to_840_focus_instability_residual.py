from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor

from faf4_faf5_3yr_tuning_round41_to_55_external_rule_priors import ROUTE, SPLITS, WEIGHTS, metrics
from faf4_faf5_3yr_tuning_round471_to_500_commodity_error_guided import ENTITY, commodity_median_base, load_split
from faf4_faf5_3yr_tuning_round571_to_620_route_total_sources_scalar import scalar_normalize
from faf4_faf5_3yr_tuning_round661_to_720_structure_search import load_external_state_year, numeric_columns, route_model_frame, training_frame
from faf4_faf5_3yr_tuning_round721_to_780_instability_residual import add_residual_target, instability_scores


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round781_to_840_focus_instability_residual"
RANDOM_STATE = 20260514

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

FOCUS_COMMODITIES = ["Natural sands", "Gravel", "Cereal grains", "Logs", "Fuel oils", "Gasoline", "Coal"]
FOCUS_BULK = ["Natural sands", "Gravel", "Coal"]
FOCUS_AG = ["Cereal grains", "Logs"]
FOCUS_FUEL = ["Fuel oils", "Gasoline"]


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


def focus_commodity_features(history: pd.DataFrame, target_routes: pd.DataFrame, target_year: int) -> pd.DataFrame:
    years = [target_year - 5, target_year - 4, target_year - 3]
    recent_year = target_year - 3
    hist = history[history["year"].isin(years)]
    comm = hist.groupby(ROUTE + ["commodity", "year"], as_index=False)["tons"].sum()
    wide = comm.pivot_table(index=ROUTE + ["commodity"], columns="year", values="tons", aggfunc="sum").reindex(columns=years)
    if wide.empty:
        out = target_routes[ROUTE].copy()
        for col in [
            "focus_share_recent", "focus_bulk_share_recent", "focus_ag_share_recent", "focus_fuel_share_recent",
            "focus_shock_count", "focus_shock_share", "focus_repair_ratio",
        ]:
            out[col] = 0.0
        return out

    recent = wide[recent_year].fillna(0.0)
    prev_med = wide[[years[0], years[1]]].median(axis=1, skipna=True).fillna(0.0)
    ratio = (recent + 1.0) / (prev_med + 1.0)
    shock = ((ratio < 0.35) | (ratio > 2.75)).astype(float)
    repaired = np.minimum(np.maximum(recent, 0.35 * prev_med), 2.75 * prev_med)
    tab = pd.DataFrame({
        "origin": wide.index.get_level_values("origin"),
        "destination": wide.index.get_level_values("destination"),
        "commodity": wide.index.get_level_values("commodity"),
        "recent": recent.to_numpy(float),
        "prev_med": prev_med.to_numpy(float),
        "shock": shock.to_numpy(float),
        "repaired": repaired.to_numpy(float),
    })
    tab["is_focus"] = tab["commodity"].isin(FOCUS_COMMODITIES).astype(float)
    tab["is_focus_bulk"] = tab["commodity"].isin(FOCUS_BULK).astype(float)
    tab["is_focus_ag"] = tab["commodity"].isin(FOCUS_AG).astype(float)
    tab["is_focus_fuel"] = tab["commodity"].isin(FOCUS_FUEL).astype(float)
    route_total = tab.groupby(ROUTE)["recent"].transform("sum").replace(0.0, np.nan)
    tab["share"] = tab["recent"] / route_total
    tab["focus_shock_tons"] = tab["recent"] * tab["shock"] * tab["is_focus"]
    tab["focus_repaired_tons"] = tab["repaired"] * tab["is_focus"] + tab["recent"] * (1.0 - tab["is_focus"])
    grouped = tab.groupby(ROUTE, as_index=False).agg(
        focus_recent=("recent", lambda s: float(s[tab.loc[s.index, "is_focus"].eq(1.0)].sum())),
        focus_bulk_recent=("recent", lambda s: float(s[tab.loc[s.index, "is_focus_bulk"].eq(1.0)].sum())),
        focus_ag_recent=("recent", lambda s: float(s[tab.loc[s.index, "is_focus_ag"].eq(1.0)].sum())),
        focus_fuel_recent=("recent", lambda s: float(s[tab.loc[s.index, "is_focus_fuel"].eq(1.0)].sum())),
        route_recent=("recent", "sum"),
        focus_shock_count=("shock", lambda s: float((s * tab.loc[s.index, "is_focus"]).sum())),
        focus_shock_tons=("focus_shock_tons", "sum"),
        focus_repaired_route=("focus_repaired_tons", "sum"),
    )
    grouped["focus_share_recent"] = grouped["focus_recent"] / grouped["route_recent"].replace(0.0, np.nan)
    grouped["focus_bulk_share_recent"] = grouped["focus_bulk_recent"] / grouped["route_recent"].replace(0.0, np.nan)
    grouped["focus_ag_share_recent"] = grouped["focus_ag_recent"] / grouped["route_recent"].replace(0.0, np.nan)
    grouped["focus_fuel_share_recent"] = grouped["focus_fuel_recent"] / grouped["route_recent"].replace(0.0, np.nan)
    grouped["focus_shock_share"] = grouped["focus_shock_tons"] / grouped["route_recent"].replace(0.0, np.nan)
    grouped["focus_repair_ratio"] = (grouped["focus_repaired_route"] + 1.0) / (grouped["route_recent"] + 1.0)
    cols = ROUTE + [
        "focus_share_recent", "focus_bulk_share_recent", "focus_ag_share_recent", "focus_fuel_share_recent",
        "focus_shock_count", "focus_shock_share", "focus_repair_ratio",
    ]
    return target_routes[ROUTE].merge(grouped[cols], on=ROUTE, how="left").fillna(0.0)


def focus_frame(history: pd.DataFrame, target_routes: pd.DataFrame, target_year: int, state_year: pd.DataFrame, national: pd.DataFrame) -> pd.DataFrame:
    out = route_model_frame(history, target_routes, target_year, state_year, national)
    out = out.merge(focus_commodity_features(history, target_routes, target_year), on=ROUTE, how="left")
    out = instability_scores(out)
    out["focus_gate"] = np.maximum(
        np.clip(out["focus_shock_share"].fillna(0.0) / 0.15, 0.0, 1.0),
        np.clip(np.abs(np.log(out["focus_repair_ratio"].fillna(1.0).clip(0.55, 1.70))) / 0.18, 0.0, 1.0),
    )
    out["focus_size_gate"] = out["focus_gate"] * np.clip((out["base_rank_pct"].fillna(0.0) - 0.65) / 0.30, 0.0, 1.0)
    out["focus_external_gate"] = np.maximum(out["focus_gate"], out["gate_external"]) * np.clip((out["base_rank_pct"].fillna(0.0) - 0.70) / 0.25, 0.0, 1.0)
    out["focus_bulk_gate"] = np.clip(out["focus_bulk_share_recent"].fillna(0.0) / 0.30, 0.0, 1.0) * out["focus_gate"]
    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def train_focus_frame(history: pd.DataFrame, state_year: pd.DataFrame, national: pd.DataFrame) -> pd.DataFrame:
    rows = []
    base = training_frame(history, state_year, national)
    for target_year, target in base.groupby("target_year"):
        frame = focus_frame(history, target[ROUTE], int(target_year), state_year, national)
        rows.append(frame.merge(target[ROUTE + ["target"]], on=ROUTE, how="left"))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def fit_models(train: pd.DataFrame, pred_frame: pd.DataFrame) -> dict[str, np.ndarray]:
    cols = [c for c in numeric_columns(train) if c not in {"log_residual", "abs_log_residual", "anchor_pred"}]
    X_train = train[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    X_pred = pred_frame[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y = train["log_residual"].clip(-0.65, 0.65).to_numpy(float)
    weights = np.power(np.maximum(train["target"].to_numpy(float), 1.0), 0.55) * (1.0 + train["focus_gate"].to_numpy(float))
    models = {
        "extra_focus_resid": ExtraTreesRegressor(
            n_estimators=160, max_depth=8, min_samples_leaf=8, max_features=0.75, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "hgb_focus_resid": HistGradientBoostingRegressor(
            loss="squared_error", learning_rate=0.035, max_iter=180, max_leaf_nodes=15, l2_regularization=0.35,
            min_samples_leaf=30, random_state=RANDOM_STATE,
        ),
        "rf_focus_resid": RandomForestRegressor(
            n_estimators=130, max_depth=8, min_samples_leaf=10, max_features=0.70, random_state=RANDOM_STATE, n_jobs=-1
        ),
    }
    out = {}
    for name, model in models.items():
        model.fit(X_train, y, sample_weight=weights)
        out[name] = np.clip(model.predict(X_pred), -0.55, 0.55)
    out["hybrid_extra_hgb"] = 0.65 * out["extra_focus_resid"] + 0.35 * out["hgb_focus_resid"]
    return out


def route_prediction(frame: pd.DataFrame, raw: np.ndarray, gate: np.ndarray, shrink: float) -> pd.DataFrame:
    anchor = frame["prior_shrink075"].to_numpy(float).clip(min=0.0)
    pred = np.expm1(np.log1p(anchor) + shrink * raw * gate.clip(0.0, 1.0))
    out = frame[ROUTE].copy()
    out["pred"] = np.maximum(np.nan_to_num(pred, nan=0.0, posinf=1e12, neginf=0.0), 0.0)
    return out


def route_pred_to_target(route_pred: pd.DataFrame) -> pd.DataFrame:
    return route_pred.rename(columns={"pred": "route_target_pred"})[ROUTE + ["route_target_pred"]]


def add_metrics(rows, experiment, split, dataset, route_target, commodity_target, route_pred, commodity_pred) -> None:
    route = route_target.rename(columns={"tons": "target"}).merge(route_pred, on=ROUTE, how="left").fillna({"pred": 0.0})
    rows.append({"experiment": experiment, "split": split, "dataset": dataset, "level": "route", **metrics(route["target"], route["pred"])})
    comm = commodity_target.merge(commodity_pred[ENTITY + ["pred"]], on=ENTITY, how="left").fillna({"pred": 0.0})
    rows.append({"experiment": experiment, "split": split, "dataset": dataset, "level": "commodity", **metrics(comm["tons"], comm["pred"])})


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    metric_rows = []
    leakage_rows = []
    shrinks = [0.07, 0.10, 0.13, 0.16]
    gates = ["focus_gate", "focus_size_gate", "focus_external_gate", "focus_bulk_gate", "commodity_instability_gate"]

    for split in SPLITS:
        raw = load_split(split)
        cases = [
            ("val", raw["train"], raw["val"], raw["val_commodity"]),
            ("test", pd.concat([raw["train"], raw["context"]], ignore_index=True), raw["test"], raw["test_commodity"]),
        ]
        for dataset, history, route_target, commodity_target in cases:
            target_year = int(route_target["year"].iloc[0])
            train = add_residual_target(train_focus_frame(history, state_year, national), "prior_shrink075")
            pred_frame = focus_frame(history, route_target[ROUTE], target_year, state_year, national)
            leakage_rows.append({"split": split, "dataset": dataset, "target_year": target_year, "max_available_through_year": int(pred_frame["available_through_year"].max())})

            commodity_base = commodity_median_base(history, commodity_target, target_year).rename(columns={"median3": "pred"})[
                ENTITY + ["commodity_group", "pred"]
            ]
            route_anchor = pred_frame[ROUTE + ["prior_shrink075"]].rename(columns={"prior_shrink075": "pred"})
            comm_anchor = scalar_normalize(commodity_base, route_pred_to_target(route_anchor), strength=1.0, cap=(0.85, 1.15))
            add_metrics(metric_rows, "prior_shrink075", split, dataset, route_target, commodity_target, route_anchor, comm_anchor)

            raw_resids = fit_models(train, pred_frame)
            for model_name, raw_resid in raw_resids.items():
                for gate_name in gates:
                    gate = pred_frame[gate_name].to_numpy(float)
                    for shrink in shrinks:
                        route_pred = route_prediction(pred_frame, raw_resid, gate, shrink)
                        comm_pred = scalar_normalize(commodity_base, route_pred_to_target(route_pred), strength=1.0, cap=(0.85, 1.15))
                        add_metrics(metric_rows, f"{model_name}__{gate_name}__shrink_{shrink:.2f}", split, dataset, route_target, commodity_target, route_pred, comm_pred)

                if model_name == "hybrid_extra_hgb":
                    hybrid_gate = np.maximum(pred_frame["focus_gate"].to_numpy(float), 0.5 * pred_frame["external_instability_gate"].to_numpy(float))
                    for shrink in [0.07, 0.10, 0.13]:
                        route_pred = route_prediction(pred_frame, raw_resid, hybrid_gate, shrink)
                        comm_pred = scalar_normalize(commodity_base, route_pred_to_target(route_pred), strength=1.0, cap=(0.85, 1.15))
                        add_metrics(metric_rows, f"{model_name}__focus_plus_external_half__shrink_{shrink:.2f}", split, dataset, route_target, commodity_target, route_pred, comm_pred)

    metric_df = pd.DataFrame(metric_rows)
    metric_df.to_csv(RESULT_ROOT / "split_metrics.csv", index=False)
    pd.DataFrame(leakage_rows).to_csv(RESULT_ROOT / "leakage_audit.csv", index=False)
    for dataset in ["val", "test"]:
        for level in ["route", "commodity"]:
            board = weighted_board(metric_df, dataset, level)
            board.to_csv(RESULT_ROOT / f"{dataset}_{level}_weighted_leaderboard.csv", index=False)
            print(f"\n{dataset} {level} leaderboard")
            print(board.head(40).to_string(index=False))


if __name__ == "__main__":
    run()
