from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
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
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round1021_to_1080_per_commodity_models"
RANDOM_STATE = 20260520

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)


STAT_CANDIDATES = {
    "stat_median3": "base_comm_pred",
    "stat_wmean3": "comm_wmean3",
    "stat_lag3": "comm_lag3",
    "stat_repair_recent": "comm_repair_recent",
}
STAT_FEATURES = [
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
    "base_pred",
    "prior_shrink075",
    "prior_current",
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
COMMODITY_FEATURES = [
    "unit_value_recent",
    "tmiles_per_ton_recent",
    "comm_share_of_route_base",
    "is_focus_commodity",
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


def add_repair_feature(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    prev = out[["comm_lag5", "comm_lag4"]].median(axis=1).fillna(0.0)
    recent = out["comm_lag3"].fillna(0.0)
    out["comm_repair_recent"] = np.minimum(np.maximum(recent, 0.35 * prev), 2.75 * prev)
    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def feature_list(frame: pd.DataFrame, family: str) -> list[str]:
    if family == "stat":
        candidates = STAT_FEATURES
    elif family == "stat_route":
        candidates = STAT_FEATURES + ROUTE_FEATURES
    elif family == "stat_route_commodity":
        candidates = STAT_FEATURES + ROUTE_FEATURES + COMMODITY_FEATURES
    else:
        raise KeyError(family)
    return [c for c in candidates if c in frame.columns and pd.api.types.is_numeric_dtype(frame[c])]


def model_predict(
    train: pd.DataFrame,
    pred: pd.DataFrame,
    family: str,
    model_name: str,
) -> np.ndarray:
    cols = feature_list(train, family)
    X_train = train[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    X_pred = pred[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y = np.log1p(train["target"].clip(lower=0.0).to_numpy(float))
    weights = np.power(np.maximum(train["target"].to_numpy(float), 1.0), 0.25)
    if model_name == "ridge":
        model = make_pipeline(StandardScaler(), Ridge(alpha=8.0))
        model.fit(X_train, y, ridge__sample_weight=weights)
    else:
        raise KeyError(model_name)
    return np.expm1(np.clip(model.predict(X_pred), 0.0, 18.0))


def score_candidate(actual: pd.Series, pred: np.ndarray) -> float:
    err = actual.to_numpy(float) - np.maximum(np.nan_to_num(pred, nan=0.0, posinf=1e12, neginf=0.0), 0.0)
    return float(np.sum(np.square(err)))


def choose_and_predict_one_commodity(train_all: pd.DataFrame, pred_all: pd.DataFrame, commodity: str) -> tuple[pd.DataFrame, dict[str, object]]:
    train = train_all[train_all["commodity"].eq(commodity)].copy()
    pred = pred_all[pred_all["commodity"].eq(commodity)].copy()
    if pred.empty:
        return pred_all.iloc[0:0][ENTITY + ["commodity_group"]].assign(pred=[]), {}

    selected = "stat_median3"
    holdout_sse = np.nan
    median_sse = np.nan
    holdout_n = 0
    candidates: dict[str, float] = {}

    if not train.empty and train["target_year"].nunique() >= 2:
        holdout_year = int(train["target_year"].max())
        fit_rows = train[train["target_year"].lt(holdout_year)].copy()
        holdout = train[train["target_year"].eq(holdout_year)].copy()
        holdout_n = len(holdout)
        if len(fit_rows) >= 25 and holdout_n >= 10:
            for name, col in STAT_CANDIDATES.items():
                candidates[name] = score_candidate(holdout["target"], holdout[col].to_numpy(float))

            model_specs = [
                ("ridge_stat", "stat", "ridge", 25),
                ("ridge_stat_route", "stat_route", "ridge", 35),
                ("ridge_full", "stat_route_commodity", "ridge", 35),
            ]
            for name, family, model_name, min_train in model_specs:
                if len(fit_rows) < min_train or holdout_n < 20:
                    continue
                try:
                    candidates[name] = score_candidate(holdout["target"], model_predict(fit_rows, holdout, family, model_name))
                except Exception:
                    continue

            median_sse = candidates.get("stat_median3", np.nan)
            best_name = min(candidates, key=candidates.get)
            best_sse = candidates[best_name]
            if np.isfinite(median_sse) and best_sse <= 0.98 * median_sse:
                selected = best_name
                holdout_sse = best_sse
            else:
                holdout_sse = median_sse

    if selected in STAT_CANDIDATES:
        raw_pred = pred[STAT_CANDIDATES[selected]].to_numpy(float)
    elif selected.startswith("ridge"):
        family = "stat" if selected == "ridge_stat" else "stat_route" if selected == "ridge_stat_route" else "stat_route_commodity"
        raw_pred = model_predict(train, pred, family, "ridge")
    else:
        raw_pred = pred["base_comm_pred"].to_numpy(float)

    out = pred[ENTITY + ["commodity_group", "base_comm_pred"]].copy()
    stat_envelope = pred[["base_comm_pred", "comm_lag5", "comm_lag4", "comm_lag3", "comm_wmean3", "comm_repair_recent"]].max(axis=1)
    upper = np.maximum(3.0 * stat_envelope.to_numpy(float) + 10.0, 25.0)
    out["raw_pred"] = np.clip(np.nan_to_num(raw_pred, nan=0.0, posinf=1e12, neginf=0.0), 0.0, upper)
    info = {
        "commodity": commodity,
        "selected": selected,
        "train_rows": int(len(train)),
        "holdout_rows": int(holdout_n),
        "median_holdout_sse": median_sse,
        "selected_holdout_sse": holdout_sse,
        "candidate_count": int(len(candidates)),
    }
    return out, info


def per_commodity_prediction(train: pd.DataFrame, pred_frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    parts = []
    infos = []
    for commodity in sorted(pred_frame["commodity"].dropna().astype(str).unique()):
        part, info = choose_and_predict_one_commodity(train, pred_frame, commodity)
        if not part.empty:
            parts.append(part)
        if info:
            infos.append(info)
    pred = pd.concat(parts, ignore_index=True) if parts else pred_frame[ENTITY + ["commodity_group", "base_comm_pred"]].assign(raw_pred=0.0)
    return pred, pd.DataFrame(infos)


def shrink_prediction(raw: pd.DataFrame, shrink: float) -> pd.DataFrame:
    out = raw[ENTITY + ["commodity_group"]].copy()
    out["pred"] = ((1.0 - shrink) * raw["base_comm_pred"].to_numpy(float) + shrink * raw["raw_pred"].to_numpy(float)).clip(min=0.0)
    return out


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


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    metric_rows = []
    leakage_rows = []
    selection_rows = []
    breakdowns = []

    for split in SPLITS:
        raw = load_split(split)
        cases = [
            ("val", raw["train"], raw["val"], raw["val_commodity"]),
            ("test", pd.concat([raw["train"], raw["context"]], ignore_index=True), raw["test"], raw["test_commodity"]),
        ]
        for dataset, history, route_target, commodity_target in cases:
            target_year = int(route_target["year"].iloc[0])
            train = add_repair_feature(training_commodity_frame(history, state_year, national))
            pred_frame = add_repair_feature(commodity_frame(history, commodity_target[ENTITY], target_year, state_year, national))
            leakage_rows.append({"split": split, "dataset": dataset, "target_year": target_year, "max_feature_year": target_year - 3})

            raw_pred, selected = per_commodity_prediction(train, pred_frame)
            selected["split"] = split
            selected["dataset"] = dataset
            selection_rows.append(selected)

            for exp, shrink in [
                ("commodity_median_base", 0.0),
                ("per_commodity_auto_shrink025", 0.25),
                ("per_commodity_auto_shrink050", 0.50),
                ("per_commodity_auto_raw", 1.0),
            ]:
                pred = shrink_prediction(raw_pred, shrink)
                add_metric_rows(metric_rows, exp, split, dataset, route_target, commodity_target, pred)
                if dataset == "val" and exp in {"commodity_median_base", "per_commodity_auto_shrink025", "per_commodity_auto_shrink050"}:
                    breakdowns.append(commodity_breakdown(split, dataset, exp, commodity_target, pred))

            route_train = add_residual_target(train_focus_frame(history, state_year, national), "prior_shrink075")
            route_frame = focus_frame(history, route_target[ROUTE], target_year, state_year, national)
            route_raw = fit_route_models(route_train, route_frame)["hgb_focus_resid"]
            route_pred = route_prediction(route_frame, route_raw, route_frame["commodity_instability_gate"].to_numpy(float), 0.16)
            route_model_target = route_pred_to_target(route_pred)
            for exp, shrink in [("per_commodity_auto_shrink025", 0.25), ("per_commodity_auto_shrink050", 0.50)]:
                scaled = scalar_normalize(shrink_prediction(raw_pred, shrink), route_model_target, strength=1.0, cap=(0.85, 1.15))
                add_metric_rows(metric_rows, f"{exp}__route_focus_scaled", split, dataset, route_target, commodity_target, scaled)

            route_target_pred = route_target[ROUTE + ["tons"]].rename(columns={"tons": "route_target_pred"})
            # Oracle route scaling is labeled explicitly and used only to isolate commodity mix quality.
            for exp, shrink in [("per_commodity_auto_shrink025", 0.25), ("per_commodity_auto_shrink050", 0.50)]:
                scaled = scalar_normalize(shrink_prediction(raw_pred, shrink), route_target_pred, strength=1.0, cap=(0.85, 1.15))
                add_metric_rows(metric_rows, f"{exp}__oracle_route_scaled", split, dataset, route_target, commodity_target, scaled)

    metric_df = pd.DataFrame(metric_rows)
    metric_df.to_csv(RESULT_ROOT / "split_metrics.csv", index=False)
    pd.DataFrame(leakage_rows).to_csv(RESULT_ROOT / "leakage_audit.csv", index=False)
    pd.concat(selection_rows, ignore_index=True).to_csv(RESULT_ROOT / "selected_model_by_commodity.csv", index=False)
    pd.concat(breakdowns, ignore_index=True).to_csv(RESULT_ROOT / "val_commodity_rmse_breakdown.csv", index=False)

    for dataset in ["val", "test"]:
        for level in ["route", "commodity"]:
            board = weighted_board(metric_df, dataset, level)
            board.to_csv(RESULT_ROOT / f"{dataset}_{level}_weighted_leaderboard.csv", index=False)
            print(f"\n{dataset} {level} leaderboard")
            print(board.to_string(index=False))


if __name__ == "__main__":
    run()
