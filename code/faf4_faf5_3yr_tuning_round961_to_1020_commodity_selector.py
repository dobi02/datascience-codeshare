from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from faf4_faf5_3yr_tuning_round41_to_55_external_rule_priors import ROUTE, SPLITS, WEIGHTS, add_group, metrics, route_sum
from faf4_faf5_3yr_tuning_round471_to_500_commodity_error_guided import ENTITY, load_split
from faf4_faf5_3yr_tuning_round571_to_620_route_total_sources_scalar import scalar_normalize
from faf4_faf5_3yr_tuning_round661_to_720_structure_search import load_external_state_year
from faf4_faf5_3yr_tuning_round721_to_780_instability_residual import add_residual_target
from faf4_faf5_3yr_tuning_round781_to_840_focus_instability_residual import fit_models, focus_frame, route_pred_to_target, route_prediction, train_focus_frame


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round961_to_1020_commodity_selector"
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


def commodity_stat_candidates(history: pd.DataFrame, commodity_target: pd.DataFrame, target_year: int) -> pd.DataFrame:
    years = years_for(target_year)
    hist = (
        history[history["year"].isin(years)]
        .groupby(ENTITY + ["year"], as_index=False)["tons"]
        .sum()
        .pivot_table(index=ENTITY, columns="year", values="tons", aggfunc="sum")
        .reindex(columns=years)
    )
    grid = commodity_target[ENTITY].drop_duplicates()
    if hist.empty:
        out = grid.copy()
        for col in ["median3", "q55", "q60", "wmean", "lag3", "repair_recent"]:
            out[col] = 0.0
        return add_group(out)
    stats = hist.reset_index()
    stats["median3"] = hist.median(axis=1, skipna=True).fillna(0.0).to_numpy(float)
    stats["q55"] = hist.quantile(0.55, axis=1, interpolation="linear").fillna(0.0).to_numpy(float)
    stats["q60"] = hist.quantile(0.60, axis=1, interpolation="linear").fillna(0.0).to_numpy(float)
    valid_w = hist.notna().mul(pd.Series([0.2, 0.3, 0.5], index=years), axis=1).sum(axis=1).replace(0.0, np.nan)
    stats["wmean"] = hist.fillna(0.0).mul(pd.Series([0.2, 0.3, 0.5], index=years), axis=1).sum(axis=1).div(valid_w).fillna(0.0).to_numpy(float)
    recent = hist[years[-1]].fillna(0.0)
    prev_med = hist[[years[0], years[1]]].median(axis=1, skipna=True).fillna(0.0)
    stats["lag3"] = recent.to_numpy(float)
    stats["repair_recent"] = np.minimum(np.maximum(recent, 0.35 * prev_med), 2.75 * prev_med).to_numpy(float)
    out = grid.merge(stats[ENTITY + ["median3", "q55", "q60", "wmean", "lag3", "repair_recent"]], on=ENTITY, how="left").fillna(0.0)
    return add_group(out)


def actual_for(history: pd.DataFrame, target_year: int) -> pd.DataFrame:
    return history[history["year"].eq(target_year)].groupby(ENTITY, as_index=False)["tons"].sum().rename(columns={"tons": "actual"})


def backtest_errors(history: pd.DataFrame) -> pd.DataFrame:
    rows = []
    min_year = int(history["year"].min())
    max_year = int(history["year"].max())
    for target_year in range(min_year + 5, max_year + 1):
        actual = actual_for(history, target_year)
        if actual.empty:
            continue
        stats = commodity_stat_candidates(history, actual[ENTITY], target_year).merge(actual, on=ENTITY, how="left")
        for cand in ["median3", "q55", "q60", "wmean", "lag3", "repair_recent"]:
            err = stats["actual"] - stats[cand]
            part = stats[ENTITY + ["commodity_group"]].copy()
            part["candidate"] = cand
            part["abs_error"] = err.abs()
            part["squared_error"] = err ** 2
            part["actual"] = stats["actual"]
            rows.append(part)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def select_by_commodity(history: pd.DataFrame, min_rows: int = 20) -> dict[str, str]:
    errors = backtest_errors(history)
    return select_by_commodity_from_errors(errors, min_rows)


def select_by_commodity_from_errors(errors: pd.DataFrame, min_rows: int = 20) -> dict[str, str]:
    if errors.empty:
        return {}
    score = errors.groupby(["commodity", "candidate"], as_index=False).agg(sse=("squared_error", "sum"), n=("squared_error", "size"))
    default = score.groupby("candidate", as_index=False)["sse"].sum().sort_values("sse").iloc[0]["candidate"]
    selected = {}
    for commodity, group in score.groupby("commodity"):
        if group["n"].max() < min_rows:
            selected[commodity] = str(default)
        else:
            selected[commodity] = str(group.sort_values("sse").iloc[0]["candidate"])
    return selected


def select_by_group(history: pd.DataFrame) -> dict[str, str]:
    errors = backtest_errors(history)
    return select_by_group_from_errors(errors)


def select_by_group_from_errors(errors: pd.DataFrame) -> dict[str, str]:
    if errors.empty:
        return {}
    score = errors.groupby(["commodity_group", "candidate"], as_index=False)["squared_error"].sum()
    return {g: str(part.sort_values("squared_error").iloc[0]["candidate"]) for g, part in score.groupby("commodity_group")}


def make_selector_prediction(
    history: pd.DataFrame,
    commodity_target: pd.DataFrame,
    target_year: int,
    policy: str,
    group_selected: dict[str, str] | None = None,
    commodity_selected: dict[str, str] | None = None,
) -> pd.DataFrame:
    stats = commodity_stat_candidates(history, commodity_target, target_year)
    candidate_cols = ["median3", "q55", "q60", "wmean", "lag3", "repair_recent"]
    if policy == "median3":
        stats["pred"] = stats["median3"]
    elif policy == "q55":
        stats["pred"] = stats["q55"]
    elif policy == "wmean":
        stats["pred"] = stats["wmean"]
    elif policy == "repair_recent":
        stats["pred"] = stats["repair_recent"]
    elif policy == "group_selector":
        selected = group_selected if group_selected is not None else select_by_group(history)
        stats["choice"] = stats["commodity_group"].map(selected).fillna("median3")
        vals = stats[candidate_cols].to_numpy(float)
        col_idx = pd.Index(candidate_cols).get_indexer(stats["choice"])
        stats["pred"] = vals[np.arange(len(stats)), col_idx]
    elif policy == "commodity_selector":
        selected = commodity_selected if commodity_selected is not None else select_by_commodity(history)
        stats["choice"] = stats["commodity"].map(selected).fillna("median3")
        vals = stats[candidate_cols].to_numpy(float)
        col_idx = pd.Index(candidate_cols).get_indexer(stats["choice"])
        stats["pred"] = vals[np.arange(len(stats)), col_idx]
    elif policy == "focus_conservative_selector":
        selected = commodity_selected if commodity_selected is not None else select_by_commodity(history)
        stats["choice"] = stats["commodity"].map(selected).fillna("median3")
        vals = stats[candidate_cols].to_numpy(float)
        col_idx = pd.Index(candidate_cols).get_indexer(stats["choice"])
        raw = vals[np.arange(len(stats)), col_idx]
        # Low-freedom shrink toward median avoids repeating the direct residual overfit pattern.
        stats["pred"] = 0.70 * stats["median3"] + 0.30 * raw
    else:
        raise KeyError(policy)
    stats["pred"] = stats["pred"].clip(lower=0.0)
    return stats[ENTITY + ["commodity_group", "pred"]]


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
    breakdowns = []
    leakage_rows = []
    policies = ["median3", "q55", "wmean", "group_selector", "focus_conservative_selector"]

    for split in SPLITS:
        raw = load_split(split)
        cases = [
            ("val", raw["train"], raw["val"], raw["val_commodity"]),
            ("test", pd.concat([raw["train"], raw["context"]], ignore_index=True), raw["test"], raw["test_commodity"]),
        ]
        for dataset, history, route_target, commodity_target in cases:
            target_year = int(route_target["year"].iloc[0])
            leakage_rows.append({"split": split, "dataset": dataset, "target_year": target_year, "max_feature_year": target_year - 3})
            preds = {}
            errors = backtest_errors(history)
            group_selected = select_by_group_from_errors(errors)
            commodity_selected = select_by_commodity_from_errors(errors)
            for policy in policies:
                pred = make_selector_prediction(history, commodity_target[ENTITY], target_year, policy, group_selected, commodity_selected)
                preds[policy] = pred
                add_metric_rows(metric_rows, policy, split, dataset, route_target, commodity_target, pred)
                if dataset == "val":
                    breakdowns.append(commodity_breakdown(split, dataset, policy, commodity_target, pred))

            # Fast screen: only scale the conservative selector and median mix to the current best route residual source.
            route_train = add_residual_target(train_focus_frame(history, state_year, national), "prior_shrink075")
            route_frame = focus_frame(history, route_target[ROUTE], target_year, state_year, national)
            route_raw = fit_models(route_train, route_frame)["hgb_focus_resid"]
            route_pred = route_prediction(route_frame, route_raw, route_frame["commodity_instability_gate"].to_numpy(float), 0.16)
            route_target_pred = route_pred_to_target(route_pred)
            for policy in ["median3", "focus_conservative_selector"]:
                scaled = scalar_normalize(preds[policy], route_target_pred, strength=1.0, cap=(0.85, 1.15))
                add_metric_rows(metric_rows, f"{policy}__route_focus_scaled", split, dataset, route_target, commodity_target, scaled)

    metric_df = pd.DataFrame(metric_rows)
    metric_df.to_csv(RESULT_ROOT / "split_metrics.csv", index=False)
    pd.DataFrame(leakage_rows).to_csv(RESULT_ROOT / "leakage_audit.csv", index=False)
    pd.concat(breakdowns, ignore_index=True).to_csv(RESULT_ROOT / "val_commodity_rmse_breakdown.csv", index=False)
    for dataset in ["val", "test"]:
        for level in ["route", "commodity"]:
            board = weighted_board(metric_df, dataset, level)
            board.to_csv(RESULT_ROOT / f"{dataset}_{level}_weighted_leaderboard.csv", index=False)
            print(f"\n{dataset} {level} leaderboard")
            print(board.head(40).to_string(index=False))


if __name__ == "__main__":
    run()
