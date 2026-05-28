from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from faf4_faf5_3yr_tuning_round14_external_residual import load_external_state_year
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
from faf4_faf5_3yr_tuning_round321_to_360_alternative_baselines import route_total_series


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLIT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_fixed_year_splits"
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round471_to_500_commodity_error_guided"
ENTITY = ROUTE + ["commodity"]


def load_split(split: str) -> dict[str, pd.DataFrame]:
    root = SPLIT_ROOT / split
    return {
        "train": pd.read_csv(root / "train.csv"),
        "context": pd.read_csv(root / "context.csv"),
        "val": pd.read_csv(root / "val.csv"),
        "test": pd.read_csv(root / "test.csv"),
        "val_commodity": pd.read_csv(root / "val_commodity.csv"),
        "test_commodity": pd.read_csv(root / "test_commodity.csv"),
    }


def commodity_median_base(history: pd.DataFrame, commodity_target: pd.DataFrame, target_year: int) -> pd.DataFrame:
    years = [target_year - 5, target_year - 4, target_year - 3]
    hist = (
        history[history["year"].isin(years)]
        .groupby(ENTITY + ["year"], as_index=False)["tons"]
        .sum()
        .pivot_table(index=ENTITY, columns="year", values="tons", aggfunc="sum")
        .reindex(columns=years)
    )
    base = commodity_target[ENTITY].drop_duplicates().merge(
        hist.median(axis=1, skipna=True).fillna(0.0).reset_index(name="median3"),
        on=ENTITY,
        how="left",
    )
    base["median3"] = base["median3"].fillna(0.0).clip(lower=0.0)
    return add_group(base)


def scale_commodity_to_group(commodity_pred: pd.DataFrame, group_target: pd.DataFrame) -> pd.DataFrame:
    out = commodity_pred.merge(group_target, on=ROUTE + ["commodity_group"], how="left")
    out["group_pred"] = out["group_pred"].fillna(0.0).clip(lower=0.0)
    out["current_group"] = out.groupby(ROUTE + ["commodity_group"])["pred"].transform("sum")
    ratio = (out["group_pred"] + 1.0) / (out["current_group"] + 1.0)
    out["pred"] = (out["pred"] * ratio).clip(lower=0.0)
    return out[ENTITY + ["commodity_group", "pred"]]


def route_blend_group_target(
    history: pd.DataFrame,
    route_target: pd.DataFrame,
    target_year: int,
    alpha: float,
    route_method: str,
) -> pd.DataFrame:
    base_group = group_base(history, route_target, target_year)
    route_pred = route_total_series(history, target_year, route_method)
    route_pred = route_target[ROUTE].merge(route_pred, on=ROUTE, how="left").fillna({"route_total_pred": 0.0})
    current = route_sum(base_group.rename(columns={"base_group_pred": "pred_group"})).rename(columns={"pred": "commodity_total"})
    route_pred = route_pred.merge(current, on=ROUTE, how="left").fillna({"commodity_total": 0.0})
    route_pred["route_total_pred"] = (1.0 - alpha) * route_pred["commodity_total"] + alpha * route_pred["route_total_pred"]
    out = base_group.merge(route_pred[ROUTE + ["route_total_pred"]], on=ROUTE, how="left")
    out["current_total"] = out.groupby(ROUTE)["base_group_pred"].transform("sum")
    ratio = (out["route_total_pred"] + 1.0) / (out["current_total"] + 1.0)
    out["group_pred"] = (out["base_group_pred"] * ratio).clip(lower=0.0)
    return out[ROUTE + ["commodity_group", "group_pred"]]


def prior_group_target(
    history: pd.DataFrame,
    route_target: pd.DataFrame,
    target_year: int,
    base_group_target: pd.DataFrame,
    beta_scale: float = 0.75,
) -> pd.DataFrame:
    state_year, national = load_external_state_year()
    factors = add_expanded_factors(factor_frame(route_target, target_year, state_year, national), target_year)
    base_for_prior = base_group_target.rename(columns={"group_pred": "base_group_pred"})
    rules = top5_motor_rules(beta_scale, 0.25 * beta_scale, 0.25 * beta_scale)
    return apply_rule_combo(base_for_prior, factors, rules).rename(columns={"pred_group": "group_pred"})[
        ROUTE + ["commodity_group", "group_pred"]
    ]


def make_prediction(
    history: pd.DataFrame,
    route_target: pd.DataFrame,
    commodity_target: pd.DataFrame,
    policy: str,
) -> pd.DataFrame:
    target_year = int(route_target["year"].iloc[0])
    commodity = commodity_median_base(history, commodity_target, target_year).rename(columns={"median3": "pred"})
    if policy == "commodity_median3":
        return commodity[ENTITY + ["commodity_group", "pred"]]

    if policy == "commodity_route_blend20_avg3":
        group_target = route_blend_group_target(history, route_target, target_year, 0.20, "avg3")
        return scale_commodity_to_group(commodity, group_target)

    if policy == "commodity_route_blend20_avg3_prior075":
        group_target = route_blend_group_target(history, route_target, target_year, 0.20, "avg3")
        group_target = prior_group_target(history, route_target, target_year, group_target, 0.75)
        return scale_commodity_to_group(commodity, group_target)

    if policy == "commodity_route_blend10_wmean_prior075":
        group_target = route_blend_group_target(history, route_target, target_year, 0.10, "wmean")
        group_target = prior_group_target(history, route_target, target_year, group_target, 0.75)
        return scale_commodity_to_group(commodity, group_target)

    if policy == "commodity_group_alpha_prior075":
        group_parts = []
        alpha_by_group = {
            "ag_food": 0.10,
            "bulk": 0.20,
            "chemicals": 0.10,
            "fuel": 0.00,
            "manufactured": 0.20,
            "other": 0.10,
        }
        for alpha in sorted(set(alpha_by_group.values())):
            part = route_blend_group_target(history, route_target, target_year, alpha, "avg3")
            part = part[part["commodity_group"].isin([g for g, a in alpha_by_group.items() if a == alpha])]
            group_parts.append(part)
        group_target = pd.concat(group_parts, ignore_index=True)
        group_target = prior_group_target(history, route_target, target_year, group_target, 0.75)
        return scale_commodity_to_group(commodity, group_target)

    raise KeyError(policy)


def add_metric_rows(
    rows: list[dict[str, object]],
    experiment: str,
    split: str,
    dataset: str,
    route_target: pd.DataFrame,
    commodity_target: pd.DataFrame,
    pred: pd.DataFrame,
) -> None:
    comm = commodity_target.merge(pred, on=ENTITY, how="left")
    comm["pred"] = comm["pred"].fillna(0.0)
    rows.append({"experiment": experiment, "split": split, "dataset": dataset, "level": "commodity", **metrics(comm["tons"], comm["pred"])})
    route_pred = route_sum(pred.rename(columns={"pred": "pred_group"})).rename(columns={"pred": "pred"})
    route = route_target.rename(columns={"tons": "target"}).merge(route_pred, on=ROUTE, how="left")
    route["pred"] = route["pred"].fillna(0.0)
    rows.append({"experiment": experiment, "split": split, "dataset": dataset, "level": "route", **metrics(route["target"], route["pred"])})


def diagnostics(split: str, dataset: str, route_target: pd.DataFrame, commodity_target: pd.DataFrame, pred: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    comm = add_group(commodity_target.merge(pred[ENTITY + ["pred"]], on=ENTITY, how="left").fillna({"pred": 0.0}))
    comm["error"] = comm["tons"] - comm["pred"]
    comm["abs_error"] = comm["error"].abs()
    by_comm = (
        comm.groupby(["commodity_group", "commodity"], as_index=False)
        .agg(actual=("tons", "sum"), pred=("pred", "sum"), sse=("error", lambda s: float(np.sum(np.square(s)))), mae=("abs_error", "mean"), n=("tons", "size"))
    )
    by_comm["rmse"] = np.sqrt(by_comm["sse"] / by_comm["n"].clip(lower=1))
    by_comm["wmape"] = (by_comm["actual"] - by_comm["pred"]).abs() / by_comm["actual"].replace(0.0, np.nan)
    by_comm["split"] = split
    by_comm["dataset"] = dataset

    route_pred = route_sum(pred.rename(columns={"pred": "pred_group"})).rename(columns={"pred": "pred"})
    route = route_target.rename(columns={"tons": "actual"}).merge(route_pred, on=ROUTE, how="left").fillna({"pred": 0.0})
    route["error"] = route["actual"] - route["pred"]
    route["abs_error"] = route["error"].abs()
    route["sq_error"] = np.square(route["error"])
    route["split"] = split
    route["dataset"] = dataset
    return by_comm, route.sort_values("sq_error", ascending=False)


def weighted_level_board(metric_df: pd.DataFrame, dataset: str, level: str) -> pd.DataFrame:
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


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    policies = [
        "commodity_median3",
        "commodity_route_blend20_avg3",
        "commodity_route_blend20_avg3_prior075",
        "commodity_route_blend10_wmean_prior075",
        "commodity_group_alpha_prior075",
    ]
    metric_rows: list[dict[str, object]] = []
    leakage_rows: list[dict[str, object]] = []
    diagnostic_comm = []
    diagnostic_route = []

    for split in SPLITS:
        raw = load_split(split)
        cases = [
            ("val", raw["train"], raw["val"], raw["val_commodity"]),
            ("test", pd.concat([raw["train"], raw["context"]], ignore_index=True), raw["test"], raw["test_commodity"]),
        ]
        for dataset, history, route_target, commodity_target in cases:
            target_year = int(route_target["year"].iloc[0])
            leakage_rows.append({"split": split, "dataset": dataset, "target_year": target_year, "max_feature_year": target_year - 3})
            for policy in policies:
                pred = make_prediction(history, route_target, commodity_target, policy)
                add_metric_rows(metric_rows, policy, split, dataset, route_target, commodity_target, pred)
                if policy == "commodity_median3":
                    by_comm, by_route = diagnostics(split, dataset, route_target, commodity_target, pred)
                    diagnostic_comm.append(by_comm)
                    diagnostic_route.append(by_route.head(25))

    metric_df = pd.DataFrame(metric_rows)
    metric_df.to_csv(RESULT_ROOT / "split_metrics.csv", index=False)
    pd.DataFrame(leakage_rows).to_csv(RESULT_ROOT / "leakage_audit.csv", index=False)
    pd.concat(diagnostic_comm, ignore_index=True).to_csv(RESULT_ROOT / "commodity_median3_error_by_commodity.csv", index=False)
    pd.concat(diagnostic_route, ignore_index=True).to_csv(RESULT_ROOT / "commodity_median3_top_route_errors.csv", index=False)

    for dataset in ["val", "test"]:
        for level in ["route", "commodity"]:
            board = weighted_level_board(metric_df, dataset, level)
            board.to_csv(RESULT_ROOT / f"{dataset}_{level}_weighted_leaderboard.csv", index=False)
            print(f"\n{dataset} {level} leaderboard")
            print(board.to_string(index=False))


if __name__ == "__main__":
    run()
