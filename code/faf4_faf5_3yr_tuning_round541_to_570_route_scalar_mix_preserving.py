from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from faf4_faf5_3yr_tuning_round41_to_55_external_rule_priors import ROUTE, SPLITS, WEIGHTS, metrics, route_sum
from faf4_faf5_3yr_tuning_round471_to_500_commodity_error_guided import (
    ENTITY,
    commodity_median_base,
    load_split,
    prior_group_target,
    route_blend_group_target,
    scale_commodity_to_group,
)
from faf4_faf5_3yr_tuning_round501_to_540_top_commodity_shock_models import make_focus_prediction, select_focus_models


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round541_to_570_route_scalar_mix_preserving"


def route_scalar_target(group_target: pd.DataFrame) -> pd.DataFrame:
    return group_target.groupby(ROUTE, as_index=False)["group_pred"].sum().rename(columns={"group_pred": "route_target_pred"})


def scale_commodity_to_route(commodity_pred: pd.DataFrame, route_target: pd.DataFrame) -> pd.DataFrame:
    out = commodity_pred.merge(route_target, on=ROUTE, how="left")
    out["route_target_pred"] = out["route_target_pred"].fillna(0.0).clip(lower=0.0)
    out["current_route"] = out.groupby(ROUTE)["pred"].transform("sum")
    ratio = (out["route_target_pred"] + 1.0) / (out["current_route"] + 1.0)
    out["pred"] = (out["pred"] * ratio).clip(lower=0.0)
    return out[ENTITY + ["commodity_group", "pred"]]


def group_alpha_prior_target(history: pd.DataFrame, route_target: pd.DataFrame, target_year: int) -> pd.DataFrame:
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
        keep = [group for group, group_alpha in alpha_by_group.items() if group_alpha == alpha]
        group_parts.append(part[part["commodity_group"].isin(keep)])
    group_target = pd.concat(group_parts, ignore_index=True)
    return prior_group_target(history, route_target, target_year, group_target, 0.75)


def add_metric_rows(rows, experiment, split, dataset, route_target, commodity_target, pred) -> None:
    comm = commodity_target.merge(pred[ENTITY + ["pred"]], on=ENTITY, how="left").fillna({"pred": 0.0})
    rows.append({"experiment": experiment, "split": split, "dataset": dataset, "level": "commodity", **metrics(comm["tons"], comm["pred"])})
    route_pred = route_sum(pred.rename(columns={"pred": "pred_group"})).rename(columns={"pred": "pred"})
    route = route_target.rename(columns={"tons": "target"}).merge(route_pred, on=ROUTE, how="left").fillna({"pred": 0.0})
    rows.append({"experiment": experiment, "split": split, "dataset": dataset, "level": "route", **metrics(route["target"], route["pred"])})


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


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    metric_rows = []
    leakage_rows = []
    selection_rows = []

    for split in SPLITS:
        raw = load_split(split)
        cases = [
            ("val", raw["train"], raw["val"], raw["val_commodity"]),
            ("test", pd.concat([raw["train"], raw["context"]], ignore_index=True), raw["test"], raw["test_commodity"]),
        ]
        for dataset, history, route_target, commodity_target in cases:
            target_year = int(route_target["year"].iloc[0])
            leakage_rows.append({"split": split, "dataset": dataset, "target_year": target_year, "max_feature_year": target_year - 3})

            selected = select_focus_models(history)
            selected["split"] = split
            selected["dataset"] = dataset
            selection_rows.append(selected)

            median_pred = commodity_median_base(history, commodity_target, target_year).rename(columns={"median3": "pred"})
            median_pred = median_pred[ENTITY + ["commodity_group", "pred"]]
            shrink010 = make_focus_prediction(history, commodity_target, target_year, selected, shrink=0.10)
            shrink025 = make_focus_prediction(history, commodity_target, target_year, selected, shrink=0.25)

            add_metric_rows(metric_rows, "commodity_median3", split, dataset, route_target, commodity_target, median_pred)
            add_metric_rows(metric_rows, "top_commodity_shrink0.10", split, dataset, route_target, commodity_target, shrink010)
            add_metric_rows(metric_rows, "top_commodity_shrink0.25", split, dataset, route_target, commodity_target, shrink025)

            group_blend = route_blend_group_target(history, route_target, target_year, 0.20, "avg3")
            group_prior = prior_group_target(history, route_target, target_year, group_blend, 0.75)
            group_wmean_prior = prior_group_target(
                history,
                route_target,
                target_year,
                route_blend_group_target(history, route_target, target_year, 0.10, "wmean"),
                0.75,
            )
            group_alpha_prior = group_alpha_prior_target(history, route_target, target_year)
            route_blend = route_scalar_target(group_blend)
            route_prior = route_scalar_target(group_prior)
            route_wmean_prior = route_scalar_target(group_wmean_prior)
            route_alpha_prior = route_scalar_target(group_alpha_prior)

            for base_name, base_pred in [
                ("median3", median_pred),
                ("top_shrink0.10", shrink010),
                ("top_shrink0.25", shrink025),
            ]:
                scalar_blend = scale_commodity_to_route(base_pred, route_blend)
                add_metric_rows(
                    metric_rows,
                    f"{base_name}__route_scalar_blend20_avg3",
                    split,
                    dataset,
                    route_target,
                    commodity_target,
                    scalar_blend,
                )
                scalar_prior = scale_commodity_to_route(base_pred, route_prior)
                add_metric_rows(
                    metric_rows,
                    f"{base_name}__route_scalar_blend20_avg3_prior075",
                    split,
                    dataset,
                    route_target,
                    commodity_target,
                    scalar_prior,
                )
                scalar_wmean_prior = scale_commodity_to_route(base_pred, route_wmean_prior)
                add_metric_rows(
                    metric_rows,
                    f"{base_name}__route_scalar_blend10_wmean_prior075",
                    split,
                    dataset,
                    route_target,
                    commodity_target,
                    scalar_wmean_prior,
                )
                scalar_alpha_prior = scale_commodity_to_route(base_pred, route_alpha_prior)
                add_metric_rows(
                    metric_rows,
                    f"{base_name}__route_scalar_group_alpha_prior075",
                    split,
                    dataset,
                    route_target,
                    commodity_target,
                    scalar_alpha_prior,
                )

            group_scaled_prior = scale_commodity_to_group(median_pred, group_prior)
            add_metric_rows(
                metric_rows,
                "median3__group_scale_blend20_avg3_prior075",
                split,
                dataset,
                route_target,
                commodity_target,
                group_scaled_prior,
            )

    metric_df = pd.DataFrame(metric_rows)
    metric_df.to_csv(RESULT_ROOT / "split_metrics.csv", index=False)
    pd.DataFrame(leakage_rows).to_csv(RESULT_ROOT / "leakage_audit.csv", index=False)
    pd.concat(selection_rows, ignore_index=True).to_csv(RESULT_ROOT / "focus_commodity_model_selection.csv", index=False)

    for dataset in ["val", "test"]:
        for level in ["route", "commodity"]:
            board = weighted_board(metric_df, dataset, level)
            board.to_csv(RESULT_ROOT / f"{dataset}_{level}_weighted_leaderboard.csv", index=False)
            print(f"\n{dataset} {level} leaderboard")
            print(board.to_string(index=False))


if __name__ == "__main__":
    run()
