from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from faf4_faf5_3yr_tuning_round41_to_55_external_rule_priors import ROUTE, SPLITS, WEIGHTS, add_group, metrics, route_sum
from faf4_faf5_3yr_tuning_round471_to_500_commodity_error_guided import (
    ENTITY,
    commodity_median_base,
    load_split,
    prior_group_target,
    route_blend_group_target,
    scale_commodity_to_group,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round501_to_540_top_commodity_shock_models"

FOCUS_COMMODITIES = {
    "Natural sands",
    "Gravel",
    "Cereal grains",
    "Logs",
    "Fuel oils",
    "Gasoline",
    "Coal",
}

STAT_MODELS = ["median3", "wmean3", "avg3", "lag1", "q40", "q60", "q75"]


def _window_years(target_year: int) -> list[int]:
    return [target_year - 5, target_year - 4, target_year - 3]


def stat_prediction(history: pd.DataFrame, target_entities: pd.DataFrame, target_year: int) -> pd.DataFrame:
    years = _window_years(target_year)
    table = (
        history[history["year"].isin(years)]
        .groupby(ENTITY + ["year"], as_index=False)["tons"]
        .sum()
        .pivot_table(index=ENTITY, columns="year", values="tons", aggfunc="sum")
        .reindex(columns=years)
    )
    out = target_entities[ENTITY].drop_duplicates().merge(table.reset_index(), on=ENTITY, how="left")
    cols = years
    out["median3"] = out[cols].median(axis=1, skipna=True).fillna(0.0)
    out["avg3"] = out[cols].mean(axis=1, skipna=True).fillna(0.0)
    out["lag1"] = out[target_year - 3].fillna(0.0)
    valid_weight = out[cols].notna().mul([0.20, 0.30, 0.50], axis=1).sum(axis=1).replace(0.0, np.nan)
    out["wmean3"] = out[cols].fillna(0.0).mul([0.20, 0.30, 0.50], axis=1).sum(axis=1) / valid_weight
    out["wmean3"] = out["wmean3"].fillna(0.0)
    out["q40"] = out[cols].quantile(0.40, axis=1, interpolation="linear").fillna(0.0)
    out["q60"] = out[cols].quantile(0.60, axis=1, interpolation="linear").fillna(0.0)
    out["q75"] = out[cols].quantile(0.75, axis=1, interpolation="linear").fillna(0.0)
    for col in STAT_MODELS:
        out[col] = out[col].clip(lower=0.0)
    out = add_group(out)
    return out[ENTITY + ["commodity_group"] + STAT_MODELS]


def commodity_actual(history: pd.DataFrame, target_year: int) -> pd.DataFrame:
    return history[history["year"].eq(target_year)].groupby(ENTITY, as_index=False)["tons"].sum()


def select_focus_models(history: pd.DataFrame) -> pd.DataFrame:
    rows = []
    min_year = int(history["year"].min())
    max_year = int(history["year"].max())
    for target_year in range(min_year + 5, max_year + 1):
        actual = commodity_actual(history, target_year)
        actual = actual[actual["commodity"].isin(FOCUS_COMMODITIES)]
        if actual.empty:
            continue
        pred = stat_prediction(history, actual[ENTITY], target_year).merge(actual, on=ENTITY, how="left")
        for commodity, part in pred.groupby("commodity"):
            y = part["tons"].to_numpy(float)
            for model in STAT_MODELS:
                p = part[model].to_numpy(float)
                rows.append(
                    {
                        "commodity": commodity,
                        "model": model,
                        "sse": float(np.sum(np.square(y - p))),
                        "n": len(part),
                        "actual_sum": float(np.sum(y)),
                    }
                )
    if not rows:
        return pd.DataFrame({"commodity": list(FOCUS_COMMODITIES), "selected_model": "median3", "selected_rmse": np.nan, "median_rmse": np.nan})

    scores = pd.DataFrame(rows).groupby(["commodity", "model"], as_index=False).agg(
        sse=("sse", "sum"),
        n=("n", "sum"),
        actual_sum=("actual_sum", "sum"),
    )
    scores["rmse"] = np.sqrt(scores["sse"] / scores["n"].clip(lower=1))
    median = scores[scores["model"].eq("median3")][["commodity", "rmse"]].rename(columns={"rmse": "median_rmse"})
    best = scores.sort_values("rmse").groupby("commodity", as_index=False).first()
    best = best.merge(median, on="commodity", how="left")
    best["relative_gain"] = (best["median_rmse"] - best["rmse"]) / best["median_rmse"].replace(0.0, np.nan)

    # Conservative guard: only override median when backtest support is broad and gain is material.
    best["selected_model"] = np.where((best["n"] >= 500) & (best["relative_gain"] >= 0.03), best["model"], "median3")
    return best.rename(columns={"rmse": "selected_rmse"})[
        ["commodity", "selected_model", "selected_rmse", "median_rmse", "relative_gain", "n", "actual_sum"]
    ]


def make_focus_prediction(
    history: pd.DataFrame,
    commodity_target: pd.DataFrame,
    target_year: int,
    selected: pd.DataFrame,
    shrink: float = 1.0,
) -> pd.DataFrame:
    stat = stat_prediction(history, commodity_target[ENTITY], target_year)
    mapping = dict(zip(selected["commodity"], selected["selected_model"]))
    pred = stat[ENTITY + ["commodity_group"]].copy()
    values = []
    for _, row in stat.iterrows():
        model = mapping.get(row["commodity"], "median3") if row["commodity"] in FOCUS_COMMODITIES else "median3"
        chosen = float(row[model])
        median = float(row["median3"])
        values.append(median + shrink * (chosen - median))
    pred["pred"] = np.maximum(np.nan_to_num(values, nan=0.0, posinf=1e12, neginf=0.0), 0.0)
    return pred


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
    selection_rows = []
    leakage_rows = []

    for split in SPLITS:
        raw = load_split(split)
        cases = [
            ("val", raw["train"], raw["val"], raw["val_commodity"]),
            ("test", pd.concat([raw["train"], raw["context"]], ignore_index=True), raw["test"], raw["test_commodity"]),
        ]
        for dataset, history, route_target, commodity_target in cases:
            target_year = int(route_target["year"].iloc[0])
            selected = select_focus_models(history)
            selected["split"] = split
            selected["dataset"] = dataset
            selection_rows.append(selected)

            leakage_rows.append({"split": split, "dataset": dataset, "target_year": target_year, "max_feature_year": target_year - 3})

            median_pred = commodity_median_base(history, commodity_target, target_year).rename(columns={"median3": "pred"})
            add_metric_rows(metric_rows, "commodity_median3", split, dataset, route_target, commodity_target, median_pred)

            focus_pred = make_focus_prediction(history, commodity_target, target_year, selected)
            add_metric_rows(metric_rows, "top_commodity_backtest_stat", split, dataset, route_target, commodity_target, focus_pred)

            for shrink in [0.10, 0.25, 0.50]:
                shrunk_pred = make_focus_prediction(history, commodity_target, target_year, selected, shrink=shrink)
                label = f"top_commodity_backtest_stat_shrink{shrink:.2f}"
                add_metric_rows(metric_rows, label, split, dataset, route_target, commodity_target, shrunk_pred)

            group_target = route_blend_group_target(history, route_target, target_year, 0.20, "avg3")
            scaled = scale_commodity_to_group(focus_pred, group_target)
            add_metric_rows(metric_rows, "top_commodity_stat__route_blend20_avg3", split, dataset, route_target, commodity_target, scaled)

            group_target_prior = prior_group_target(history, route_target, target_year, group_target, 0.75)
            scaled_prior = scale_commodity_to_group(focus_pred, group_target_prior)
            add_metric_rows(metric_rows, "top_commodity_stat__route_blend20_avg3_prior075", split, dataset, route_target, commodity_target, scaled_prior)

            for shrink in [0.10, 0.25]:
                shrunk_pred = make_focus_prediction(history, commodity_target, target_year, selected, shrink=shrink)
                scaled_prior = scale_commodity_to_group(shrunk_pred, group_target_prior)
                add_metric_rows(
                    metric_rows,
                    f"top_commodity_shrink{shrink:.2f}__route_blend20_avg3_prior075",
                    split,
                    dataset,
                    route_target,
                    commodity_target,
                    scaled_prior,
                )

    metric_df = pd.DataFrame(metric_rows)
    metric_df.to_csv(RESULT_ROOT / "split_metrics.csv", index=False)
    pd.concat(selection_rows, ignore_index=True).to_csv(RESULT_ROOT / "focus_commodity_model_selection.csv", index=False)
    pd.DataFrame(leakage_rows).to_csv(RESULT_ROOT / "leakage_audit.csv", index=False)

    for dataset in ["val", "test"]:
        for level in ["route", "commodity"]:
            board = weighted_board(metric_df, dataset, level)
            board.to_csv(RESULT_ROOT / f"{dataset}_{level}_weighted_leaderboard.csv", index=False)
            print(f"\n{dataset} {level} leaderboard")
            print(board.to_string(index=False))


if __name__ == "__main__":
    run()
