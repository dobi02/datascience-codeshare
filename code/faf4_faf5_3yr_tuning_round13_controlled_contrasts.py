from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLIT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_fixed_year_splits"
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round13_controlled_contrasts"
SPLITS = ["split_1", "split_2", "split_3"]
WEIGHTS = {"split_1": 0.2, "split_2": 0.3, "split_3": 0.5}
ROUTE = ["origin", "destination"]


@dataclass(frozen=True)
class Experiment:
    name: str
    unit: tuple[str, ...]
    statistic: str
    history_policy: str
    cleaning: str


def load(split: str) -> dict[str, pd.DataFrame]:
    root = SPLIT_ROOT / split
    return {part: pd.read_csv(root / f"{part}.csv") for part in ["train", "context", "val", "test"]}


def metrics(y, pred) -> dict[str, float]:
    y = np.asarray(y, float)
    pred = np.maximum(np.nan_to_num(np.asarray(pred, float), nan=0.0, posinf=1e9, neginf=0.0), 0.0)
    den = np.sum(np.abs(y))
    return {
        "rmse": float(np.sqrt(np.mean((y - pred) ** 2))),
        "mae": float(mean_absolute_error(y, pred)),
        "wmape": float(np.sum(np.abs(y - pred)) / den) if den else np.nan,
        "r2": float(r2_score(y, pred)),
    }


def weighted_leaderboard(metric_df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    rows = []
    for exp, group in metric_df[metric_df["dataset"] == dataset].groupby("experiment"):
        if set(group["split"]) != set(SPLITS):
            continue
        row = {"experiment": exp, "dataset": dataset}
        for col in ["unit", "statistic", "history_policy", "cleaning"]:
            row[col] = group[col].iloc[0]
        for metric in ["rmse", "mae", "wmape", "r2"]:
            row[f"weighted_{metric}"] = float(
                sum(WEIGHTS[s] * group.loc[group["split"] == s, metric].iloc[0] for s in SPLITS)
            )
        rows.append(row)
    return pd.DataFrame(rows).sort_values("weighted_rmse").reset_index(drop=True)


def input_years(target_year: int, policy: str) -> list[int]:
    years = [target_year - 5, target_year - 4, target_year - 3]
    if policy == "post2017":
        return [year for year in years if year >= 2017]
    if policy == "allhistory":
        return years
    raise ValueError(f"Unknown history policy: {policy}")


def clean_history(history: pd.DataFrame, unit: list[str], cleaning: str) -> pd.DataFrame:
    if cleaning == "none":
        return history.copy()
    if cleaning != "yoy_drop_0_33_3":
        raise ValueError(f"Unknown cleaning: {cleaning}")

    cleaned = history.copy()
    unit_year = (
        cleaned.groupby(unit + ["year"], as_index=False)["tons"]
        .sum(min_count=1)
        .sort_values(unit + ["year"])
    )
    unit_year["prev"] = unit_year.groupby(unit)["tons"].shift(1)
    ratio = unit_year["tons"] / unit_year["prev"]
    shock = unit_year["year"].ge(2017) & unit_year["prev"].gt(0) & ((ratio < 0.33) | (ratio > 3.0))
    flags = unit_year.loc[shock, unit + ["year"]].assign(drop_yoy_shock=True)
    if flags.empty:
        return cleaned

    cleaned = cleaned.merge(flags, on=unit + ["year"], how="left")
    drop_mask = cleaned["drop_yoy_shock"].eq(True)
    cleaned.loc[drop_mask, "tons"] = np.nan
    return cleaned.drop(columns=["drop_yoy_shock"])


def predict(history: pd.DataFrame, target: pd.DataFrame, target_year: int, exp: Experiment) -> pd.DataFrame:
    unit = list(exp.unit)
    years = input_years(target_year, exp.history_policy)
    hist = clean_history(history, unit, exp.cleaning)
    hist = hist[hist["year"].isin(years)]

    table = (
        hist.groupby(unit + ["year"], as_index=False)["tons"]
        .sum(min_count=1)
        .pivot_table(index=unit, columns="year", values="tons", aggfunc="sum")
        .reindex(columns=years)
    )
    if table.empty:
        pred = pd.DataFrame(columns=ROUTE + ["pred"])
    else:
        if exp.statistic == "median":
            pred_unit = table.median(axis=1, skipna=True).fillna(0.0)
        elif exp.statistic == "mean":
            pred_unit = table.mean(axis=1, skipna=True).fillna(0.0)
        elif exp.statistic == "last":
            pred_unit = table.iloc[:, -1].fillna(0.0)
        else:
            raise ValueError(f"Unknown statistic: {exp.statistic}")
        pred = pred_unit.groupby(level=ROUTE).sum().reset_index(name="pred")

    out = target[ROUTE + ["tons"]].rename(columns={"tons": "target"}).merge(pred, on=ROUTE, how="left")
    out["pred"] = out["pred"].fillna(0.0)
    return out


def build_experiments() -> list[Experiment]:
    route = tuple(ROUTE)
    commodity = tuple(ROUTE + ["commodity"])
    distance = tuple(ROUTE + ["distance_band"])
    return [
        Experiment("route_last_allhistory_none", route, "last", "allhistory", "none"),
        Experiment("route_mean_allhistory_none", route, "mean", "allhistory", "none"),
        Experiment("route_median_allhistory_none", route, "median", "allhistory", "none"),
        Experiment("route_median_post2017_none", route, "median", "post2017", "none"),
        Experiment("commodity_mean_post2017_none", commodity, "mean", "post2017", "none"),
        Experiment("commodity_median_allhistory_none", commodity, "median", "allhistory", "none"),
        Experiment("commodity_median_post2017_none", commodity, "median", "post2017", "none"),
        Experiment("commodity_median_post2017_yoy_drop_0_33_3", commodity, "median", "post2017", "yoy_drop_0_33_3"),
        Experiment("distance_median_post2017_none", distance, "median", "post2017", "none"),
        Experiment("distance_median_post2017_yoy_drop_0_33_3", distance, "median", "post2017", "yoy_drop_0_33_3"),
    ]


def contrast_rows(board: pd.DataFrame, dataset: str) -> list[dict[str, object]]:
    by_name = board.set_index("experiment")
    pairs = [
        ("route_last_allhistory_none", "route_mean_allhistory_none", "route smoothing: last -> mean"),
        ("route_mean_allhistory_none", "route_median_allhistory_none", "route smoothing: mean -> median"),
        ("route_median_allhistory_none", "route_median_post2017_none", "history policy: allhistory -> post2017 on route median"),
        ("route_median_post2017_none", "commodity_median_post2017_none", "unit: route -> commodity with median/post2017 fixed"),
        ("commodity_mean_post2017_none", "commodity_median_post2017_none", "statistic: mean -> median with commodity/post2017 fixed"),
        ("commodity_median_allhistory_none", "commodity_median_post2017_none", "history policy: allhistory -> post2017 on commodity median"),
        (
            "commodity_median_post2017_none",
            "commodity_median_post2017_yoy_drop_0_33_3",
            "cleaning: none -> yoy_drop on commodity median/post2017",
        ),
        ("commodity_median_post2017_none", "distance_median_post2017_none", "unit: commodity -> distance with median/post2017 fixed"),
        (
            "distance_median_post2017_none",
            "distance_median_post2017_yoy_drop_0_33_3",
            "cleaning: none -> yoy_drop on distance median/post2017",
        ),
    ]
    rows = []
    for base, variant, contrast in pairs:
        if base not in by_name.index or variant not in by_name.index:
            continue
        base_rmse = float(by_name.loc[base, "weighted_rmse"])
        variant_rmse = float(by_name.loc[variant, "weighted_rmse"])
        rows.append(
            {
                "dataset": dataset,
                "contrast": contrast,
                "base": base,
                "variant": variant,
                "base_weighted_rmse": base_rmse,
                "variant_weighted_rmse": variant_rmse,
                "delta_rmse_variant_minus_base": variant_rmse - base_rmse,
                "relative_delta_pct": ((variant_rmse - base_rmse) / base_rmse * 100.0) if base_rmse else np.nan,
            }
        )
    return rows


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    experiments = build_experiments()
    metric_rows = []

    for split in SPLITS:
        raw = load(split)
        val_year = int(raw["val"]["year"].iloc[0])
        test_year = int(raw["test"]["year"].iloc[0])
        test_hist = pd.concat([raw["train"], raw["context"]], ignore_index=True)

        for exp in experiments:
            for dataset, history, target, target_year in [
                ("val", raw["train"], raw["val"], val_year),
                ("test", test_hist, raw["test"], test_year),
            ]:
                pred = predict(history, target, target_year, exp)
                metric_rows.append(
                    {
                        "experiment": exp.name,
                        "unit": "+".join(exp.unit),
                        "statistic": exp.statistic,
                        "history_policy": exp.history_policy,
                        "cleaning": exp.cleaning,
                        "split": split,
                        "dataset": dataset,
                        **metrics(pred["target"], pred["pred"]),
                    }
                )

    metric_df = pd.DataFrame(metric_rows)
    metric_df.to_csv(RESULT_ROOT / "split_metrics.csv", index=False)

    all_contrasts = []
    for dataset in ["val", "test"]:
        board = weighted_leaderboard(metric_df, dataset)
        board.to_csv(RESULT_ROOT / f"{dataset}_weighted_leaderboard.csv", index=False)
        all_contrasts.extend(contrast_rows(board, dataset))
        print(f"\n{dataset} weighted leaderboard")
        print(board.to_string(index=False))

    contrasts = pd.DataFrame(all_contrasts)
    contrasts.to_csv(RESULT_ROOT / "controlled_contrasts.csv", index=False)
    print("\ncontrolled contrasts")
    print(contrasts.to_string(index=False))


if __name__ == "__main__":
    run()
