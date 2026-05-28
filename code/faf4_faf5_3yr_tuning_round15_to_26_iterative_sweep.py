from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_log_error, r2_score


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLIT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_fixed_year_splits"
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round15_to_26_iterative_sweep"
SPLITS = ["split_1", "split_2", "split_3"]
WEIGHTS = {"split_1": 0.2, "split_2": 0.3, "split_3": 0.5}
ROUTE = ["origin", "destination"]


@dataclass(frozen=True)
class FormulaSpec:
    round_id: str
    name: str
    unit: tuple[str, ...]
    method: str
    history_policy: str = "allhistory"
    param: float | None = None


def load_split(split: str) -> dict[str, pd.DataFrame]:
    root = SPLIT_ROOT / split
    return {part: pd.read_csv(root / f"{part}.csv") for part in ["train", "context", "val", "test"]}


def metrics(y, pred) -> dict[str, float]:
    y = np.asarray(y, float)
    pred = np.maximum(np.nan_to_num(np.asarray(pred, float), nan=0.0, posinf=1e12, neginf=0.0), 0.0)
    den = np.sum(np.abs(y))
    return {
        "rmse": float(np.sqrt(np.mean((y - pred) ** 2))),
        "mae": float(mean_absolute_error(y, pred)),
        "wmape": float(np.sum(np.abs(y - pred)) / den) if den else np.nan,
        "rmsle": float(np.sqrt(mean_squared_log_error(np.maximum(y, 0.0), pred))),
        "r2": float(r2_score(y, pred)),
    }


def input_years(target_year: int, policy: str) -> list[int]:
    years = [target_year - 5, target_year - 4, target_year - 3]
    if policy == "post2017":
        return [y for y in years if y >= 2017]
    if policy == "faf5_recent_or_all":
        recent = [y for y in years if y >= 2017]
        return recent or years
    return years


def add_cluster(df: pd.DataFrame) -> pd.DataFrame:
    clusters = {
        "bulk": {"Gravel", "Nonmetal min. prods.", "Building stone", "Metallic ores", "Coal", "Waste/scrap", "Natural sands"},
        "fuel": {"Gasoline", "Fuel oils", "Natural gas/fossil", "Crude petroleum"},
        "ag_food": {
            "Cereal grains",
            "Other ag prods.",
            "Animal feed",
            "Meat/seafood",
            "Milled grain prods.",
            "Other foodstuffs",
            "Alcoholic beverages",
            "Tobacco prods.",
            "Live animals/fish",
        },
        "chemicals": {"Basic chemicals", "Chemical prods.", "Fertilizers", "Pharmaceuticals", "Plastics/rubber"},
        "manufactured": {
            "Articles base metal",
            "Base metals",
            "Machinery",
            "Electronics",
            "Motorized vehicles",
            "Transport equip.",
            "Precision instruments",
            "Furniture",
            "Textiles/leather",
            "Wood prods.",
            "Paper articles",
            "Printed prods.",
            "Misc. mfg. prods.",
        },
    }
    reverse = {commodity: cluster for cluster, commodities in clusters.items() for commodity in commodities}
    out = df.copy()
    out["cluster"] = out["commodity"].map(reverse).fillna("other")
    return out


def reduce_table(table: pd.DataFrame, method: str, param: float | None = None) -> pd.Series:
    arr = table.to_numpy(float)
    if method == "last":
        return table.iloc[:, -1].fillna(0.0)
    if method == "mean":
        return table.mean(axis=1, skipna=True).fillna(0.0)
    if method == "median":
        return table.median(axis=1, skipna=True).fillna(0.0)
    if method == "quantile":
        return table.quantile(float(param), axis=1, interpolation="linear").fillna(0.0)
    if method == "trimmed_mean":
        return pd.Series(np.nanmean(np.sort(arr, axis=1)[:, 1:-1] if arr.shape[1] > 2 else arr, axis=1), index=table.index).fillna(0.0)
    if method == "weighted":
        weights = np.asarray([0.1, 0.3, 0.6])[-table.shape[1] :]
        weights = weights / weights.sum()
        return pd.Series(np.nansum(arr * weights, axis=1), index=table.index).fillna(0.0)
    if method == "trend":
        first = table.iloc[:, 0].fillna(0.0)
        last = table.iloc[:, -1].fillna(0.0)
        slope = (last - first) / max(table.shape[1] - 1, 1)
        pred = last + 3.0 * slope
        anchor = table.median(axis=1, skipna=True).fillna(0.0)
        return pred.clip(lower=0.0, upper=np.maximum(anchor * 2.0, anchor + 1000.0))
    if method == "cagr":
        first = table.iloc[:, 0].fillna(0.0)
        last = table.iloc[:, -1].fillna(0.0)
        ratio = ((last + 1.0) / (first + 1.0)).clip(0.5, 2.0)
        pred = last * np.power(ratio, 3.0 / max(table.shape[1] - 1, 1))
        return pred.clip(lower=0.0)
    raise ValueError(method)


def formula_predict(history: pd.DataFrame, target: pd.DataFrame, target_year: int, spec: FormulaSpec) -> pd.DataFrame:
    years = input_years(target_year, spec.history_policy)
    hist = history[history["year"].isin(years)].copy()
    if "cluster" in spec.unit:
        hist = add_cluster(hist)
    table = (
        hist.groupby(list(spec.unit) + ["year"], as_index=False)["tons"]
        .sum()
        .pivot_table(index=list(spec.unit), columns="year", values="tons", aggfunc="sum")
        .reindex(columns=years)
    )
    if table.empty:
        pred = pd.DataFrame(columns=ROUTE + ["pred"])
    else:
        pred_unit = reduce_table(table, spec.method, spec.param)
        if tuple(spec.unit) == tuple(ROUTE):
            pred = pred_unit.reset_index(name="pred")
        else:
            pred = pred_unit.groupby(level=ROUTE).sum().reset_index(name="pred")
    out = target[ROUTE].merge(pred, on=ROUTE, how="left")
    out["pred"] = out["pred"].fillna(0.0)
    return out


def route_target(history: pd.DataFrame, target_year: int) -> pd.DataFrame:
    return history[history["year"] == target_year].groupby(ROUTE, as_index=False)["tons"].sum().rename(columns={"tons": "target"})


def correction_table(train: pd.DataFrame, base_spec: FormulaSpec, group_cols: list[str]) -> pd.DataFrame:
    years = sorted(train["year"].unique())
    rows = []
    for target_year in years:
        if target_year - 5 < min(years):
            continue
        target = route_target(train, int(target_year))
        history = train[train["year"] <= target_year - 3]
        base = formula_predict(history, target.rename(columns={"target": "tons"}), int(target_year), base_spec)
        merged = target.merge(base, on=ROUTE, how="left")
        merged["ratio"] = (merged["target"] + 1.0) / (merged["pred"] + 1.0)
        rows.append(merged)
    if not rows:
        return pd.DataFrame(columns=group_cols + ["corr_ratio"])
    all_rows = pd.concat(rows, ignore_index=True)
    all_rows["origin"] = all_rows["origin"].astype(str)
    all_rows["destination"] = all_rows["destination"].astype(str)
    corr = all_rows.groupby(group_cols)["ratio"].median().clip(0.75, 1.25).reset_index(name="corr_ratio")
    return corr


def apply_correction(base_pred: pd.DataFrame, corr: pd.DataFrame, group_cols: list[str], name: str) -> pd.DataFrame:
    out = base_pred.merge(corr, on=group_cols, how="left")
    out["pred"] = out["pred"] * out["corr_ratio"].fillna(1.0)
    out["experiment"] = name
    return out[ROUTE + ["pred", "experiment"]]


def blend_predictions(preds: dict[str, pd.DataFrame], target: pd.DataFrame, name: str, parts: list[tuple[str, float]]) -> pd.DataFrame:
    out = target[ROUTE].copy()
    total = np.zeros(len(out), dtype=float)
    for pred_name, weight in parts:
        aligned = out.merge(preds[pred_name][ROUTE + ["pred"]], on=ROUTE, how="left")["pred"].fillna(0.0).to_numpy(float)
        total += weight * aligned
    out["pred"] = np.maximum(total, 0.0)
    out["experiment"] = name
    return out


def build_specs() -> list[FormulaSpec]:
    route = tuple(ROUTE)
    commodity = tuple(ROUTE + ["commodity"])
    distance = tuple(ROUTE + ["distance_band"])
    commodity_distance = tuple(ROUTE + ["commodity", "distance_band"])
    cluster = tuple(ROUTE + ["cluster"])
    specs = [
        FormulaSpec("round15_quantile_robust", "commodity_q40_allhistory", commodity, "quantile", "allhistory", 0.40),
        FormulaSpec("round15_quantile_robust", "commodity_q45_allhistory", commodity, "quantile", "allhistory", 0.45),
        FormulaSpec("round15_quantile_robust", "commodity_median_allhistory_none", commodity, "median", "allhistory"),
        FormulaSpec("round15_quantile_robust", "commodity_q55_allhistory", commodity, "quantile", "allhistory", 0.55),
        FormulaSpec("round15_quantile_robust", "commodity_q60_allhistory", commodity, "quantile", "allhistory", 0.60),
        FormulaSpec("round16_weighted_recent", "commodity_weighted631_allhistory", commodity, "weighted", "allhistory"),
        FormulaSpec("round16_weighted_recent", "commodity_trimmed_mean_allhistory", commodity, "trimmed_mean", "allhistory"),
        FormulaSpec("round16_weighted_recent", "route_weighted631_allhistory", route, "weighted", "allhistory"),
        FormulaSpec("round17_trend_extrapolation", "commodity_trend_allhistory", commodity, "trend", "allhistory"),
        FormulaSpec("round17_trend_extrapolation", "route_trend_allhistory", route, "trend", "allhistory"),
        FormulaSpec("round17_trend_extrapolation", "cluster_trend_allhistory", cluster, "trend", "allhistory"),
        FormulaSpec("round18_cagr_extrapolation", "commodity_cagr_allhistory", commodity, "cagr", "allhistory"),
        FormulaSpec("round18_cagr_extrapolation", "route_cagr_allhistory", route, "cagr", "allhistory"),
        FormulaSpec("round18_cagr_extrapolation", "cluster_cagr_allhistory", cluster, "cagr", "allhistory"),
        FormulaSpec("round19_post2017_policy", "commodity_median_post2017", commodity, "median", "post2017"),
        FormulaSpec("round19_post2017_policy", "route_median_post2017", route, "median", "post2017"),
        FormulaSpec("round19_post2017_policy", "distance_median_post2017", distance, "median", "post2017"),
        FormulaSpec("round20_fine_units", "distance_median_allhistory", distance, "median", "faf5_recent_or_all"),
        FormulaSpec("round20_fine_units", "commodity_distance_median_allhistory", commodity_distance, "median", "faf5_recent_or_all"),
        FormulaSpec("round20_fine_units", "cluster_median_allhistory", cluster, "median", "allhistory"),
        FormulaSpec("round21_route_level", "route_last_allhistory", route, "last", "allhistory"),
        FormulaSpec("round21_route_level", "route_mean_allhistory", route, "mean", "allhistory"),
        FormulaSpec("round21_route_level", "route_median_allhistory", route, "median", "allhistory"),
    ]
    return specs


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    specs = build_specs()
    by_name = {spec.name: spec for spec in specs}
    base_spec = by_name["commodity_median_allhistory_none"]
    metric_rows = []
    pred_rows = []
    review_rows = []

    for split in SPLITS:
        raw = load_split(split)
        val_year = int(raw["val"]["year"].iloc[0])
        test_year = int(raw["test"]["year"].iloc[0])
        test_hist = pd.concat([raw["train"], raw["context"]], ignore_index=True)
        targets = {
            "val": raw["val"].rename(columns={"tons": "target"}),
            "test": raw["test"].rename(columns={"tons": "target"}),
        }
        histories = {"val": raw["train"], "test": test_hist}
        years = {"val": val_year, "test": test_year}

        corr_route = correction_table(raw["train"], base_spec, ROUTE)
        corr_origin = correction_table(raw["train"], base_spec, ["origin"])
        corr_dest = correction_table(raw["train"], base_spec, ["destination"])
        corr_intrastate = correction_table(raw["train"], base_spec, ["origin"]).rename(columns={"origin": "state", "corr_ratio": "intra_corr_ratio"})

        for dataset in ["val", "test"]:
            target = targets[dataset]
            preds = {}
            for spec in specs:
                pred = formula_predict(histories[dataset], target.rename(columns={"target": "tons"}), years[dataset], spec)
                pred["experiment"] = spec.name
                preds[spec.name] = pred
                merged = target.merge(pred, on=ROUTE, how="left")
                metric_rows.append(
                    {
                        "round": spec.round_id,
                        "experiment": spec.name,
                        "split": split,
                        "dataset": dataset,
                        **metrics(merged["target"], merged["pred"]),
                    }
                )
                if dataset == "test":
                    pred_rows.append(pred.assign(split=split, dataset=dataset))

            corrected = [
                ("round22_route_bias_correction", apply_correction(preds["commodity_median_allhistory_none"], corr_route, ROUTE, "commodity_median_route_bias")),
                (
                    "round23_origin_dest_bias_correction",
                    apply_correction(preds["commodity_median_allhistory_none"], corr_origin, ["origin"], "commodity_median_origin_bias"),
                ),
                (
                    "round23_origin_dest_bias_correction",
                    apply_correction(preds["commodity_median_allhistory_none"], corr_dest, ["destination"], "commodity_median_destination_bias"),
                ),
            ]
            intra = preds["commodity_median_allhistory_none"].copy()
            intra["state"] = intra["origin"]
            intra = intra.merge(corr_intrastate, on="state", how="left")
            mask = intra["origin"].eq(intra["destination"])
            intra.loc[mask, "pred"] = intra.loc[mask, "pred"] * intra.loc[mask, "intra_corr_ratio"].fillna(1.0)
            intra["experiment"] = "commodity_median_intrastate_bias"
            corrected.append(("round24_intrastate_bias_correction", intra[ROUTE + ["pred", "experiment"]]))

            for round_id, pred in corrected:
                merged = target.merge(pred, on=ROUTE, how="left")
                metric_rows.append(
                    {
                        "round": round_id,
                        "experiment": pred["experiment"].iloc[0],
                        "split": split,
                        "dataset": dataset,
                        **metrics(merged["target"], merged["pred"]),
                    }
                )

            blend_specs = [
                ("round25_fixed_blends", "blend_80commodity_20route_median", [("commodity_median_allhistory_none", 0.8), ("route_median_allhistory", 0.2)]),
                ("round25_fixed_blends", "blend_90commodity_10route_avg", [("commodity_median_allhistory_none", 0.9), ("route_mean_allhistory", 0.1)]),
                ("round25_fixed_blends", "blend_80commodity_20distance", [("commodity_median_allhistory_none", 0.8), ("distance_median_post2017", 0.2)]),
                ("round25_fixed_blends", "blend_70commodity_20cluster_10route", [("commodity_median_allhistory_none", 0.7), ("cluster_median_allhistory", 0.2), ("route_median_allhistory", 0.1)]),
                ("round26_trend_blends", "blend_85commodity_15commodity_trend", [("commodity_median_allhistory_none", 0.85), ("commodity_trend_allhistory", 0.15)]),
                ("round26_trend_blends", "blend_90commodity_10commodity_cagr", [("commodity_median_allhistory_none", 0.9), ("commodity_cagr_allhistory", 0.1)]),
            ]
            for alpha in [0.05, 0.10, 0.15, 0.20, 0.30, 0.40]:
                blend_specs.append(
                    (
                        "round27_cluster_blend_grid",
                        f"blend_{int((1-alpha)*100)}commodity_{int(alpha*100)}cluster",
                        [("commodity_median_allhistory_none", 1.0 - alpha), ("cluster_median_allhistory", alpha)],
                    )
                )
            for alpha in [0.025, 0.05, 0.075, 0.10, 0.15]:
                blend_specs.append(
                    (
                        "round28_route_blend_grid",
                        f"blend_{int((1-alpha)*1000)}commodity_{int(alpha*1000)}route_avg",
                        [("commodity_median_allhistory_none", 1.0 - alpha), ("route_mean_allhistory", alpha)],
                    )
                )
            for alpha in [0.10, 0.20, 0.30, 0.40, 0.50]:
                blend_specs.append(
                    (
                        "round29_quantile_blend_grid",
                        f"blend_{int((1-alpha)*100)}median_{int(alpha*100)}q55",
                        [("commodity_median_allhistory_none", 1.0 - alpha), ("commodity_q55_allhistory", alpha)],
                    )
                )
                blend_specs.append(
                    (
                        "round29_quantile_blend_grid",
                        f"blend_{int((1-alpha)*100)}median_{int(alpha*100)}q60",
                        [("commodity_median_allhistory_none", 1.0 - alpha), ("commodity_q60_allhistory", alpha)],
                    )
                )
            for round_id, name, parts in blend_specs:
                pred = blend_predictions(preds, target, name, parts)
                merged = target.merge(pred, on=ROUTE, how="left")
                metric_rows.append({"round": round_id, "experiment": name, "split": split, "dataset": dataset, **metrics(merged["target"], merged["pred"])})

    metric_df = pd.DataFrame(metric_rows)
    metric_df.to_csv(RESULT_ROOT / "split_metrics.csv", index=False)

    boards = []
    for dataset in ["val", "test"]:
        rows = []
        for (round_id, experiment), group in metric_df[metric_df["dataset"] == dataset].groupby(["round", "experiment"]):
            if set(group["split"]) != set(SPLITS):
                continue
            row = {"round": round_id, "experiment": experiment, "dataset": dataset}
            for metric in ["rmse", "mae", "wmape", "rmsle", "r2"]:
                row[f"weighted_{metric}"] = float(sum(WEIGHTS[s] * group.loc[group["split"] == s, metric].iloc[0] for s in SPLITS))
            rows.append(row)
        board = pd.DataFrame(rows).sort_values("weighted_rmse").reset_index(drop=True)
        board.to_csv(RESULT_ROOT / f"{dataset}_weighted_leaderboard.csv", index=False)
        boards.append(board)
        print(f"\n{dataset} weighted leaderboard")
        print(board.head(40).to_string(index=False))

    val_board = boards[0]
    baseline_rmse = float(val_board.loc[val_board["experiment"].eq("commodity_median_allhistory_none"), "weighted_rmse"].iloc[0])
    for round_id, group in val_board.groupby("round", sort=True):
        best = group.iloc[0]
        review_rows.append(
            {
                "round": round_id,
                "best_experiment": best["experiment"],
                "best_val_weighted_rmse": best["weighted_rmse"],
                "delta_vs_baseline": best["weighted_rmse"] - baseline_rmse,
                "decision": "keep_for_review" if best["weighted_rmse"] < baseline_rmse else "reject",
            }
        )
    pd.DataFrame(review_rows).to_csv(RESULT_ROOT / "round_review.csv", index=False)
    print("\nround review")
    print(pd.DataFrame(review_rows).to_string(index=False))


if __name__ == "__main__":
    run()
