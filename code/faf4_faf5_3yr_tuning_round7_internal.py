from __future__ import annotations

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLIT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_fixed_year_splits"
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round7_internal"
SPLITS = ["split_1", "split_2", "split_3"]
WEIGHTS = {"split_1": 0.2, "split_2": 0.3, "split_3": 0.5}
ROUTE = ["origin", "destination"]


COMMODITY_CLUSTERS = {
    "bulk": {
        "Gravel",
        "Nonmetal min. prods.",
        "Building stone",
        "Metallic ores",
        "Coal",
        "Waste/scrap",
        "Natural sands",
    },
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


def commodity_cluster(commodity: str) -> str:
    for cluster, members in COMMODITY_CLUSTERS.items():
        if commodity in members:
            return cluster
    return "other"


def load(split: str) -> dict[str, pd.DataFrame]:
    root = SPLIT_ROOT / split
    return {part: pd.read_csv(root / f"{part}.csv") for part in ["train", "context", "val", "test"]}


def metrics(y, pred) -> dict[str, float]:
    y = np.asarray(y, float)
    pred = np.maximum(np.asarray(pred, float), 0)
    den = np.sum(np.abs(y))
    return {
        "rmse": float(np.sqrt(np.mean((y - pred) ** 2))),
        "mae": float(mean_absolute_error(y, pred)),
        "wmape": float(np.sum(np.abs(y - pred)) / den) if den else np.nan,
        "r2": float(r2_score(y, pred)),
    }


def reduce(table: pd.DataFrame, method: str) -> pd.Series:
    if method == "last":
        return table.iloc[:, -1]
    if method == "avg2":
        return table.iloc[:, -2:].mean(axis=1)
    if method == "avg3":
        return table.mean(axis=1)
    if method == "median3":
        return table.median(axis=1)
    if method == "weighted631":
        if table.shape[1] < 3:
            return table.mean(axis=1)
        return 0.1 * table.iloc[:, 0] + 0.3 * table.iloc[:, 1] + 0.6 * table.iloc[:, 2]
    if method == "nz_median":
        arr = table.to_numpy(float)
        vals = [np.median(row[row > 0]) if np.any(row > 0) else 0.0 for row in arr]
        return pd.Series(vals, index=table.index)
    raise ValueError(method)


def bottom_up(history: pd.DataFrame, target: pd.DataFrame, level: str, method: str, post2017: bool = True) -> pd.DataFrame:
    ty = int(target["year"].iloc[0])
    years = [ty - 5, ty - 4, ty - 3]
    if post2017:
        years = [y for y in years if y >= 2017]
    hist = history.copy()
    if level == "cluster":
        hist["cluster"] = hist["commodity"].map(commodity_cluster)
        level_col = "cluster"
    else:
        level_col = level
    index = ROUTE if level_col == "route" else ROUTE + [level_col]
    tab = (
        hist.groupby(index + ["year"], as_index=False)["tons"]
        .sum()
        .pivot_table(index=index, columns="year", values="tons", fill_value=0, aggfunc="sum")
        .reindex(columns=years, fill_value=0)
    )
    pred_unit = reduce(tab, method)
    if level_col == "route":
        pred = pred_unit.reset_index(name="pred")
    else:
        pred = pred_unit.groupby(level=ROUTE).sum().reset_index(name="pred")
    out = target[ROUTE + ["tons"]].rename(columns={"tons": "target"}).merge(pred, on=ROUTE, how="left")
    out["pred"] = out["pred"].fillna(0)
    return out


def train_internal_samples(history: pd.DataFrame, level: str, method: str) -> pd.DataFrame:
    years = sorted(history["year"].astype(int).unique())
    frames = []
    for target_year in years:
        input_years = [target_year - 5, target_year - 4, target_year - 3]
        if not all(year in years for year in input_years):
            continue
        hist = history[history["year"].isin(input_years)]
        target = history[history["year"] == target_year].groupby(ROUTE, as_index=False)["tons"].sum()
        target["year"] = target_year
        frames.append(bottom_up(hist, target, level, method, post2017=False).assign(target_year=target_year))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def tune_segment_methods(train: pd.DataFrame, level: str, candidate_methods: list[str]) -> dict[str, str]:
    route_volume = train.groupby(ROUTE)["tons"].median().reset_index(name="route_median_volume")
    q80 = route_volume["route_median_volume"].quantile(0.80)
    q95 = route_volume["route_median_volume"].quantile(0.95)
    route_volume["segment"] = np.select(
        [route_volume["route_median_volume"] >= q95, route_volume["route_median_volume"] >= q80],
        ["top5", "top20"],
        default="rest",
    )
    best: dict[str, str] = {}
    for segment in ["top5", "top20", "rest"]:
        best_score = np.inf
        best_method = candidate_methods[0]
        seg_routes = route_volume.loc[route_volume["segment"] == segment, ROUTE]
        for method in candidate_methods:
            samples = train_internal_samples(train, level, method)
            if samples.empty:
                continue
            samples = samples.merge(route_volume[ROUTE + ["segment"]], on=ROUTE, how="left")
            part = samples[samples["segment"] == segment]
            if part.empty:
                continue
            score = metrics(part["target"], part["pred"])["rmse"]
            if score < best_score:
                best_score = score
                best_method = method
        best[segment] = best_method
    return best


def segmented_predict(history: pd.DataFrame, target: pd.DataFrame, level: str, method_by_segment: dict[str, str]) -> pd.DataFrame:
    route_volume = history.groupby(ROUTE)["tons"].median().reset_index(name="route_median_volume")
    q80 = route_volume["route_median_volume"].quantile(0.80)
    q95 = route_volume["route_median_volume"].quantile(0.95)
    route_volume["segment"] = np.select(
        [route_volume["route_median_volume"] >= q95, route_volume["route_median_volume"] >= q80],
        ["top5", "top20"],
        default="rest",
    )
    target_routes = target[ROUTE + ["tons"]].rename(columns={"tons": "target"}).merge(
        route_volume[ROUTE + ["segment"]], on=ROUTE, how="left"
    )
    target_routes["segment"] = target_routes["segment"].fillna("rest")

    pred_by_method = {
        method: bottom_up(history, target, level, method, post2017=True).rename(columns={"pred": f"pred_{method}"})
        for method in set(method_by_segment.values()) | {"median3"}
    }
    out = target_routes.copy()
    for method, pred in pred_by_method.items():
        out = out.merge(pred[ROUTE + [f"pred_{method}"]], on=ROUTE, how="left")

    out["pred"] = 0.0
    for segment, method in method_by_segment.items():
        mask = out["segment"] == segment
        out.loc[mask, "pred"] = out.loc[mask, f"pred_{method}"].fillna(out.loc[mask, "pred_median3"])
    out["pred"] = out["pred"].fillna(out["pred_median3"]).fillna(0.0)
    return out[ROUTE + ["target", "pred"]]


def tune_blend(val_predictions: dict[str, pd.DataFrame]) -> tuple[dict[str, float], float]:
    keys = list(val_predictions)
    base = val_predictions[keys[0]].sort_values(["split", "origin", "destination"])
    y = base["target"].to_numpy(float)
    split_vals = base["split"].to_numpy()
    pred_matrix = []
    for key in keys:
        pred_matrix.append(val_predictions[key].sort_values(["split", "origin", "destination"])["pred"].to_numpy(float))
    pred_matrix = np.vstack(pred_matrix)
    best_weights, best_score = None, np.inf
    grid = np.arange(0, 1.01, 0.1)
    for weights in product(grid, repeat=len(keys)):
        if abs(sum(weights) - 1.0) > 1e-9:
            continue
        pred = np.dot(np.array(weights), pred_matrix)
        score = 0.0
        for split in SPLITS:
            mask = split_vals == split
            score += WEIGHTS[split] * metrics(y[mask], pred[mask])["rmse"]
        if score < best_score:
            best_score = score
            best_weights = dict(zip(keys, map(float, weights)))
    assert best_weights is not None
    return best_weights, best_score


def leaderboard(df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    rows = []
    for exp, group in df[df["dataset"] == dataset].groupby("experiment"):
        if set(group["split"]) != set(SPLITS):
            continue
        row = {"experiment": exp, "dataset": dataset}
        for m in ["rmse", "mae", "wmape", "r2"]:
            row[f"weighted_{m}"] = float(sum(WEIGHTS[s] * v for s, v in zip(group["split"], group[m])))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("weighted_rmse").reset_index(drop=True)


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    methods = ["last", "avg2", "avg3", "median3", "weighted631", "nz_median"]
    levels = ["route", "commodity", "distance_band", "cluster"]
    rows = []
    val_predictions: dict[str, list[pd.DataFrame]] = {}
    test_predictions: dict[str, list[pd.DataFrame]] = {}

    for split in SPLITS:
        raw = load(split)
        test_history = pd.concat([raw["train"], raw["context"]], ignore_index=True)

        for level in levels:
            for method in methods:
                name = f"{level}_{method}_post2017"
                for dataset, history, target in [("val", raw["train"], raw["val"]), ("test", test_history, raw["test"])]:
                    pred = bottom_up(history, target, level, method, post2017=True)
                    rows.append({"experiment": name, "split": split, "dataset": dataset, **metrics(pred["target"], pred["pred"])})
                    if name in {"commodity_median3_post2017", "distance_band_median3_post2017", "route_avg3_post2017", "cluster_median3_post2017"}:
                        store = val_predictions if dataset == "val" else test_predictions
                        store.setdefault(name, []).append(pred.assign(split=split))

        for level in ["route", "commodity", "cluster"]:
            segment_methods = tune_segment_methods(raw["train"], level, methods)
            name = f"segmented_{level}_train_tuned"
            for dataset, history, target in [("val", raw["train"], raw["val"]), ("test", test_history, raw["test"])]:
                pred = segmented_predict(history, target, level, segment_methods)
                rows.append(
                    {
                        "experiment": name,
                        "split": split,
                        "dataset": dataset,
                        "segment_methods": ";".join(f"{k}:{v}" for k, v in sorted(segment_methods.items())),
                        **metrics(pred["target"], pred["pred"]),
                    }
                )

    metric_df = pd.DataFrame(rows)
    metric_df.to_csv(RESULT_ROOT / "split_metrics.csv", index=False)

    # Blend a few strong internal-only candidates using validation only.
    val_combined = {k: pd.concat(v, ignore_index=True) for k, v in val_predictions.items()}
    test_combined = {k: pd.concat(v, ignore_index=True) for k, v in test_predictions.items()}
    weights, val_score = tune_blend(val_combined)
    pd.DataFrame([{"candidate": k, "weight": v, "val_weighted_rmse": val_score} for k, v in weights.items()]).to_csv(
        RESULT_ROOT / "selected_blend_weights.csv", index=False
    )

    blend_rows = []
    for dataset, combined in [("val", val_combined), ("test", test_combined)]:
        base = next(iter(combined.values())).sort_values(["split", "origin", "destination"])
        y = base["target"].to_numpy(float)
        split_vals = base["split"].to_numpy()
        pred = np.zeros(len(base), dtype=float)
        for key, weight in weights.items():
            pred += weight * combined[key].sort_values(["split", "origin", "destination"])["pred"].to_numpy(float)
        for split in SPLITS:
            mask = split_vals == split
            blend_rows.append({"experiment": "val_selected_internal_blend", "split": split, "dataset": dataset, **metrics(y[mask], pred[mask])})
    blend_df = pd.DataFrame(blend_rows)
    metric_df = pd.concat([metric_df, blend_df], ignore_index=True)
    metric_df.to_csv(RESULT_ROOT / "split_metrics_with_blend.csv", index=False)

    for dataset in ["val", "test"]:
        board = leaderboard(metric_df, dataset)
        board.to_csv(RESULT_ROOT / f"{dataset}_weighted_leaderboard.csv", index=False)
        print(f"\n{dataset} top 30")
        print(board.head(30).to_string(index=False))
    print("\nSelected blend weights")
    print(pd.read_csv(RESULT_ROOT / "selected_blend_weights.csv").to_string(index=False))


if __name__ == "__main__":
    run()
