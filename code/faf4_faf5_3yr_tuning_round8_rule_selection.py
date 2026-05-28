from __future__ import annotations

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLIT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_fixed_year_splits"
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round8_rule_selection"
SPLITS = ["split_1", "split_2", "split_3"]
WEIGHTS = {"split_1": 0.2, "split_2": 0.3, "split_3": 0.5}
ROUTE = ["origin", "destination"]


CLUSTERS = {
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


def cluster_for(commodity: str) -> str:
    for cluster, values in CLUSTERS.items():
        if commodity in values:
            return cluster
    return "other"


def load(split: str) -> dict[str, pd.DataFrame]:
    root = SPLIT_ROOT / split
    return {part: pd.read_csv(root / f"{part}.csv") for part in ["train", "context", "val", "test"]}


def metrics(y, p) -> dict[str, float]:
    y = np.asarray(y, float)
    p = np.maximum(np.asarray(p, float), 0.0)
    den = np.sum(np.abs(y))
    return {
        "rmse": float(np.sqrt(np.mean((y - p) ** 2))),
        "mae": float(mean_absolute_error(y, p)),
        "wmape": float(np.sum(np.abs(y - p)) / den) if den else np.nan,
        "r2": float(r2_score(y, p)),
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
        return pd.Series([np.median(row[row > 0]) if np.any(row > 0) else 0.0 for row in arr], index=table.index)
    raise ValueError(method)


def predict(history: pd.DataFrame, target: pd.DataFrame, level: str, method: str, post2017: bool = True) -> pd.DataFrame:
    ty = int(target["year"].iloc[0])
    years = [ty - 5, ty - 4, ty - 3]
    if post2017:
        years = [year for year in years if year >= 2017]
    hist = history.copy()
    if level == "cluster":
        hist["cluster"] = hist["commodity"].map(cluster_for)
        index = ROUTE + ["cluster"]
    elif level == "route":
        index = ROUTE
    else:
        index = ROUTE + [level]
    table = (
        hist.groupby(index + ["year"], as_index=False)["tons"]
        .sum()
        .pivot_table(index=index, columns="year", values="tons", fill_value=0, aggfunc="sum")
        .reindex(columns=years, fill_value=0)
    )
    pred_unit = reduce(table, method)
    if level == "route":
        pred = pred_unit.reset_index(name="pred")
    else:
        pred = pred_unit.groupby(level=ROUTE).sum().reset_index(name="pred")
    out = target[ROUTE + ["tons"]].rename(columns={"tons": "target"}).merge(pred, on=ROUTE, how="left")
    out["pred"] = out["pred"].fillna(0.0)
    return out


def route_volume(history: pd.DataFrame) -> pd.DataFrame:
    rv = history.groupby(ROUTE, as_index=False)["tons"].median().rename(columns={"tons": "hist_median"})
    q = rv["hist_median"].quantile([0.50, 0.80, 0.95, 0.99])
    rv["bucket"] = np.select(
        [
            rv["hist_median"] >= q.loc[0.99],
            rv["hist_median"] >= q.loc[0.95],
            rv["hist_median"] >= q.loc[0.80],
            rv["hist_median"] >= q.loc[0.50],
        ],
        ["top1", "top5", "top20", "mid"],
        default="low",
    )
    return rv


def weighted_rmse_from_split_rows(rows: list[dict]) -> float:
    return float(sum(WEIGHTS[row["split"]] * row["rmse"] for row in rows))


def score_prediction_frames(frames: list[pd.DataFrame]) -> list[dict]:
    rows = []
    for split, frame in zip(SPLITS, frames):
        rows.append({"split": split, **metrics(frame["target"], frame["pred"])})
    return rows


def choose_bucket_rules(val_candidates: dict[str, list[pd.DataFrame]], val_histories: dict[str, pd.DataFrame]) -> dict[str, str]:
    buckets = ["top1", "top5", "top20", "mid", "low"]
    rules = {}
    for bucket in buckets:
        best_name, best_score = None, np.inf
        for name, frames in val_candidates.items():
            rows = []
            for split, frame in zip(SPLITS, frames):
                rv = route_volume(val_histories[split])
                part = frame.merge(rv[ROUTE + ["bucket"]], on=ROUTE, how="left")
                part = part[part["bucket"] == bucket]
                if part.empty:
                    continue
                rows.append({"split": split, **metrics(part["target"], part["pred"])})
            if len(rows) != len(SPLITS):
                continue
            score = weighted_rmse_from_split_rows(rows)
            if score < best_score:
                best_name, best_score = name, score
        rules[bucket] = best_name or "commodity_median3"
    return rules


def apply_bucket_rules(candidates: dict[str, list[pd.DataFrame]], histories: dict[str, pd.DataFrame], rules: dict[str, str]) -> list[pd.DataFrame]:
    out_frames = []
    for idx, split in enumerate(SPLITS):
        rv = route_volume(histories[split])
        base = next(iter(candidates.values()))[idx][ROUTE + ["target"]].merge(rv[ROUTE + ["bucket"]], on=ROUTE, how="left")
        base["bucket"] = base["bucket"].fillna("low")
        base["pred"] = np.nan
        for bucket, candidate_name in rules.items():
            pred = candidates[candidate_name][idx][ROUTE + ["pred"]].rename(columns={"pred": "candidate_pred"})
            merged = base[ROUTE + ["bucket"]].merge(pred, on=ROUTE, how="left")
            mask = base["bucket"] == bucket
            base.loc[mask, "pred"] = merged.loc[mask, "candidate_pred"].to_numpy()
        fallback = candidates["commodity_median3"][idx][ROUTE + ["pred"]].rename(columns={"pred": "fallback"})
        base = base.merge(fallback, on=ROUTE, how="left")
        base["pred"] = base["pred"].fillna(base["fallback"]).fillna(0.0)
        out_frames.append(base[ROUTE + ["target", "pred"]])
    return out_frames


def constrained_blend(candidates: dict[str, list[pd.DataFrame]], max_weight: float = 0.7) -> tuple[dict[str, float], float]:
    names = list(candidates)
    val_base = candidates[names[0]]
    pred_matrix = []
    y_parts = []
    split_parts = []
    for idx, split in enumerate(SPLITS):
        sorted_base = val_base[idx].sort_values(ROUTE)
        y_parts.append(sorted_base["target"].to_numpy(float))
        split_parts.extend([split] * len(sorted_base))
    y = np.concatenate(y_parts)
    split_arr = np.array(split_parts)
    for name in names:
        pred_matrix.append(np.concatenate([frame.sort_values(ROUTE)["pred"].to_numpy(float) for frame in candidates[name]]))
    pred_matrix = np.vstack(pred_matrix)
    best_weights, best_score = None, np.inf
    grid = np.arange(0, max_weight + 0.001, 0.1)
    for weights in product(grid, repeat=len(names)):
        if abs(sum(weights) - 1.0) > 1e-9:
            continue
        pred = np.dot(np.asarray(weights), pred_matrix)
        rows = []
        for split in SPLITS:
            mask = split_arr == split
            rows.append({"split": split, **metrics(y[mask], pred[mask])})
        score = weighted_rmse_from_split_rows(rows)
        if score < best_score:
            best_score = score
            best_weights = dict(zip(names, map(float, weights)))
    assert best_weights is not None
    return best_weights, best_score


def apply_blend(candidates: dict[str, list[pd.DataFrame]], weights: dict[str, float]) -> list[pd.DataFrame]:
    frames = []
    for idx in range(len(SPLITS)):
        base = next(iter(candidates.values()))[idx].sort_values(ROUTE)[ROUTE + ["target"]].copy()
        pred = np.zeros(len(base), dtype=float)
        for name, weight in weights.items():
            pred += weight * candidates[name][idx].sort_values(ROUTE)["pred"].to_numpy(float)
        base["pred"] = pred
        frames.append(base)
    return frames


def top_error_report(val_candidates: dict[str, list[pd.DataFrame]]) -> pd.DataFrame:
    frames = []
    for split, frame in zip(SPLITS, val_candidates["commodity_median3"]):
        tmp = frame.copy()
        tmp["split"] = split
        tmp["abs_error"] = (tmp["target"] - tmp["pred"]).abs()
        tmp["squared_error"] = (tmp["target"] - tmp["pred"]) ** 2
        frames.append(tmp)
    out = pd.concat(frames, ignore_index=True).sort_values("squared_error", ascending=False)
    return out


def leaderboard(metric_df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    rows = []
    for exp, group in metric_df[metric_df["dataset"] == dataset].groupby("experiment"):
        if set(group["split"]) != set(SPLITS):
            continue
        row = {"experiment": exp, "dataset": dataset}
        for m in ["rmse", "mae", "wmape", "r2"]:
            row[f"weighted_{m}"] = float(sum(WEIGHTS[s] * v for s, v in zip(group["split"], group[m])))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("weighted_rmse").reset_index(drop=True)


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    methods = {
        "route_avg3": ("route", "avg3"),
        "route_median3": ("route", "median3"),
        "commodity_avg3": ("commodity", "avg3"),
        "commodity_median3": ("commodity", "median3"),
        "commodity_nz_median": ("commodity", "nz_median"),
        "distance_median3": ("distance_band", "median3"),
        "cluster_median3": ("cluster", "median3"),
        "cluster_nz_median": ("cluster", "nz_median"),
        "weighted_recent": ("route", "weighted631"),
    }
    val_candidates = {name: [] for name in methods}
    test_candidates = {name: [] for name in methods}
    val_histories = {}
    test_histories = {}
    metric_rows = []

    for split in SPLITS:
        raw = load(split)
        val_histories[split] = raw["train"]
        test_histories[split] = pd.concat([raw["train"], raw["context"]], ignore_index=True)
        for name, (level, method) in methods.items():
            val_pred = predict(raw["train"], raw["val"], level, method, post2017=True)
            test_pred = predict(test_histories[split], raw["test"], level, method, post2017=True)
            val_candidates[name].append(val_pred)
            test_candidates[name].append(test_pred)
            metric_rows.append({"experiment": name, "split": split, "dataset": "val", **metrics(val_pred["target"], val_pred["pred"])})
            metric_rows.append({"experiment": name, "split": split, "dataset": "test", **metrics(test_pred["target"], test_pred["pred"])})

    top_error_report(val_candidates).head(100).to_csv(RESULT_ROOT / "top_validation_errors_commodity_median3.csv", index=False)

    bucket_rules = choose_bucket_rules(val_candidates, val_histories)
    pd.DataFrame([{"bucket": k, "rule": v} for k, v in bucket_rules.items()]).to_csv(RESULT_ROOT / "selected_bucket_rules.csv", index=False)
    for dataset, candidates, histories in [("val", val_candidates, val_histories), ("test", test_candidates, test_histories)]:
        frames = apply_bucket_rules(candidates, histories, bucket_rules)
        for split, frame in zip(SPLITS, frames):
            metric_rows.append({"experiment": "val_selected_volume_bucket_rules", "split": split, "dataset": dataset, **metrics(frame["target"], frame["pred"])})

    blend_pool = {
        name: val_candidates[name]
        for name in ["commodity_median3", "cluster_median3", "route_avg3", "distance_median3"]
    }
    blend_weights, blend_score = constrained_blend(blend_pool, max_weight=0.7)
    pd.DataFrame([{"candidate": k, "weight": v, "val_weighted_rmse": blend_score} for k, v in blend_weights.items()]).to_csv(
        RESULT_ROOT / "selected_constrained_blend_weights.csv", index=False
    )
    for dataset, candidates in [("val", val_candidates), ("test", test_candidates)]:
        frames = apply_blend({name: candidates[name] for name in blend_weights}, blend_weights)
        for split, frame in zip(SPLITS, frames):
            metric_rows.append({"experiment": "val_selected_constrained_blend", "split": split, "dataset": dataset, **metrics(frame["target"], frame["pred"])})

    metric_df = pd.DataFrame(metric_rows)
    metric_df.to_csv(RESULT_ROOT / "split_metrics.csv", index=False)
    for dataset in ["val", "test"]:
        board = leaderboard(metric_df, dataset)
        board.to_csv(RESULT_ROOT / f"{dataset}_weighted_leaderboard.csv", index=False)
        print(f"\n{dataset} top 30")
        print(board.head(30).to_string(index=False))
    print("\nSelected bucket rules")
    print(pd.read_csv(RESULT_ROOT / "selected_bucket_rules.csv").to_string(index=False))
    print("\nSelected blend weights")
    print(pd.read_csv(RESULT_ROOT / "selected_constrained_blend_weights.csv").to_string(index=False))


if __name__ == "__main__":
    run()
