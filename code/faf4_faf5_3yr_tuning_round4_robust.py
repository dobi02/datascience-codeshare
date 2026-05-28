from __future__ import annotations

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLIT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_fixed_year_splits"
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round4_robust"
SPLITS = ["split_1", "split_2", "split_3"]
WEIGHTS = {"split_1": 0.2, "split_2": 0.3, "split_3": 0.5}
ROUTE = ["origin", "destination"]
EPS = 1e-3


def load(split: str) -> dict[str, pd.DataFrame]:
    split_dir = SPLIT_ROOT / split
    return {part: pd.read_csv(split_dir / f"{part}.csv") for part in ["train", "context", "val", "test"]}


def clean(df: pd.DataFrame, policy: str, caps: dict[str, float] | None = None) -> pd.DataFrame:
    out = df.copy()
    if policy in {"logical", "logical_cap"}:
        bad = ((out["tons"] <= 0) & (out["value"] > 0)) | ((out["value"] <= 0) & (out["tons"] > 0))
        unit = out["value"] / out["tons"].replace(0, np.nan)
        out = out.loc[~(bad | (unit > 10000))].copy()
    if policy == "logical_cap":
        if caps is None:
            caps = {
                "tons": float(out["tons"].quantile(0.999)),
                "value": float(out["value"].quantile(0.999)),
                "tmiles": float(out["tmiles"].quantile(0.999)),
            }
        for col, cap in caps.items():
            out[col] = out[col].clip(lower=0.0, upper=cap)
    return out


def fit_caps(train: pd.DataFrame, policy: str) -> dict[str, float] | None:
    if policy != "logical_cap":
        return None
    base = clean(train, "logical")
    return {
        "tons": float(base["tons"].quantile(0.999)),
        "value": float(base["value"].quantile(0.999)),
        "tmiles": float(base["tmiles"].quantile(0.999)),
    }


def metrics(y, pred) -> dict[str, float]:
    y = np.asarray(y, dtype=float)
    pred = np.maximum(np.asarray(pred, dtype=float), 0.0)
    den = np.sum(np.abs(y))
    return {
        "rmse": float(np.sqrt(np.mean((y - pred) ** 2))),
        "mae": float(mean_absolute_error(y, pred)),
        "wmape": float(np.sum(np.abs(y - pred)) / den) if den else np.nan,
        "r2": float(r2_score(y, pred)),
    }


def route_wide(history: pd.DataFrame) -> pd.DataFrame:
    return history.groupby(ROUTE + ["year"], as_index=False)["tons"].sum().pivot_table(
        index=ROUTE, columns="year", values="tons", fill_value=0.0, aggfunc="sum"
    )


def route_samples(history: pd.DataFrame, target: pd.DataFrame) -> pd.DataFrame:
    wide = route_wide(history)
    wide.columns = [int(c) for c in wide.columns]
    rows = []
    for ty in sorted(target["year"].astype(int).unique()):
        yrs = [ty - 5, ty - 4, ty - 3]
        s = wide.reindex(columns=yrs, fill_value=0.0).reset_index().rename(
            columns={yrs[0]: "lag3", yrs[1]: "lag2", yrs[2]: "lag1"}
        )
        s["avg2"] = s[["lag2", "lag1"]].mean(axis=1)
        s["avg3"] = s[["lag3", "lag2", "lag1"]].mean(axis=1)
        s["median3"] = s[["lag3", "lag2", "lag1"]].median(axis=1)
        t = target.loc[target["year"].astype(int) == ty, ROUTE + ["tons"]].rename(columns={"tons": "target"})
        rows.append(t.merge(s, on=ROUTE, how="left").fillna(0.0))
    return pd.concat(rows, ignore_index=True)


def robust_aggregate(values: pd.DataFrame, method: str) -> pd.Series:
    if method == "avg2":
        return values.iloc[:, 1:].mean(axis=1)
    if method == "avg3":
        return values.mean(axis=1)
    if method == "median3":
        return values.median(axis=1)
    if method == "nz_median":
        arr = values.to_numpy(float)
        out = []
        for row in arr:
            positive = row[row > 0]
            out.append(float(np.median(positive)) if len(positive) else 0.0)
        return pd.Series(out, index=values.index)
    if method == "shock_clip_mean":
        med = values.median(axis=1)
        lo = med * 0.2
        hi = med * 5.0
        clipped = values.clip(lower=lo, upper=hi, axis=0)
        return clipped.mean(axis=1)
    if method == "shock_clip_median":
        med = values.median(axis=1)
        lo = med * 0.2
        hi = med * 5.0
        clipped = values.clip(lower=lo, upper=hi, axis=0)
        return clipped.median(axis=1)
    if method == "ewma":
        return 0.5714285714 * values.iloc[:, 2] + 0.2857142857 * values.iloc[:, 1] + 0.1428571429 * values.iloc[:, 0]
    raise ValueError(method)


def bottom_up(history: pd.DataFrame, target: pd.DataFrame, level: str, method: str) -> np.ndarray:
    ty = int(target["year"].iloc[0])
    years = [ty - 5, ty - 4, ty - 3]
    detail = (
        history.groupby(ROUTE + [level, "year"], as_index=False)["tons"]
        .sum()
        .pivot_table(index=ROUTE + [level], columns="year", values="tons", fill_value=0.0, aggfunc="sum")
        .reindex(columns=years, fill_value=0.0)
    )
    pred_detail = robust_aggregate(detail, method)
    pred_route = pred_detail.groupby(level=ROUTE).sum().reset_index(name="pred")
    return target[ROUTE].merge(pred_route, on=ROUTE, how="left")["pred"].fillna(0.0).to_numpy(float)


def route_method(samples: pd.DataFrame, method: str) -> np.ndarray:
    if method == "lag1":
        return samples["lag1"].to_numpy(float)
    return robust_aggregate(samples[["lag3", "lag2", "lag1"]], method).to_numpy(float)


def leaderboard(df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    rows = []
    for exp, group in df[df["dataset"] == dataset].groupby("experiment"):
        row = {"experiment": exp, "dataset": dataset}
        for metric in ["rmse", "mae", "wmape", "r2"]:
            row[f"weighted_{metric}"] = float(sum(WEIGHTS[s] * v for s, v in zip(group["split"], group[metric])))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("weighted_rmse").reset_index(drop=True)


def tune_val_blends(preds: pd.DataFrame) -> tuple[tuple[float, float, float], pd.DataFrame]:
    methods = ["route_median3", "bottomup_commodity_median3", "bottomup_distance_band_median3"]
    rows = []
    best = None
    for weights in product(np.arange(0, 1.01, 0.05), repeat=3):
        if abs(sum(weights) - 1.0) > 1e-9:
            continue
        total = None
        for w, method in zip(weights, methods):
            part = preds[preds["method"] == method].sort_values(["split", "origin", "destination"])["pred"].to_numpy()
            total = w * part if total is None else total + w * part
        y = preds[preds["method"] == methods[0]].sort_values(["split", "origin", "destination"])["target"].to_numpy()
        split_vals = preds[preds["method"] == methods[0]].sort_values(["split", "origin", "destination"])["split"].to_numpy()
        metric_rows = []
        start = 0
        for split in SPLITS:
            n = int((split_vals == split).sum())
            metric_rows.append({"split": split, **metrics(y[start : start + n], total[start : start + n])})
            start += n
        score = sum(WEIGHTS[row["split"]] * row["rmse"] for row in metric_rows)
        rows.append({"w_route": weights[0], "w_comm": weights[1], "w_dist": weights[2], "weighted_rmse": score})
        if best is None or score < best[0]:
            best = (score, weights)
    grid = pd.DataFrame(rows).sort_values("weighted_rmse")
    assert best is not None
    return best[1], grid


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    rows = []
    val_pred_rows = []
    test_pred_store = {}
    methods = ["avg2", "avg3", "median3", "nz_median", "shock_clip_mean", "shock_clip_median", "ewma"]
    policies = ["none", "logical", "logical_cap"]

    for split in SPLITS:
        raw = load_split = load(split)
        for policy in policies:
            caps = fit_caps(raw["train"], policy)
            train = clean(raw["train"], policy, caps)
            context = clean(raw["context"], policy, caps)
            test_hist = pd.concat([train, context], ignore_index=True)
            val_samples = route_samples(train, raw["val"])
            test_samples = route_samples(test_hist, raw["test"])

            for method in ["lag1"] + methods:
                name = f"{policy}_route_{method}"
                for dataset, samples in [("val", val_samples), ("test", test_samples)]:
                    pred = route_method(samples, method)
                    rows.append({"experiment": name, "split": split, "dataset": dataset, **metrics(samples["target"], pred)})
                    if policy == "none" and dataset == "val" and method == "median3":
                        val_pred_rows.append(samples[ROUTE + ["target"]].assign(split=split, method="route_median3", pred=pred))
                    if policy == "none" and dataset == "test" and method == "median3":
                        test_pred_store.setdefault("route_median3", []).append(
                            samples[ROUTE + ["target"]].assign(split=split, pred=pred)
                        )

            for level in ["commodity", "distance_band"]:
                for method in methods:
                    name = f"{policy}_bottomup_{level}_{method}"
                    for dataset, target, hist in [("val", raw["val"], train), ("test", raw["test"], test_hist)]:
                        pred = bottom_up(hist, target, level, method)
                        rows.append({"experiment": name, "split": split, "dataset": dataset, **metrics(target["tons"], pred)})
                        key = f"bottomup_{level}_{method}"
                        if policy == "none" and dataset == "val" and key in {
                            "bottomup_commodity_median3",
                            "bottomup_distance_band_median3",
                        }:
                            val_pred_rows.append(target[ROUTE + ["tons"]].rename(columns={"tons": "target"}).assign(split=split, method=key, pred=pred))
                        if policy == "none" and dataset == "test" and key in {
                            "bottomup_commodity_median3",
                            "bottomup_distance_band_median3",
                        }:
                            test_pred_store.setdefault(key, []).append(
                                target[ROUTE + ["tons"]].rename(columns={"tons": "target"}).assign(split=split, pred=pred)
                            )

    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(RESULT_ROOT / "split_metrics.csv", index=False)
    for dataset in ["val", "test"]:
        board = leaderboard(metrics_df, dataset)
        board.to_csv(RESULT_ROOT / f"{dataset}_weighted_leaderboard.csv", index=False)
        print(f"\n{dataset} top 25")
        print(board.head(25).to_string(index=False))

    val_preds = pd.concat(val_pred_rows, ignore_index=True)
    weights, grid = tune_val_blends(val_preds)
    grid.to_csv(RESULT_ROOT / "val_blend_grid.csv", index=False)
    pd.DataFrame([{"w_route": weights[0], "w_comm": weights[1], "w_dist": weights[2]}]).to_csv(
        RESULT_ROOT / "selected_val_blend_weights.csv", index=False
    )

    blend_rows = []
    for split in SPLITS:
        parts = []
        for key in ["route_median3", "bottomup_commodity_median3", "bottomup_distance_band_median3"]:
            df = pd.concat(test_pred_store[key], ignore_index=True)
            df = df[df["split"] == split].sort_values(ROUTE)
            parts.append(df)
        y = parts[0]["target"].to_numpy(float)
        pred = weights[0] * parts[0]["pred"].to_numpy(float) + weights[1] * parts[1]["pred"].to_numpy(float) + weights[2] * parts[2]["pred"].to_numpy(float)
        blend_rows.append({"experiment": "val_selected_blend_route_comm_dist_median3", "split": split, "dataset": "test", **metrics(y, pred)})
    blend = pd.DataFrame(blend_rows)
    blend.to_csv(RESULT_ROOT / "val_selected_blend_test_metrics.csv", index=False)
    print("\nval-selected blend weights", weights)
    print(blend.to_string(index=False))
    print("weighted blend test rmse", sum(WEIGHTS[r["split"]] * r["rmse"] for _, r in blend.iterrows()))


if __name__ == "__main__":
    run()
