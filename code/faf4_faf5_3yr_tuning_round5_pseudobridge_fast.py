from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLIT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_fixed_year_splits"
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round5_pseudobridge_fast"
SPLITS = ["split_1", "split_2", "split_3"]
WEIGHTS = {"split_1": 0.2, "split_2": 0.3, "split_3": 0.5}
ROUTE = ["origin", "destination"]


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


def bridge_history(train: pd.DataFrame, history: pd.DataFrame, level: str, strength: float) -> pd.DataFrame:
    if strength == 0:
        return history.copy()
    cols = ROUTE if level == "route" else ROUTE + [level]
    pre = train[train["year"] < 2017].groupby(cols, as_index=False)["tons"].median().rename(columns={"tons": "pre_med"})
    post = train[train["year"] >= 2017].groupby(cols, as_index=False)["tons"].median().rename(columns={"tons": "post_med"})
    ratio = pre.merge(post, on=cols, how="inner")
    ratio["bridge_ratio"] = (ratio["post_med"] / ratio["pre_med"].replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)
    ratio["bridge_ratio"] = ratio["bridge_ratio"].fillna(1.0).clip(0.2, 5.0)
    out = history.merge(ratio[cols + ["bridge_ratio"]], on=cols, how="left")
    out["bridge_ratio"] = out["bridge_ratio"].fillna(1.0)
    mask = out["year"] < 2017
    out.loc[mask, "tons"] = out.loc[mask, "tons"] * (1 + strength * (out.loc[mask, "bridge_ratio"] - 1))
    return out.drop(columns=["bridge_ratio"])


def predict(history: pd.DataFrame, target: pd.DataFrame, level: str, method: str, post2017: bool) -> np.ndarray:
    ty = int(target["year"].iloc[0])
    years = [ty - 5, ty - 4, ty - 3]
    if post2017:
        years = [y for y in years if y >= 2017]
    index = ROUTE if level == "route" else ROUTE + [level]
    tab = (
        history.groupby(index + ["year"], as_index=False)["tons"]
        .sum()
        .pivot_table(index=index, columns="year", values="tons", fill_value=0, aggfunc="sum")
        .reindex(columns=years, fill_value=0)
    )
    if method == "median":
        pred_unit = tab.median(axis=1)
    elif method == "mean":
        pred_unit = tab.mean(axis=1)
    elif method == "avg2":
        pred_unit = tab.iloc[:, -2:].mean(axis=1)
    else:
        raise ValueError(method)
    if level == "route":
        pred = pred_unit.reset_index(name="pred")
    else:
        pred = pred_unit.groupby(level=ROUTE).sum().reset_index(name="pred")
    return target[ROUTE].merge(pred, on=ROUTE, how="left")["pred"].fillna(0).to_numpy(float)


def board(df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    rows = []
    for exp, group in df[df["dataset"] == dataset].groupby("experiment"):
        row = {"experiment": exp, "dataset": dataset}
        for m in ["rmse", "mae", "wmape", "r2"]:
            row[f"weighted_{m}"] = float(sum(WEIGHTS[s] * v for s, v in zip(group["split"], group[m])))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("weighted_rmse").reset_index(drop=True)


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    rows = []
    for split in SPLITS:
        raw = load(split)
        for level in ["route", "commodity", "distance_band"]:
            for strength in [0, 0.25, 0.5, 0.75, 1.0]:
                for method in ["median", "mean", "avg2"]:
                    for post2017 in [False, True]:
                        for dataset, history, target in [
                            ("val", raw["train"], raw["val"]),
                            ("test", pd.concat([raw["train"], raw["context"]], ignore_index=True), raw["test"]),
                        ]:
                            h = bridge_history(raw["train"], history, level, strength)
                            pred = predict(h, target, level, method, post2017)
                            exp = f"{level}_{method}_bridge{strength:g}_{'post2017' if post2017 else 'allhistory'}"
                            rows.append({"experiment": exp, "split": split, "dataset": dataset, **metrics(target["tons"], pred)})
    df = pd.DataFrame(rows)
    df.to_csv(RESULT_ROOT / "split_metrics.csv", index=False)
    for dataset in ["val", "test"]:
        b = board(df, dataset)
        b.to_csv(RESULT_ROOT / f"{dataset}_weighted_leaderboard.csv", index=False)
        print(f"\n{dataset}")
        print(b.head(25).to_string(index=False))


if __name__ == "__main__":
    run()
