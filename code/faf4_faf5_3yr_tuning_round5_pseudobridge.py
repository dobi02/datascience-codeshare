from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLIT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_fixed_year_splits"
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round5_pseudobridge"
SPLITS = ["split_1", "split_2", "split_3"]
WEIGHTS = {"split_1": 0.2, "split_2": 0.3, "split_3": 0.5}
ROUTE = ["origin", "destination"]
EPS = 1e-3


def load(split: str) -> dict[str, pd.DataFrame]:
    split_dir = SPLIT_ROOT / split
    return {part: pd.read_csv(split_dir / f"{part}.csv") for part in ["train", "context", "val", "test"]}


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


def ratio_table(train: pd.DataFrame, group_cols: list[str], fallback_cols: list[str] | None = None) -> tuple[pd.Series, float, pd.Series | None]:
    pre = train[train["year"] < 2017].groupby(group_cols)["tons"].median()
    post = train[train["year"] >= 2017].groupby(group_cols)["tons"].median()
    ratio = (post / pre.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan).dropna().clip(0.2, 5.0)
    global_pre = train.loc[train["year"] < 2017, "tons"].median()
    global_post = train.loc[train["year"] >= 2017, "tons"].median()
    global_ratio = float(np.clip(global_post / (global_pre + EPS), 0.2, 5.0)) if global_pre == global_pre else 1.0
    fallback = None
    if fallback_cols:
        fpre = train[train["year"] < 2017].groupby(fallback_cols)["tons"].median()
        fpost = train[train["year"] >= 2017].groupby(fallback_cols)["tons"].median()
        fallback = (fpost / fpre.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan).dropna().clip(0.2, 5.0)
    return ratio, global_ratio, fallback


def apply_pseudobridge(train: pd.DataFrame, history: pd.DataFrame, level: str, mode: str) -> pd.DataFrame:
    out = history.copy()
    if mode == "none":
        return out
    if level == "route":
        group_cols = ROUTE
        fallback_cols = ["origin"]
    else:
        group_cols = ROUTE + [level]
        fallback_cols = [level]
    ratio, global_ratio, fallback = ratio_table(train, group_cols, fallback_cols)
    mask = out["year"] < 2017
    if not mask.any():
        return out

    def lookup(row: pd.Series) -> float:
        key = tuple(row[col] for col in group_cols)
        if len(group_cols) == 1:
            key = key[0]
        value = ratio.get(key, np.nan)
        if value == value:
            return float(value)
        if fallback is not None:
            fkey = tuple(row[col] for col in fallback_cols)
            if len(fallback_cols) == 1:
                fkey = fkey[0]
            fvalue = fallback.get(fkey, np.nan)
            if fvalue == fvalue:
                return float(fvalue)
        return global_ratio

    factors = out.loc[mask].apply(lookup, axis=1)
    if mode == "full":
        out.loc[mask, "tons"] = out.loc[mask, "tons"].to_numpy(float) * factors.to_numpy(float)
    elif mode == "half":
        out.loc[mask, "tons"] = out.loc[mask, "tons"].to_numpy(float) * (1.0 + 0.5 * (factors.to_numpy(float) - 1.0))
    elif mode == "sqrt":
        out.loc[mask, "tons"] = out.loc[mask, "tons"].to_numpy(float) * np.sqrt(factors.to_numpy(float))
    else:
        raise ValueError(mode)
    return out


def aggregate_prediction(history: pd.DataFrame, target: pd.DataFrame, level: str, method: str, post2017: bool) -> np.ndarray:
    target_year = int(target["year"].iloc[0])
    years = [target_year - 5, target_year - 4, target_year - 3]
    if post2017:
        years = [year for year in years if year >= 2017]
    if level == "route":
        table = (
            history.groupby(ROUTE + ["year"], as_index=False)["tons"]
            .sum()
            .pivot_table(index=ROUTE, columns="year", values="tons", fill_value=0.0, aggfunc="sum")
            .reindex(columns=years, fill_value=0.0)
        )
        pred = reduce_window(table, method).reset_index(name="pred")
    else:
        table = (
            history.groupby(ROUTE + [level, "year"], as_index=False)["tons"]
            .sum()
            .pivot_table(index=ROUTE + [level], columns="year", values="tons", fill_value=0.0, aggfunc="sum")
            .reindex(columns=years, fill_value=0.0)
        )
        pred_detail = reduce_window(table, method)
        pred = pred_detail.groupby(level=ROUTE).sum().reset_index(name="pred")
    return target[ROUTE].merge(pred, on=ROUTE, how="left")["pred"].fillna(0.0).to_numpy(float)


def reduce_window(table: pd.DataFrame, method: str) -> pd.Series:
    if method == "median":
        return table.median(axis=1)
    if method == "mean":
        return table.mean(axis=1)
    if method == "avg2":
        return table.iloc[:, -2:].mean(axis=1)
    if method == "last":
        return table.iloc[:, -1]
    raise ValueError(method)


def leaderboard(df: pd.DataFrame, dataset: str) -> pd.DataFrame:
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
            for bridge in ["none", "half", "sqrt", "full"]:
                for post2017 in [False, True]:
                    for method in ["median", "mean", "avg2"]:
                        for dataset, base_history, target in [
                            ("val", raw["train"], raw["val"]),
                            ("test", pd.concat([raw["train"], raw["context"]], ignore_index=True), raw["test"]),
                        ]:
                            history = apply_pseudobridge(raw["train"], base_history, level, bridge)
                            pred = aggregate_prediction(history, target, level, method, post2017)
                            exp = f"{level}_{method}_bridge-{bridge}_{'post2017' if post2017 else 'allhistory'}"
                            rows.append({"experiment": exp, "split": split, "dataset": dataset, **metrics(target["tons"], pred)})
    df = pd.DataFrame(rows)
    df.to_csv(RESULT_ROOT / "split_metrics.csv", index=False)
    for dataset in ["val", "test"]:
        board = leaderboard(df, dataset)
        board.to_csv(RESULT_ROOT / f"{dataset}_weighted_leaderboard.csv", index=False)
        print(f"\n{dataset} top 25")
        print(board.head(25).to_string(index=False))


if __name__ == "__main__":
    run()
