from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLIT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_fixed_year_splits"
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round12_outlier_cleaned_median"
SPLITS = ["split_1", "split_2", "split_3"]
WEIGHTS = {"split_1": 0.2, "split_2": 0.3, "split_3": 0.5}
ROUTE = ["origin", "destination"]
UNIT = ROUTE + ["commodity"]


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


def leaderboard(metric_df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    rows = []
    for exp, group in metric_df[metric_df["dataset"] == dataset].groupby("experiment"):
        if set(group["split"]) != set(SPLITS):
            continue
        row = {"experiment": exp, "dataset": dataset}
        for metric in ["rmse", "mae", "wmape", "r2"]:
            row[f"weighted_{metric}"] = float(sum(WEIGHTS[s] * group.loc[group["split"] == s, metric].iloc[0] for s in SPLITS))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("weighted_rmse").reset_index(drop=True)


def post2017_window(target_year: int) -> list[int]:
    return [year for year in [target_year - 5, target_year - 4, target_year - 3] if year >= 2017]


def predict_commodity_median(history: pd.DataFrame, target: pd.DataFrame, target_year: int, cleaned: pd.DataFrame | None = None) -> pd.DataFrame:
    years = post2017_window(target_year)
    hist = cleaned if cleaned is not None else history
    hist = hist[hist["year"].isin(years)]
    table = (
        hist.groupby(UNIT + ["year"], as_index=False)["tons"]
        .sum(min_count=1)
        .pivot_table(index=UNIT, columns="year", values="tons", aggfunc="sum")
        .reindex(columns=years)
    )
    if table.empty:
        pred = pd.DataFrame(columns=ROUTE + ["pred"])
    else:
        pred_unit = table.median(axis=1, skipna=True).fillna(0.0)
        pred = pred_unit.groupby(level=ROUTE).sum().reset_index(name="pred")
    out = target[ROUTE + ["tons"]].rename(columns={"tons": "target"}).merge(pred, on=ROUTE, how="left")
    out["pred"] = out["pred"].fillna(0.0)
    return out


def clean_none(history: pd.DataFrame, target_year: int) -> pd.DataFrame:
    return history.copy()


def clean_value_zero_logic(history: pd.DataFrame, target_year: int) -> pd.DataFrame:
    cleaned = history.copy()
    if "value" in cleaned.columns:
        mask = ((cleaned["tons"] <= 0) & (cleaned["value"] > 0)) | ((cleaned["tons"] > 0) & (cleaned["value"] <= 0))
        cleaned.loc[mask, "tons"] = np.nan
    return cleaned


def clean_mad(history: pd.DataFrame, target_year: int, k: float) -> pd.DataFrame:
    cleaned = history.copy()
    post = cleaned["year"] >= 2017
    stats = cleaned[post].groupby(UNIT)["tons"].agg(
        med="median",
        mad=lambda s: float(np.median(np.abs(s.to_numpy(float) - np.median(s.to_numpy(float))))),
    )
    stats["scale"] = 1.4826 * stats["mad"]
    cleaned = cleaned.merge(stats.reset_index(), on=UNIT, how="left")
    lo = np.maximum(cleaned["med"] - k * cleaned["scale"], 0.0)
    hi = cleaned["med"] + k * cleaned["scale"]
    mask = post & cleaned["scale"].fillna(0).gt(0)
    cleaned.loc[mask, "tons"] = cleaned.loc[mask, "tons"].clip(lower=lo[mask], upper=hi[mask])
    return cleaned.drop(columns=["med", "mad", "scale"])


def clean_iqr(history: pd.DataFrame, target_year: int, k: float) -> pd.DataFrame:
    cleaned = history.copy()
    post = cleaned["year"] >= 2017
    q = cleaned[post].groupby(UNIT)["tons"].quantile([0.25, 0.75]).unstack()
    q.columns = ["q25", "q75"]
    q["iqr"] = q["q75"] - q["q25"]
    cleaned = cleaned.merge(q.reset_index(), on=UNIT, how="left")
    lo = np.maximum(cleaned["q25"] - k * cleaned["iqr"], 0.0)
    hi = cleaned["q75"] + k * cleaned["iqr"]
    mask = post & cleaned["iqr"].fillna(0).gt(0)
    cleaned.loc[mask, "tons"] = cleaned.loc[mask, "tons"].clip(lower=lo[mask], upper=hi[mask])
    return cleaned.drop(columns=["q25", "q75", "iqr"])


def yoy_ratios(history: pd.DataFrame) -> pd.Series:
    post = history[history["year"] >= 2017].sort_values(UNIT + ["year"]).copy()
    post["prev"] = post.groupby(UNIT)["tons"].shift(1)
    valid = (post["tons"] > 0) & (post["prev"] > 0)
    return (post.loc[valid, "tons"] / post.loc[valid, "prev"]).replace([np.inf, -np.inf], np.nan).dropna()


def clean_yoy_clip(history: pd.DataFrame, target_year: int, lower: float, upper: float) -> pd.DataFrame:
    cleaned = history.sort_values(UNIT + ["year"]).copy()
    out_parts = []
    for _, group in cleaned.groupby(UNIT, sort=False):
        group = group.copy()
        vals = group["tons"].to_numpy(float)
        years = group["year"].to_numpy(int)
        clipped = vals.copy()
        for idx in range(1, len(vals)):
            if years[idx] < 2017 or clipped[idx - 1] <= 0 or not np.isfinite(clipped[idx - 1]):
                continue
            lo = clipped[idx - 1] * lower
            hi = clipped[idx - 1] * upper
            clipped[idx] = np.clip(clipped[idx], lo, hi)
        group["tons"] = clipped
        out_parts.append(group)
    return pd.concat(out_parts, ignore_index=True)


def clean_yoy_quantile_clip(history: pd.DataFrame, target_year: int, q_low: float, q_high: float) -> pd.DataFrame:
    ratios = yoy_ratios(history)
    if ratios.empty:
        return history.copy()
    lower = float(ratios.quantile(q_low))
    upper = float(ratios.quantile(q_high))
    lower = max(lower, 0.01)
    upper = max(upper, lower)
    return clean_yoy_clip(history, target_year, lower, upper)


def clean_yoy_drop(history: pd.DataFrame, target_year: int, lower: float, upper: float) -> pd.DataFrame:
    cleaned = history.sort_values(UNIT + ["year"]).copy()
    cleaned["prev"] = cleaned.groupby(UNIT)["tons"].shift(1)
    ratio = cleaned["tons"] / cleaned["prev"]
    mask = (cleaned["year"] >= 2017) & cleaned["prev"].gt(0) & ((ratio < lower) | (ratio > upper))
    cleaned.loc[mask, "tons"] = np.nan
    return cleaned.drop(columns=["prev"])


def clean_window_spike_drop(history: pd.DataFrame, target_year: int, lower: float, upper: float) -> pd.DataFrame:
    years = post2017_window(target_year)
    cleaned = history.copy()
    window = cleaned[cleaned["year"].isin(years)]
    if window.empty:
        return cleaned
    piv = window.pivot_table(index=UNIT, columns="year", values="tons", aggfunc="sum").reindex(columns=years)
    med = piv.median(axis=1, skipna=True)
    long = piv.stack(dropna=False).reset_index(name="window_tons")
    long = long.merge(med.rename("window_med").reset_index(), on=UNIT, how="left")
    ratio = (long["window_tons"] + 1.0) / (long["window_med"] + 1.0)
    long["drop_window_outlier"] = long["window_med"].gt(0) & ((ratio < lower) | (ratio > upper))
    flags = long[long["drop_window_outlier"]][UNIT + ["year"]]
    if flags.empty:
        return cleaned
    cleaned = cleaned.merge(flags.assign(drop_window_outlier=True), on=UNIT + ["year"], how="left")
    cleaned.loc[cleaned["drop_window_outlier"].fillna(False), "tons"] = np.nan
    return cleaned.drop(columns=["drop_window_outlier"])


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    cleaners = {
        "commodity_median3": clean_none,
        "median_value_zero_logic_drop": clean_value_zero_logic,
        "median_mad_clip_k3": lambda h, y: clean_mad(h, y, k=3.0),
        "median_mad_clip_k5": lambda h, y: clean_mad(h, y, k=5.0),
        "median_iqr_clip_k1_5": lambda h, y: clean_iqr(h, y, k=1.5),
        "median_iqr_clip_k3": lambda h, y: clean_iqr(h, y, k=3.0),
        "median_yoy_clip_0_2_5": lambda h, y: clean_yoy_clip(h, y, lower=0.2, upper=5.0),
        "median_yoy_clip_0_33_3": lambda h, y: clean_yoy_clip(h, y, lower=0.33, upper=3.0),
        "median_yoy_clip_0_5_2": lambda h, y: clean_yoy_clip(h, y, lower=0.5, upper=2.0),
        "median_yoy_q01_q99_clip": lambda h, y: clean_yoy_quantile_clip(h, y, q_low=0.01, q_high=0.99),
        "median_yoy_q05_q95_clip": lambda h, y: clean_yoy_quantile_clip(h, y, q_low=0.05, q_high=0.95),
        "median_yoy_drop_0_2_5": lambda h, y: clean_yoy_drop(h, y, lower=0.2, upper=5.0),
        "median_yoy_drop_0_33_3": lambda h, y: clean_yoy_drop(h, y, lower=0.33, upper=3.0),
        "median_window_drop_ratio_0_2_5": lambda h, y: clean_window_spike_drop(h, y, lower=0.2, upper=5.0),
        "median_window_drop_ratio_0_33_3": lambda h, y: clean_window_spike_drop(h, y, lower=0.33, upper=3.0),
    }

    metric_rows = []
    for split in SPLITS:
        raw = load(split)
        val_year = int(raw["val"]["year"].iloc[0])
        test_year = int(raw["test"]["year"].iloc[0])
        test_hist = pd.concat([raw["train"], raw["context"]], ignore_index=True)
        for name, cleaner in cleaners.items():
            val_cleaned = cleaner(raw["train"], val_year)
            test_cleaned = cleaner(test_hist, test_year)
            val_pred = predict_commodity_median(raw["train"], raw["val"], val_year, val_cleaned)
            test_pred = predict_commodity_median(test_hist, raw["test"], test_year, test_cleaned)
            metric_rows.append({"experiment": name, "split": split, "dataset": "val", **metrics(val_pred["target"], val_pred["pred"])})
            metric_rows.append({"experiment": name, "split": split, "dataset": "test", **metrics(test_pred["target"], test_pred["pred"])})

    metric_df = pd.DataFrame(metric_rows)
    metric_df.to_csv(RESULT_ROOT / "split_metrics.csv", index=False)
    for dataset in ["val", "test"]:
        board = leaderboard(metric_df, dataset)
        board.to_csv(RESULT_ROOT / f"{dataset}_weighted_leaderboard.csv", index=False)
        print(f"\n{dataset} leaderboard")
        print(board.to_string(index=False))


if __name__ == "__main__":
    run()
