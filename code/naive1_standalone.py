"""
Standalone Naive1 (naive_lag1) baseline model.

Predicts route-level tons using the value from 3 years prior (tons_lag3).
This script has zero external dependencies beyond pandas, numpy, and sklearn metrics.

Data layout expected (from ../data/faf4_faf5_fixed_year_splits/):

  Split   | Train years        | Context | Val year | Test year
  --------|--------------------|---------|----------|----------
  split_1 | 2012-2018 (detail) | 2019    | 2021     | 2022
  split_2 | 2012-2019 (detail) | 2020    | 2022     | 2023
  split_3 | 2012-2020 (detail) | 2021    | 2023     | 2024

Usage:
    python naive1_standalone.py

Output:
    Prints per-split metrics for val / test and a weighted leaderboard.
    Writes results to naive1_standalone_results.csv in the current directory.
"""
from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_log_error, r2_score

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

# ---------------------------------------------------------------------------
# Configuration – adjust these paths if your data lives elsewhere
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT.parent / "data" / "faf4_faf5_fixed_year_splits"
SPLITS = ["split_1", "split_2", "split_3"]
WEIGHTS = {"split_1": 0.2, "split_2": 0.3, "split_3": 0.5}
ROUTE = ["origin", "destination"]

# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(y, pred) -> dict[str, float]:
    """Return RMSE, MAE, WMAPE, RMSLE, R2."""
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


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_split(split: str) -> dict[str, pd.DataFrame]:
    """Load train, context, val, test CSVs for a given split."""
    root = DATA_ROOT / split
    return {
        part: pd.read_csv(root / f"{part}.csv")
        for part in ["train", "context", "val", "test"]
    }


# ---------------------------------------------------------------------------
# Feature engineering (only what naive1 needs)
# ---------------------------------------------------------------------------

def route_target(history: pd.DataFrame, target_year: int) -> pd.DataFrame:
    """Aggregate historical detail data to route-level tons for a target year."""
    out = (
        history[history["year"] == target_year]
        .groupby(ROUTE, as_index=False)["tons"]
        .sum()
    )
    out = pd.DataFrame(out)
    out.columns = ["target" if c == "tons" else c for c in out.columns]
    return out


def route_history_features(history: pd.DataFrame, target_routes: pd.DataFrame, target_year: int) -> pd.DataFrame:
    """
    Build lag features from the 3 most recent historical years.
    For naive1 we only need tons_lag3 (the value 3 years before target_year).
    """
    years = [target_year - 5, target_year - 4, target_year - 3]
    hist = history[history["year"].isin(years)]
    table = (
        hist.groupby(ROUTE + ["year"], as_index=False)["tons"]
        .sum()
        .pivot_table(index=ROUTE, columns="year", values="tons", fill_value=0.0, aggfunc="sum")
        .reindex(columns=years, fill_value=0.0)
    )
    feat = table.reset_index().rename(columns={years[0]: "tons_lag5", years[1]: "tons_lag4", years[2]: "tons_lag3"})
    return target_routes[ROUTE].merge(feat, on=ROUTE, how="left").fillna(0.0)


def make_naive1_dataset(history: pd.DataFrame, target: pd.DataFrame, target_year: int) -> pd.DataFrame:
    """
    Merge target with the single lag feature (tons_lag3) needed for naive1.
    """
    target_sub = target[ROUTE + ["target"]].copy()
    df = target_sub.merge(route_history_features(history, pd.DataFrame(target_sub), target_year), on=ROUTE, how="left")
    return df


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def weighted_leaderboard(metric_df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """Aggregate per-split metrics into a single weighted score per experiment."""
    rows = []
    for exp, group in metric_df[metric_df["dataset"] == dataset].groupby("experiment"):
        if set(group["split"]) != set(SPLITS):
            continue
        row = {"experiment": exp, "dataset": dataset}
        for metric in ["rmse", "mae", "wmape", "rmsle", "r2"]:
            row[f"weighted_{metric}"] = float(
                sum(WEIGHTS[s] * group.loc[group["split"] == s, metric].iloc[0] for s in SPLITS)
            )
        rows.append(row)
    return pd.DataFrame(rows).sort_values("weighted_rmse").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run() -> None:
    metric_rows = []

    for split in SPLITS:
        raw = load_split(split)
        val_year = int(raw["val"]["year"].iloc[0])
        test_year = int(raw["test"]["year"].iloc[0])
        print(f"[{split}] val_year={val_year}, test_year={test_year}")

        # Validation: history = train, target = val
        val_df = make_naive1_dataset(raw["train"], raw["val"].rename(columns={"tons": "target"}), val_year)
        # Test: history = train + context, target = test
        test_hist = pd.concat([raw["train"], raw["context"]], ignore_index=True)
        test_df = make_naive1_dataset(test_hist, raw["test"].rename(columns={"tons": "target"}), test_year)

        for dataset, frame in [("val", val_df), ("test", test_df)]:
            metric_rows.append({
                "experiment": "naive1",
                "split": split,
                "dataset": dataset,
                **compute_metrics(frame["target"], frame["tons_lag3"]),
            })

    metric_df = pd.DataFrame(metric_rows)
    out_path = PROJECT_ROOT / "naive1_standalone_results.csv"
    metric_df.to_csv(out_path, index=False)
    print(f"Results written to: {out_path}\n")

    for dataset in ["val", "test"]:
        print(f"--- {dataset.upper()} METRICS ---")
        sub = metric_df[metric_df["dataset"] == dataset].copy()
        print(sub.to_string(index=False))
        print()

    for dataset in ["val", "test"]:
        board = weighted_leaderboard(metric_df, dataset)
        print(f"--- {dataset.upper()} WEIGHTED LEADERBOARD ---")
        print(board.to_string(index=False))
        print()


if __name__ == "__main__":
    run()
