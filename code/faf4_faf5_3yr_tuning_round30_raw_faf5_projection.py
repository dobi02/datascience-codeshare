from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_log_error, r2_score


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLIT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_fixed_year_splits"
RAW_FAF5 = PROJECT_ROOT / "raw_data" / "FAF5.7.1.csv"
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round30_raw_faf5_projection"
CACHE_PATH = RESULT_ROOT / "raw_faf5_state_truck_projection_cache.csv"
SPLITS = ["split_1", "split_2", "split_3"]
WEIGHTS = {"split_1": 0.2, "split_2": 0.3, "split_3": 0.5}
ROUTE = ["origin", "destination"]

STATE_FIPS = {
    1: "Alabama",
    2: "Alaska",
    4: "Arizona",
    5: "Arkansas",
    6: "California",
    8: "Colorado",
    9: "Connecticut",
    10: "Delaware",
    11: "Washington DC",
    12: "Florida",
    13: "Georgia",
    15: "Hawaii",
    16: "Idaho",
    17: "Illinois",
    18: "Indiana",
    19: "Iowa",
    20: "Kansas",
    21: "Kentucky",
    22: "Louisiana",
    23: "Maine",
    24: "Maryland",
    25: "Massachusetts",
    26: "Michigan",
    27: "Minnesota",
    28: "Mississippi",
    29: "Missouri",
    30: "Montana",
    31: "Nebraska",
    32: "Nevada",
    33: "New Hampshire",
    34: "New Jersey",
    35: "New Mexico",
    36: "New York",
    37: "North Carolina",
    38: "North Dakota",
    39: "Ohio",
    40: "Oklahoma",
    41: "Oregon",
    42: "Pennsylvania",
    44: "Rhode Island",
    45: "South Carolina",
    46: "South Dakota",
    47: "Tennessee",
    48: "Texas",
    49: "Utah",
    50: "Vermont",
    51: "Virginia",
    53: "Washington",
    54: "West Virginia",
    55: "Wisconsin",
    56: "Wyoming",
}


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


def state_from_zone(series: pd.Series) -> pd.Series:
    return (series.fillna(-1).astype(int) // 10).map(STATE_FIPS)


def build_cache() -> pd.DataFrame:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    if CACHE_PATH.exists():
        return pd.read_csv(CACHE_PATH)

    usecols = ["dms_orig", "dms_dest", "dms_mode", "tons_2017", "tons_2018", "tons_2019", "tons_2020", "tons_2021", "tons_2030"]
    chunks = []
    for chunk in pd.read_csv(RAW_FAF5, usecols=usecols, chunksize=250_000):
        chunk = chunk[chunk["dms_mode"].eq(1)].copy()
        chunk["origin"] = state_from_zone(chunk["dms_orig"])
        chunk["destination"] = state_from_zone(chunk["dms_dest"])
        chunk = chunk.dropna(subset=["origin", "destination"])
        agg = chunk.groupby(ROUTE, as_index=False)[[c for c in usecols if c.startswith("tons_")]].sum()
        chunks.append(agg)
    out = pd.concat(chunks, ignore_index=True).groupby(ROUTE, as_index=False).sum()
    out.to_csv(CACHE_PATH, index=False)
    return out


def load_split(split: str) -> dict[str, pd.DataFrame]:
    root = SPLIT_ROOT / split
    return {part: pd.read_csv(root / f"{part}.csv") for part in ["train", "context", "val", "test"]}


def commodity_median(history: pd.DataFrame, target: pd.DataFrame, target_year: int) -> pd.DataFrame:
    years = [target_year - 5, target_year - 4, target_year - 3]
    table = (
        history[history["year"].isin(years)]
        .groupby(ROUTE + ["commodity", "year"], as_index=False)["tons"]
        .sum()
        .pivot_table(index=ROUTE + ["commodity"], columns="year", values="tons", aggfunc="sum")
        .reindex(columns=years)
    )
    pred = table.median(axis=1, skipna=True).fillna(0.0).groupby(level=ROUTE).sum().reset_index(name="base_pred")
    out = target[ROUTE].merge(pred, on=ROUTE, how="left")
    out["base_pred"] = out["base_pred"].fillna(0.0)
    return out


def raw_projection_pred(raw_proj: pd.DataFrame, target: pd.DataFrame, target_year: int) -> pd.DataFrame:
    feature_year = target_year - 3
    feature_col = f"tons_{feature_year}"
    out = target[ROUTE].merge(raw_proj, on=ROUTE, how="left")
    growth = ((out["tons_2030"].fillna(0.0) + 1.0) / (out[feature_col].fillna(0.0) + 1.0)).clip(0.5, 2.0)
    horizon = 3.0 / max(2030 - feature_year, 1)
    out["raw_proj_pred"] = out[feature_col].fillna(0.0) * np.power(growth, horizon)
    return out[ROUTE + ["raw_proj_pred"]]


def weighted_board(metric_df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    rows = []
    for experiment, group in metric_df[metric_df["dataset"].eq(dataset)].groupby("experiment"):
        row = {"experiment": experiment, "dataset": dataset}
        for metric in ["rmse", "mae", "wmape", "rmsle", "r2"]:
            row[f"weighted_{metric}"] = float(sum(WEIGHTS[s] * group.loc[group["split"].eq(s), metric].iloc[0] for s in SPLITS))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("weighted_rmse").reset_index(drop=True)


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    raw_proj = build_cache()
    metric_rows = []
    alphas = [0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.0]

    for split in SPLITS:
        raw = load_split(split)
        val_year = int(raw["val"]["year"].iloc[0])
        test_year = int(raw["test"]["year"].iloc[0])
        for dataset, history, target, target_year in [
            ("val", raw["train"], raw["val"].rename(columns={"tons": "target"}), val_year),
            ("test", pd.concat([raw["train"], raw["context"]], ignore_index=True), raw["test"].rename(columns={"tons": "target"}), test_year),
        ]:
            base = commodity_median(history, target, target_year)
            proj = raw_projection_pred(raw_proj, target, target_year)
            joined = target.merge(base, on=ROUTE).merge(proj, on=ROUTE)
            metric_rows.append({"experiment": "commodity_median_allhistory_none", "split": split, "dataset": dataset, **metrics(joined["target"], joined["base_pred"])})
            metric_rows.append({"experiment": "raw_faf5_2030_projection_only", "split": split, "dataset": dataset, **metrics(joined["target"], joined["raw_proj_pred"])})
            for alpha in alphas:
                pred = (1.0 - alpha) * joined["base_pred"].to_numpy(float) + alpha * joined["raw_proj_pred"].to_numpy(float)
                metric_rows.append(
                    {
                        "experiment": f"blend_{int((1-alpha)*100)}commodity_{int(alpha*100)}rawproj",
                        "split": split,
                        "dataset": dataset,
                        **metrics(joined["target"], pred),
                    }
                )

    metric_df = pd.DataFrame(metric_rows)
    metric_df.to_csv(RESULT_ROOT / "split_metrics.csv", index=False)
    for dataset in ["val", "test"]:
        board = weighted_board(metric_df, dataset)
        board.to_csv(RESULT_ROOT / f"{dataset}_weighted_leaderboard.csv", index=False)
        print(f"\n{dataset} weighted leaderboard")
        print(board.to_string(index=False))


if __name__ == "__main__":
    run()
