from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLIT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_fixed_year_splits"
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round3"
SPLITS = ["split_1", "split_2", "split_3"]
WEIGHTS = {"split_1": 0.2, "split_2": 0.3, "split_3": 0.5}
ROUTE_COLS = ["origin", "destination"]
EPS = 1e-3
RANDOM_SEED = 42


def load_split(split: str) -> dict[str, pd.DataFrame]:
    split_dir = SPLIT_ROOT / split
    return {part: pd.read_csv(split_dir / f"{part}.csv") for part in ["train", "context", "val", "test"]}


def clean_detail(df: pd.DataFrame, policy: str) -> pd.DataFrame:
    df = df.copy()
    if policy in {"logical_unit", "zero_logic"}:
        bad = ((df["tons"] <= 0) & (df["value"] > 0)) | ((df["value"] <= 0) & (df["tons"] > 0))
        df = df.loc[~bad].copy()
    if policy == "logical_unit":
        unit = df["value"] / df["tons"].replace(0, np.nan)
        df = df.loc[~(unit > 10000)].copy()
    return df


def route_year(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby(ROUTE_COLS + ["year"], as_index=False)["tons"].sum()


def eval_samples(history: pd.DataFrame, target: pd.DataFrame) -> pd.DataFrame:
    wide = route_year(history).pivot_table(index=ROUTE_COLS, columns="year", values="tons", fill_value=0.0, aggfunc="sum")
    wide.columns = [int(c) for c in wide.columns]
    rows = []
    for target_year in sorted(target["year"].astype(int).unique()):
        years = [target_year - 5, target_year - 4, target_year - 3]
        sample = wide.reindex(columns=years, fill_value=0.0).reset_index()
        sample = sample.rename(columns={years[0]: "lag3", years[1]: "lag2", years[2]: "lag1"})
        sample["target_year"] = target_year
        target_part = target.loc[target["year"].astype(int) == target_year, ROUTE_COLS + ["tons"]].rename(
            columns={"tons": "target"}
        )
        rows.append(target_part.merge(sample, on=ROUTE_COLS, how="left").fillna(0.0))
    out = pd.concat(rows, ignore_index=True)
    add_basic_features(out)
    return out


def train_samples(history: pd.DataFrame) -> pd.DataFrame:
    wide = route_year(history).pivot_table(index=ROUTE_COLS, columns="year", values="tons", fill_value=0.0, aggfunc="sum")
    wide.columns = [int(c) for c in wide.columns]
    rows = []
    for target_year in sorted(wide.columns):
        years = [target_year - 5, target_year - 4, target_year - 3]
        if not all(year in wide.columns for year in years):
            continue
        sample = wide[years].reset_index().rename(columns={years[0]: "lag3", years[1]: "lag2", years[2]: "lag1"})
        sample["target_year"] = target_year
        sample["target"] = wide[target_year].to_numpy()
        rows.append(sample)
    out = pd.concat(rows, ignore_index=True)
    add_basic_features(out)
    return out


def add_basic_features(df: pd.DataFrame) -> None:
    df["avg2"] = df[["lag2", "lag1"]].mean(axis=1)
    df["avg3"] = df[["lag3", "lag2", "lag1"]].mean(axis=1)
    df["median3"] = df[["lag3", "lag2", "lag1"]].median(axis=1)
    df["min3"] = df[["lag3", "lag2", "lag1"]].min(axis=1)
    df["max3"] = df[["lag3", "lag2", "lag1"]].max(axis=1)
    df["std3"] = df[["lag3", "lag2", "lag1"]].std(axis=1).fillna(0.0)
    df["range3"] = df["max3"] - df["min3"]
    df["delta12"] = df["lag1"] - df["lag2"]
    df["delta23"] = df["lag2"] - df["lag3"]
    df["slope"] = (df["lag1"] - df["lag3"]) / 2.0
    df["cv3"] = df["std3"] / (df["avg3"].abs() + EPS)
    df["log_lag1"] = np.log1p(df["lag1"])
    df["log_avg3"] = np.log1p(df["avg3"])


def metric(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, dtype=float)
    pred = np.maximum(np.asarray(pred, dtype=float), 0.0)
    denom = np.sum(np.abs(y))
    return {
        "rmse": float(np.sqrt(np.mean((y - pred) ** 2))),
        "mae": float(mean_absolute_error(y, pred)),
        "wmape": float(np.sum(np.abs(y - pred)) / denom) if denom else np.nan,
        "r2": float(r2_score(y, pred)),
    }


def grouped_ratio_predict(train: pd.DataFrame, samples: pd.DataFrame, group_cols: list[str], base_col: str) -> np.ndarray:
    work = train.copy()
    work["ratio"] = work["target"] / (work[base_col] + EPS)
    group_ratio = work.groupby(group_cols)["ratio"].median().clip(0.5, 1.5)
    global_ratio = float(work["ratio"].median())
    keys = list(map(tuple, samples[group_cols].to_numpy())) if len(group_cols) > 1 else samples[group_cols[0]].tolist()
    ratios = np.array([group_ratio.get(key, global_ratio) for key in keys], dtype=float)
    return samples[base_col].to_numpy(float) * ratios


def bottom_up_predict(history: pd.DataFrame, target: pd.DataFrame, level_col: str, method: str) -> np.ndarray:
    target_year = int(target["year"].iloc[0])
    years = [target_year - 5, target_year - 4, target_year - 3]
    detail = (
        history.groupby(ROUTE_COLS + [level_col, "year"], as_index=False)["tons"]
        .sum()
        .pivot_table(index=ROUTE_COLS + [level_col], columns="year", values="tons", fill_value=0.0, aggfunc="sum")
        .reindex(columns=years, fill_value=0.0)
    )
    if method == "avg3":
        pred_detail = detail.mean(axis=1)
    elif method == "median3":
        pred_detail = detail.median(axis=1)
    elif method == "avg2":
        pred_detail = detail[[years[1], years[2]]].mean(axis=1)
    elif method == "weighted631":
        pred_detail = 0.1 * detail[years[0]] + 0.3 * detail[years[1]] + 0.6 * detail[years[2]]
    else:
        raise ValueError(method)
    pred_route = pred_detail.groupby(level=ROUTE_COLS).sum().reset_index(name="pred")
    out = target[ROUTE_COLS].merge(pred_route, on=ROUTE_COLS, how="left")["pred"].fillna(0.0)
    return out.to_numpy(float)


def one_hot() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=True)


def model_pipeline(kind: str, numeric: list[str], categorical: list[str]) -> Pipeline:
    prep = ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value=0.0)), ("scale", StandardScaler())]), numeric),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", one_hot())]), categorical),
        ]
    )
    if kind == "Ridge":
        model = Ridge(alpha=1000.0)
    elif kind == "ExtraTrees":
        model = ExtraTreesRegressor(n_estimators=500, min_samples_leaf=5, max_features=0.9, random_state=RANDOM_SEED, n_jobs=1)
    elif kind == "RandomForest":
        model = RandomForestRegressor(n_estimators=500, min_samples_leaf=5, max_features=0.9, random_state=RANDOM_SEED, n_jobs=1)
    elif kind == "GBR":
        model = GradientBoostingRegressor(n_estimators=300, learning_rate=0.03, max_depth=2, random_state=RANDOM_SEED)
    elif kind == "XGB":
        model = XGBRegressor(
            objective="reg:squarederror",
            n_estimators=500,
            max_depth=2,
            learning_rate=0.02,
            subsample=0.9,
            colsample_bytree=0.9,
            min_child_weight=10,
            reg_lambda=30,
            random_state=RANDOM_SEED,
            n_jobs=1,
        )
    elif kind == "LGBM":
        model = LGBMRegressor(
            objective="regression",
            n_estimators=500,
            max_depth=3,
            learning_rate=0.02,
            num_leaves=7,
            min_child_samples=50,
            reg_lambda=30,
            random_state=RANDOM_SEED,
            n_jobs=1,
            verbose=-1,
        )
    else:
        raise ValueError(kind)
    return Pipeline([("prep", prep), ("model", model)])


def fit_target(train: pd.DataFrame, mode: str) -> np.ndarray:
    if mode == "delta_avg3":
        return train["target"].to_numpy(float) - train["avg3"].to_numpy(float)
    if mode == "delta_median3":
        return train["target"].to_numpy(float) - train["median3"].to_numpy(float)
    if mode == "ratio_avg3":
        return train["target"].to_numpy(float) / (train["avg3"].to_numpy(float) + EPS)
    if mode == "log_ratio_avg3":
        return np.log((train["target"].to_numpy(float) + EPS) / (train["avg3"].to_numpy(float) + EPS))
    raise ValueError(mode)


def invert(raw: np.ndarray, samples: pd.DataFrame, mode: str) -> np.ndarray:
    if mode == "delta_avg3":
        return samples["avg3"].to_numpy(float) + raw
    if mode == "delta_median3":
        return samples["median3"].to_numpy(float) + raw
    if mode == "ratio_avg3":
        return samples["avg3"].to_numpy(float) * raw
    if mode == "log_ratio_avg3":
        return (samples["avg3"].to_numpy(float) + EPS) * np.exp(raw) - EPS
    raise ValueError(mode)


def board(metrics: pd.DataFrame, dataset: str) -> pd.DataFrame:
    rows = []
    for exp, group in metrics[metrics["dataset"] == dataset].groupby("experiment"):
        row = {"experiment": exp, "dataset": dataset}
        for m in ["rmse", "mae", "wmape", "r2"]:
            row[f"weighted_{m}"] = float(sum(WEIGHTS[s] * v for s, v in zip(group["split"], group[m])))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("weighted_rmse").reset_index(drop=True)


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    rows = []
    numeric = [
        "lag3",
        "lag2",
        "lag1",
        "avg2",
        "avg3",
        "median3",
        "min3",
        "max3",
        "std3",
        "range3",
        "delta12",
        "delta23",
        "slope",
        "cv3",
        "log_lag1",
        "log_avg3",
        "target_year",
    ]
    categorical = ["origin", "destination"]

    for split in SPLITS:
        raw = load_split(split)
        for policy in ["none", "zero_logic", "logical_unit"]:
            train_detail = clean_detail(raw["train"], policy)
            context_detail = clean_detail(raw["context"], policy)
            train = train_samples(train_detail)
            val = eval_samples(train_detail, raw["val"])
            test = eval_samples(pd.concat([train_detail, context_detail], ignore_index=True), raw["test"])

            fixed = {
                f"{policy}_NaiveLag1": lambda s: s["lag1"].to_numpy(float),
                f"{policy}_Avg2": lambda s: s["avg2"].to_numpy(float),
                f"{policy}_Avg3": lambda s: s["avg3"].to_numpy(float),
                f"{policy}_Median3": lambda s: s["median3"].to_numpy(float),
                f"{policy}_TrimMean_drop_minmax": lambda s: (s["lag1"] + s["lag2"] + s["lag3"] - s["min3"] - s["max3"]).to_numpy(float),
                f"{policy}_OriginMedianRatioAvg3": lambda s: grouped_ratio_predict(train, s, ["origin"], "avg3"),
                f"{policy}_DestMedianRatioAvg3": lambda s: grouped_ratio_predict(train, s, ["destination"], "avg3"),
                f"{policy}_RouteMedianRatioAvg3": lambda s: grouped_ratio_predict(train, s, ROUTE_COLS, "avg3"),
            }
            for name, func in fixed.items():
                for dataset, samples in [("val", val), ("test", test)]:
                    rows.append({"experiment": name, "split": split, "dataset": dataset, **metric(samples["target"], func(samples))})

            for level in ["commodity", "distance_band"]:
                for method in ["avg2", "avg3", "median3", "weighted631"]:
                    name = f"{policy}_bottomup_{level}_{method}"
                    for dataset, target, history in [
                        ("val", raw["val"], train_detail),
                        ("test", raw["test"], pd.concat([train_detail, context_detail], ignore_index=True)),
                    ]:
                        pred = bottom_up_predict(history, target, level, method)
                        rows.append({"experiment": name, "split": split, "dataset": dataset, **metric(target["tons"], pred)})

            for kind in ["Ridge", "ExtraTrees", "RandomForest", "GBR", "XGB", "LGBM"]:
                for mode in ["delta_avg3", "delta_median3", "ratio_avg3", "log_ratio_avg3"]:
                    model = model_pipeline(kind, numeric, categorical)
                    model.fit(train[numeric + categorical], fit_target(train, mode))
                    for shrink in [0.1, 0.25, 0.5, 1.0]:
                        name = f"{policy}_{kind}_{mode}_shrink{shrink:g}"
                        for dataset, samples in [("val", val), ("test", test)]:
                            raw_pred = model.predict(samples[numeric + categorical])
                            model_pred = invert(raw_pred, samples, mode)
                            base = samples["avg3"].to_numpy(float)
                            pred = base + shrink * (model_pred - base)
                            rows.append({"experiment": name, "split": split, "dataset": dataset, **metric(samples["target"], pred)})

    metrics = pd.DataFrame(rows)
    metrics.to_csv(RESULT_ROOT / "split_metrics.csv", index=False)
    for dataset in ["val", "test"]:
        b = board(metrics, dataset)
        b.to_csv(RESULT_ROOT / f"{dataset}_weighted_leaderboard.csv", index=False)
        print(f"\n{dataset} top 30")
        print(b.head(30).to_string(index=False))


if __name__ == "__main__":
    run()
