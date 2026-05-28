from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import os
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLIT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_fixed_year_splits"
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round2"

SPLITS = ["split_1", "split_2", "split_3"]
SPLIT_WEIGHTS = {"split_1": 0.2, "split_2": 0.3, "split_3": 0.5}
ROUTE_COLS = ["origin", "destination"]
RANDOM_SEED = 42
EPS = 1e-3
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")


def load_split(split: str) -> dict[str, pd.DataFrame]:
    split_dir = SPLIT_ROOT / split
    return {part: pd.read_csv(split_dir / f"{part}.csv") for part in ["train", "context", "val", "test"]}


def aggregate_route_year(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby(ROUTE_COLS + ["year"], as_index=False)["tons"]
        .sum()
        .sort_values(ROUTE_COLS + ["year"])
        .reset_index(drop=True)
    )


def make_samples(history: pd.DataFrame, target: pd.DataFrame | None = None) -> pd.DataFrame:
    route_year = aggregate_route_year(history)
    wide = route_year.pivot_table(index=ROUTE_COLS, columns="year", values="tons", aggfunc="sum", fill_value=0.0)
    wide.columns = [int(col) for col in wide.columns]
    target_years = sorted(wide.columns.tolist()) if target is None else sorted(target["year"].astype(int).unique().tolist())
    rows = []
    for target_year in target_years:
        years = [target_year - 5, target_year - 4, target_year - 3]
        if not all(year in wide.columns for year in years):
            continue
        sample = wide[years].reset_index().rename(
            columns={years[0]: "tons_lag3", years[1]: "tons_lag2", years[2]: "tons_lag1"}
        )
        sample["target_year"] = target_year
        sample["avg2"] = sample[["tons_lag2", "tons_lag1"]].mean(axis=1)
        sample["avg3"] = sample[["tons_lag3", "tons_lag2", "tons_lag1"]].mean(axis=1)
        sample["median3"] = sample[["tons_lag3", "tons_lag2", "tons_lag1"]].median(axis=1)
        sample["delta12"] = sample["tons_lag1"] - sample["tons_lag2"]
        sample["delta23"] = sample["tons_lag2"] - sample["tons_lag3"]
        sample["slope13"] = (sample["tons_lag1"] - sample["tons_lag3"]) / 2.0
        sample["range3"] = sample[["tons_lag3", "tons_lag2", "tons_lag1"]].max(axis=1) - sample[
            ["tons_lag3", "tons_lag2", "tons_lag1"]
        ].min(axis=1)
        sample["std3"] = sample[["tons_lag3", "tons_lag2", "tons_lag1"]].std(axis=1).fillna(0.0)
        if target is None:
            if target_year not in wide.columns:
                continue
            sample["target"] = wide[target_year].to_numpy()
        else:
            target_part = target.loc[target["year"].astype(int) == target_year, ROUTE_COLS + ["tons"]].rename(
                columns={"tons": "target"}
            )
            sample = target_part.merge(sample, on=ROUTE_COLS, how="left").fillna(0.0)
        rows.append(sample)
    if not rows:
        raise ValueError("No samples were created")
    return pd.concat(rows, ignore_index=True)


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_pred = np.maximum(np.asarray(y_pred, dtype=float), 0.0)
    y_true = np.asarray(y_true, dtype=float)
    denom = np.sum(np.abs(y_true))
    return {
        "rmse": float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "wmape": float(np.sum(np.abs(y_true - y_pred)) / denom) if denom else np.nan,
        "r2": float(r2_score(y_true, y_pred)),
    }


def tune_convex_weights(train: pd.DataFrame, allow_negative: bool = False) -> tuple[float, float, float]:
    grid = np.arange(-0.5 if allow_negative else 0.0, 1.55, 0.05)
    y = train["target"].to_numpy(float)
    best_weights = (0.0, 0.0, 1.0)
    best_rmse = np.inf
    for w3 in grid:
        for w2 in grid:
            w1 = 1.0 - w2 - w3
            if (not allow_negative) and w1 < -1e-9:
                continue
            if allow_negative and not (-0.5 <= w1 <= 1.5):
                continue
            pred = w3 * train["tons_lag3"] + w2 * train["tons_lag2"] + w1 * train["tons_lag1"]
            score = metrics(y, pred)["rmse"]
            if score < best_rmse:
                best_rmse = score
                best_weights = (float(w3), float(w2), float(w1))
    return best_weights


def tune_scalar(train: pd.DataFrame, formula: str) -> float:
    y = train["target"].to_numpy(float)
    best_alpha, best_rmse = 0.0, np.inf
    for alpha in np.linspace(-1.0, 1.0, 161):
        if formula == "delta12":
            pred = train["tons_lag1"] + alpha * (train["tons_lag1"] - train["tons_lag2"])
        elif formula == "avg_blend":
            pred = (1.0 - alpha) * train["tons_lag1"] + alpha * train["avg3"]
        elif formula == "slope":
            pred = train["tons_lag1"] + alpha * train["slope13"]
        else:
            raise ValueError(formula)
        score = metrics(y, pred)["rmse"]
        if score < best_rmse:
            best_alpha = float(alpha)
            best_rmse = score
    return best_alpha


def fixed_prediction(samples: pd.DataFrame, name: str, params: dict[str, float]) -> np.ndarray:
    if name == "NaiveLag1":
        return samples["tons_lag1"].to_numpy(float)
    if name == "Avg2":
        return samples["avg2"].to_numpy(float)
    if name == "Avg3":
        return samples["avg3"].to_numpy(float)
    if name == "Median3":
        return samples["median3"].to_numpy(float)
    if name == "WeightedRecent_631":
        return (0.6 * samples["tons_lag1"] + 0.3 * samples["tons_lag2"] + 0.1 * samples["tons_lag3"]).to_numpy(float)
    if name == "TrainTunedConvex":
        w3, w2, w1 = params["w3"], params["w2"], params["w1"]
        return (w3 * samples["tons_lag3"] + w2 * samples["tons_lag2"] + w1 * samples["tons_lag1"]).to_numpy(float)
    if name == "TrainTunedAffine":
        w3, w2, w1 = params["w3"], params["w2"], params["w1"]
        return (w3 * samples["tons_lag3"] + w2 * samples["tons_lag2"] + w1 * samples["tons_lag1"]).to_numpy(float)
    if name == "TrainTunedDelta12":
        return (samples["tons_lag1"] + params["alpha"] * (samples["tons_lag1"] - samples["tons_lag2"])).to_numpy(float)
    if name == "TrainTunedAvgBlend":
        a = params["alpha"]
        return ((1.0 - a) * samples["tons_lag1"] + a * samples["avg3"]).to_numpy(float)
    if name == "TrainTunedSlope":
        return (samples["tons_lag1"] + params["alpha"] * samples["slope13"]).to_numpy(float)
    raise ValueError(name)


def make_regressor(name: str):
    if name.startswith("Ridge"):
        alpha = float(name.split("_alpha")[-1])
        return Pipeline(
            [
                ("impute", SimpleImputer(strategy="constant", fill_value=0.0)),
                ("scale", StandardScaler()),
                ("model", Ridge(alpha=alpha)),
            ]
        )
    if name == "Huber":
        return Pipeline(
            [
                ("impute", SimpleImputer(strategy="constant", fill_value=0.0)),
                ("scale", StandardScaler()),
                ("model", HuberRegressor(epsilon=1.35, alpha=1e-3, max_iter=1000)),
            ]
        )
    if name == "RandomForest":
        return Pipeline(
            [
                ("impute", SimpleImputer(strategy="constant", fill_value=0.0)),
                ("model", RandomForestRegressor(n_estimators=300, min_samples_leaf=10, max_features=0.8, random_state=RANDOM_SEED, n_jobs=1)),
            ]
        )
    if name == "ExtraTrees":
        return Pipeline(
            [
                ("impute", SimpleImputer(strategy="constant", fill_value=0.0)),
                ("model", ExtraTreesRegressor(n_estimators=300, min_samples_leaf=10, max_features=0.8, random_state=RANDOM_SEED, n_jobs=1)),
            ]
        )
    if name.startswith("XGB"):
        return XGBRegressor(
            objective="reg:squarederror",
            n_estimators=300,
            max_depth=2 if "d2" in name else 3,
            learning_rate=0.02 if "lr02" in name else 0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=20.0,
            min_child_weight=10,
            random_state=RANDOM_SEED,
            n_jobs=1,
        )
    raise ValueError(name)


def train_target(train: pd.DataFrame, mode: str) -> np.ndarray:
    y = train["target"].to_numpy(float)
    lag1 = train["tons_lag1"].to_numpy(float)
    if mode == "direct":
        return y
    if mode == "delta":
        return y - lag1
    if mode == "ratio":
        return y / (lag1 + EPS)
    if mode == "log_ratio":
        return np.log((y + EPS) / (lag1 + EPS))
    raise ValueError(mode)


def invert_prediction(raw: np.ndarray, samples: pd.DataFrame, mode: str) -> np.ndarray:
    lag1 = samples["tons_lag1"].to_numpy(float)
    if mode == "direct":
        return raw
    if mode == "delta":
        return lag1 + raw
    if mode == "ratio":
        return lag1 * raw
    if mode == "log_ratio":
        return (lag1 + EPS) * np.exp(raw) - EPS
    raise ValueError(mode)


def weighted_board(df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    rows = []
    subset = df[df["dataset"] == dataset]
    for exp, group in subset.groupby("experiment"):
        row = {"experiment": exp, "dataset": dataset}
        for metric in ["rmse", "mae", "wmape", "r2"]:
            row[f"weighted_{metric}"] = float(sum(SPLIT_WEIGHTS[s] * v for s, v in zip(group["split"], group[metric])))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("weighted_rmse").reset_index(drop=True)


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    rows = []

    fixed_names = [
        "NaiveLag1",
        "Avg2",
        "Avg3",
        "Median3",
        "WeightedRecent_631",
        "TrainTunedConvex",
        "TrainTunedAffine",
        "TrainTunedDelta12",
        "TrainTunedAvgBlend",
        "TrainTunedSlope",
    ]
    model_names = [
        "Ridge_alpha1",
        "Ridge_alpha100",
        "Ridge_alpha10000",
        "Huber",
        "RandomForest",
        "ExtraTrees",
        "XGB_d2_lr02",
        "XGB_d3_lr05",
    ]
    target_modes = ["delta", "ratio", "log_ratio"]
    feature_sets = {
        "lags": ["tons_lag3", "tons_lag2", "tons_lag1"],
        "lags_stats": ["tons_lag3", "tons_lag2", "tons_lag1", "avg2", "avg3", "median3", "delta12", "delta23", "slope13", "range3", "std3", "target_year"],
    }

    for split in SPLITS:
        raw = load_split(split)
        train = make_samples(raw["train"])
        val = make_samples(raw["train"], raw["val"])
        test = make_samples(pd.concat([raw["train"], raw["context"]], ignore_index=True), raw["test"])

        convex = tune_convex_weights(train, allow_negative=False)
        affine = tune_convex_weights(train, allow_negative=True)
        params_by_name = {
            "TrainTunedConvex": {"w3": convex[0], "w2": convex[1], "w1": convex[2]},
            "TrainTunedAffine": {"w3": affine[0], "w2": affine[1], "w1": affine[2]},
            "TrainTunedDelta12": {"alpha": tune_scalar(train, "delta12")},
            "TrainTunedAvgBlend": {"alpha": tune_scalar(train, "avg_blend")},
            "TrainTunedSlope": {"alpha": tune_scalar(train, "slope")},
        }

        for name in fixed_names:
            params = params_by_name.get(name, {})
            for dataset, samples in [("val", val), ("test", test)]:
                y = samples["target"].to_numpy(float)
                pred = fixed_prediction(samples, name, params)
                rows.append({"experiment": name, "split": split, "dataset": dataset, **metrics(y, pred)})

        for feature_name, cols in feature_sets.items():
            for model_name in model_names:
                for mode in target_modes:
                    exp = f"{model_name}_{mode}_{feature_name}"
                    model = make_regressor(model_name)
                    model.fit(train[cols], train_target(train, mode))
                    for dataset, samples in [("val", val), ("test", test)]:
                        y = samples["target"].to_numpy(float)
                        raw_pred = model.predict(samples[cols])
                        pred = invert_prediction(raw_pred, samples, mode)
                        rows.append({"experiment": exp, "split": split, "dataset": dataset, **metrics(y, pred)})

                    # A conservative half-correction often helps residual models avoid large RMSE blowups.
                    if mode in {"delta", "log_ratio", "ratio"}:
                        for shrink in [0.1, 0.25, 0.5]:
                            exp_shrink = f"{exp}_shrink{shrink:g}"
                            for dataset, samples in [("val", val), ("test", test)]:
                                y = samples["target"].to_numpy(float)
                                raw_pred = model.predict(samples[cols])
                                model_pred = invert_prediction(raw_pred, samples, mode)
                                naive = samples["tons_lag1"].to_numpy(float)
                                pred = naive + shrink * (model_pred - naive)
                                rows.append({"experiment": exp_shrink, "split": split, "dataset": dataset, **metrics(y, pred)})

    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(RESULT_ROOT / "split_metrics.csv", index=False)
    val_board = weighted_board(metrics_df, "val")
    test_board = weighted_board(metrics_df, "test")
    val_board.to_csv(RESULT_ROOT / "val_weighted_leaderboard.csv", index=False)
    test_board.to_csv(RESULT_ROOT / "test_weighted_leaderboard.csv", index=False)
    print("Validation top 30")
    print(val_board.head(30).to_string(index=False))
    print("\nTest top 30")
    print(test_board.head(30).to_string(index=False))


if __name__ == "__main__":
    run()
