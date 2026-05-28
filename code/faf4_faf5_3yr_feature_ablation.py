from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLIT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_fixed_year_splits"
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_feature_ablation"

SPLITS = ["split_1", "split_2", "split_3"]
SPLIT_WEIGHTS = {"split_1": 0.2, "split_2": 0.3, "split_3": 0.5}
ROUTE_COLS = ["origin", "destination"]
WINDOW = 3
HORIZON = 3
EPS = 1e-3
RANDOM_SEED = 42


@dataclass(frozen=True)
class ExperimentSpec:
    model_name: str
    feature_set: str
    target_mode: str
    outlier_policy: str
    use_route_cats: bool = True

    @property
    def name(self) -> str:
        route = "routecat" if self.use_route_cats else "noroute"
        return f"{self.model_name}_{self.feature_set}_{self.target_mode}_{self.outlier_policy}_{route}"


def load_split(split: str) -> dict[str, pd.DataFrame]:
    split_dir = SPLIT_ROOT / split
    return {
        "train": pd.read_csv(split_dir / "train.csv"),
        "context": pd.read_csv(split_dir / "context.csv"),
        "val": pd.read_csv(split_dir / "val.csv"),
        "test": pd.read_csv(split_dir / "test.csv"),
    }


def clean_detail_rows(df: pd.DataFrame, policy: str, quantiles: dict[str, float] | None = None) -> pd.DataFrame:
    df = df.copy()
    if policy in {"logical_unit", "logical_unit_winsor"}:
        logical_bad = ((df["tons"] <= 0) & (df["value"] > 0)) | ((df["value"] <= 0) & (df["tons"] > 0))
        unit_value = df["value"] / df["tons"].replace(0, np.nan)
        unit_bad = unit_value > 10000
        df = df.loc[~(logical_bad | unit_bad)].copy()

    if policy == "logical_unit_winsor":
        if quantiles is None:
            quantiles = {
                col: float(df[col].quantile(0.999))
                for col in ["tons", "value", "tmiles"]
                if col in df.columns
            }
        for col, upper in quantiles.items():
            df[col] = df[col].clip(lower=0.0, upper=upper)

    return df


def fit_winsor_quantiles(train_df: pd.DataFrame, policy: str) -> dict[str, float] | None:
    if policy != "logical_unit_winsor":
        return None
    cleaned = clean_detail_rows(train_df, "logical_unit")
    return {col: float(cleaned[col].quantile(0.999)) for col in ["tons", "value", "tmiles"]}


def route_year_features(df: pd.DataFrame, feature_set: str) -> pd.DataFrame:
    if feature_set == "lag_only":
        return (
            df.groupby(ROUTE_COLS + ["year"], as_index=False)["tons"]
            .sum()
            .sort_values(ROUTE_COLS + ["year"])
            .reset_index(drop=True)
        )

    base = (
        df.groupby(ROUTE_COLS + ["year"], as_index=False)
        .agg(
            tons=("tons", "sum"),
            value=("value", "sum"),
            tmiles=("tmiles", "sum"),
            detail_rows=("tons", "size"),
            commodity_nunique=("commodity", "nunique"),
            distance_band_nunique=("distance_band", "nunique"),
        )
        .sort_values(ROUTE_COLS + ["year"])
        .reset_index(drop=True)
    )
    base["value_per_ton"] = base["value"] / base["tons"].replace(0, np.nan)
    base["tmiles_per_ton"] = base["tmiles"] / base["tons"].replace(0, np.nan)

    commodity = (
        df.pivot_table(
            index=ROUTE_COLS + ["year"],
            columns="commodity",
            values="tons",
            aggfunc="sum",
            fill_value=0.0,
        )
        .add_prefix("commodity_tons__")
        .reset_index()
    )
    distance = (
        df.pivot_table(
            index=ROUTE_COLS + ["year"],
            columns="distance_band",
            values="tons",
            aggfunc="sum",
            fill_value=0.0,
        )
        .add_prefix("distance_tons__")
        .reset_index()
    )
    out = base.merge(commodity, on=ROUTE_COLS + ["year"], how="left")
    out = out.merge(distance, on=ROUTE_COLS + ["year"], how="left")
    return out


def make_lagged_samples(route_year: pd.DataFrame, target_df: pd.DataFrame | None = None) -> pd.DataFrame:
    feature_cols = [col for col in route_year.columns if col not in ROUTE_COLS + ["year"]]
    wide = route_year.pivot_table(index=ROUTE_COLS, columns="year", values=feature_cols, aggfunc="sum", fill_value=0.0)
    wide.columns = [f"{feature}__{int(year)}" for feature, year in wide.columns]

    if target_df is None:
        target_years = sorted(route_year["year"].astype(int).unique().tolist())
    else:
        target_years = sorted(target_df["year"].astype(int).unique().tolist())

    samples = []
    for target_year in target_years:
        input_years = list(range(target_year - HORIZON - WINDOW + 1, target_year - HORIZON + 1))
        required_tons_cols = [f"tons__{year}" for year in input_years]
        if not all(col in wide.columns for col in required_tons_cols):
            continue

        sample = wide.reset_index()[ROUTE_COLS].copy()
        for lag_idx, year in zip([3, 2, 1], input_years):
            for feature in feature_cols:
                source = f"{feature}__{year}"
                sample[f"{feature}_lag{lag_idx}"] = wide[source].to_numpy() if source in wide.columns else 0.0
        sample["target_year"] = target_year

        if target_df is None:
            target_col = f"tons__{target_year}"
            if target_col not in wide.columns:
                continue
            sample["target"] = wide[target_col].to_numpy()
        else:
            target = target_df.loc[target_df["year"].astype(int) == target_year, ROUTE_COLS + ["tons"]].rename(
                columns={"tons": "target"}
            )
            sample = target.merge(sample, on=ROUTE_COLS, how="left")
            lag_cols = [col for col in sample.columns if col.endswith(("_lag1", "_lag2", "_lag3"))]
            sample[lag_cols] = sample[lag_cols].fillna(0.0)
        samples.append(sample)

    if not samples:
        raise ValueError("No samples created")
    return pd.concat(samples, ignore_index=True).replace([np.inf, -np.inf], np.nan)


def make_one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=True)


def make_model(spec: ExperimentSpec, feature_cols: list[str]) -> Pipeline:
    categorical = ROUTE_COLS if spec.use_route_cats else []
    numeric = [col for col in feature_cols if col not in categorical]
    transformers = [
        ("num", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value=0.0)), ("scale", StandardScaler())]), numeric)
    ]
    if categorical:
        transformers.append(
            (
                "cat",
                Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", make_one_hot_encoder())]),
                categorical,
            )
        )
    preprocess = ColumnTransformer(transformers)

    if spec.model_name == "LinearRegression":
        estimator = LinearRegression()
    elif spec.model_name == "Ridge":
        estimator = Ridge(alpha=1000.0)
    elif spec.model_name == "XGBoost":
        from xgboost import XGBRegressor

        estimator = XGBRegressor(
            objective="reg:squarederror",
            n_estimators=400,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=10.0,
            min_child_weight=5,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )
    else:
        raise ValueError(spec.model_name)
    return Pipeline([("preprocess", preprocess), ("model", estimator)])


def transform_target(y: np.ndarray, lag1: np.ndarray, mode: str) -> np.ndarray:
    if mode == "direct_log":
        return np.log1p(y)
    if mode == "delta":
        return y - lag1
    if mode == "log_ratio":
        return np.log((y + EPS) / (lag1 + EPS))
    raise ValueError(mode)


def inverse_target(pred: np.ndarray, lag1: np.ndarray, mode: str) -> np.ndarray:
    if mode == "direct_log":
        out = np.expm1(pred)
    elif mode == "delta":
        out = lag1 + pred
    elif mode == "log_ratio":
        out = (lag1 + EPS) * np.exp(pred) - EPS
    else:
        raise ValueError(mode)
    return np.maximum(out, 0.0)


def metric_row(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_pred = np.maximum(y_pred, 0.0)
    denom = np.sum(np.abs(y_true))
    return {
        "rmse": float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "wmape": float(np.sum(np.abs(y_true - y_pred)) / denom) if denom else np.nan,
        "r2": float(r2_score(y_true, y_pred)),
    }


def weighted_leaderboard(metrics: pd.DataFrame, dataset: str) -> pd.DataFrame:
    rows = []
    subset = metrics[metrics["dataset"] == dataset]
    for name, group in subset.groupby("experiment"):
        row = {"experiment": name, "dataset": dataset}
        for metric in ["rmse", "mae", "wmape", "r2"]:
            row[f"weighted_{metric}"] = float(
                sum(SPLIT_WEIGHTS[split] * value for split, value in zip(group["split"], group[metric]))
            )
        rows.append(row)
    return pd.DataFrame(rows).sort_values("weighted_rmse").reset_index(drop=True)


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    specs = [
        ExperimentSpec("Ridge", "lag_only", "direct_log", "none", True),
        ExperimentSpec("Ridge", "lag_only", "log_ratio", "none", True),
        ExperimentSpec("Ridge", "rich", "log_ratio", "none", True),
        ExperimentSpec("Ridge", "rich", "log_ratio", "logical_unit", True),
        ExperimentSpec("Ridge", "rich", "log_ratio", "logical_unit_winsor", True),
        ExperimentSpec("LinearRegression", "lag_only", "log_ratio", "none", False),
        ExperimentSpec("XGBoost", "lag_only", "direct_log", "none", True),
        ExperimentSpec("XGBoost", "lag_only", "log_ratio", "none", True),
        ExperimentSpec("XGBoost", "rich", "log_ratio", "none", True),
        ExperimentSpec("XGBoost", "rich", "log_ratio", "logical_unit", True),
        ExperimentSpec("XGBoost", "rich", "log_ratio", "logical_unit_winsor", True),
        ExperimentSpec("XGBoost", "rich", "delta", "logical_unit", True),
        ExperimentSpec("XGBoost", "rich", "log_ratio", "logical_unit", False),
    ]

    metric_rows = []
    prediction_rows = []

    for split in SPLITS:
        raw = load_split(split)
        print(f"===== {split} =====")

        for policy in sorted({spec.outlier_policy for spec in specs}):
            q = fit_winsor_quantiles(raw["train"], policy)
            cleaned_train = clean_detail_rows(raw["train"], policy, q)
            cleaned_context = clean_detail_rows(raw["context"], policy, q)

            for feature_set in sorted({spec.feature_set for spec in specs if spec.outlier_policy == policy}):
                train_route_year = route_year_features(cleaned_train, feature_set)
                train_samples = make_lagged_samples(train_route_year)
                val_samples = make_lagged_samples(train_route_year, raw["val"])

                test_history = pd.concat([cleaned_train, cleaned_context], ignore_index=True)
                test_route_year = route_year_features(test_history, feature_set)
                test_samples = make_lagged_samples(test_route_year, raw["test"])

                applicable = [
                    spec for spec in specs if spec.outlier_policy == policy and spec.feature_set == feature_set
                ]

                # Baselines are repeated for every feature/policy block only once in the output.
                if policy == "none" and feature_set == "lag_only":
                    for dataset, samples in [("val", val_samples), ("test", test_samples)]:
                        y = samples["target"].to_numpy(float)
                        pred = samples["tons_lag1"].to_numpy(float)
                        metric_rows.append(
                            {"experiment": "NaiveLag1", "split": split, "dataset": dataset, **metric_row(y, pred)}
                        )

                        ratio = np.median(
                            (train_samples["target"].to_numpy(float) + EPS)
                            / (train_samples["tons_lag1"].to_numpy(float) + EPS)
                        )
                        pred_ratio = samples["tons_lag1"].to_numpy(float) * ratio
                        metric_rows.append(
                            {
                                "experiment": "NaiveMedianRatio",
                                "split": split,
                                "dataset": dataset,
                                **metric_row(y, pred_ratio),
                            }
                        )

                for spec in applicable:
                    feature_cols = [col for col in train_samples.columns if col != "target"]
                    if not spec.use_route_cats:
                        feature_cols = [col for col in feature_cols if col not in ROUTE_COLS]

                    model = make_model(spec, feature_cols)
                    y_train = train_samples["target"].to_numpy(float)
                    lag1_train = train_samples["tons_lag1"].to_numpy(float)
                    train_target = transform_target(y_train, lag1_train, spec.target_mode)
                    model.fit(train_samples[feature_cols], train_target)

                    for dataset, samples in [("val", val_samples), ("test", test_samples)]:
                        y = samples["target"].to_numpy(float)
                        lag1 = samples["tons_lag1"].to_numpy(float)
                        pred_model = model.predict(samples[feature_cols])
                        pred = inverse_target(pred_model, lag1, spec.target_mode)
                        metric_rows.append(
                            {"experiment": spec.name, "split": split, "dataset": dataset, **metric_row(y, pred)}
                        )
                        if dataset == "test":
                            prediction_rows.append(
                                pd.DataFrame(
                                    {
                                        "experiment": spec.name,
                                        "split": split,
                                        "origin": samples["origin"],
                                        "destination": samples["destination"],
                                        "target_year": samples["target_year"],
                                        "y_true": y,
                                        "y_pred": pred,
                                    }
                                )
                            )

    metrics = pd.DataFrame(metric_rows)
    val_board = weighted_leaderboard(metrics, "val")
    test_board = weighted_leaderboard(metrics, "test")
    metrics.to_csv(RESULT_ROOT / "split_metrics.csv", index=False)
    val_board.to_csv(RESULT_ROOT / "val_weighted_leaderboard.csv", index=False)
    test_board.to_csv(RESULT_ROOT / "test_weighted_leaderboard.csv", index=False)
    if prediction_rows:
        pd.concat(prediction_rows, ignore_index=True).to_csv(RESULT_ROOT / "test_predictions.csv", index=False)
    print("\nValidation leaderboard")
    print(val_board.head(20).to_string(index=False))
    print("\nTest leaderboard")
    print(test_board.head(20).to_string(index=False))


if __name__ == "__main__":
    run()
