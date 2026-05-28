from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from lightgbm import LGBMRegressor
except Exception:  # pragma: no cover
    LGBMRegressor = None

try:
    from xgboost import XGBRegressor
except Exception:  # pragma: no cover
    XGBRegressor = None


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLIT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_fixed_year_splits"
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round10_residual_learning"
SPLITS = ["split_1", "split_2", "split_3"]
WEIGHTS = {"split_1": 0.2, "split_2": 0.3, "split_3": 0.5}
ROUTE = ["origin", "destination"]
RANDOM_STATE = 20260507
SHRINK_GRID = [0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0]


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


def metrics(y, pred) -> dict[str, float]:
    y = np.asarray(y, float)
    pred = np.maximum(np.asarray(pred, float), 0.0)
    den = np.sum(np.abs(y))
    return {
        "rmse": float(np.sqrt(np.mean((y - pred) ** 2))),
        "mae": float(mean_absolute_error(y, pred)),
        "wmape": float(np.sum(np.abs(y - pred)) / den) if den else np.nan,
        "r2": float(r2_score(y, pred)),
    }


def weighted_rmse(rows: list[dict]) -> float:
    return float(sum(WEIGHTS[row["split"]] * row["rmse"] for row in rows))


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


def reduce(table: pd.DataFrame, method: str) -> pd.Series:
    if method == "last":
        return table.iloc[:, -1]
    if method == "avg3":
        return table.mean(axis=1)
    if method == "median3":
        return table.median(axis=1)
    if method == "weighted631":
        if table.shape[1] < 3:
            return table.mean(axis=1)
        return 0.1 * table.iloc[:, 0] + 0.3 * table.iloc[:, 1] + 0.6 * table.iloc[:, 2]
    raise ValueError(method)


def bottomup_pred(history: pd.DataFrame, target_routes: pd.DataFrame, target_year: int, level: str, method: str) -> pd.DataFrame:
    years = [year for year in [target_year - 5, target_year - 4, target_year - 3] if year >= 2017]
    hist = history[history["year"].isin(years)].copy()
    if level == "route":
        index = ROUTE
    elif level == "cluster":
        hist["cluster"] = hist["commodity"].map(cluster_for)
        index = ROUTE + ["cluster"]
    else:
        index = ROUTE + [level]
    table = (
        hist.groupby(index + ["year"], as_index=False)["tons"]
        .sum()
        .pivot_table(index=index, columns="year", values="tons", fill_value=0, aggfunc="sum")
        .reindex(columns=years, fill_value=0)
    )
    if table.empty:
        pred = pd.DataFrame(columns=ROUTE + ["pred"])
    else:
        pred_unit = reduce(table, method)
        if level == "route":
            pred = pred_unit.reset_index(name="pred")
        else:
            pred = pred_unit.groupby(level=ROUTE).sum().reset_index(name="pred")
    out = target_routes[ROUTE].merge(pred, on=ROUTE, how="left")
    out["pred"] = out["pred"].fillna(0.0)
    return out


def route_target(history: pd.DataFrame, target_year: int) -> pd.DataFrame:
    return history[history["year"] == target_year].groupby(ROUTE, as_index=False)["tons"].sum().rename(columns={"tons": "target"})


def route_history_features(history: pd.DataFrame, target_year: int, target_routes: pd.DataFrame) -> pd.DataFrame:
    years = [target_year - 5, target_year - 4, target_year - 3]
    hist = history[history["year"].isin(years)]
    table = (
        hist.groupby(ROUTE + ["year"], as_index=False)["tons"]
        .sum()
        .pivot_table(index=ROUTE, columns="year", values="tons", fill_value=0, aggfunc="sum")
        .reindex(columns=years, fill_value=0)
    )
    feat = table.reset_index().rename(columns={years[0]: "tons_lag3", years[1]: "tons_lag2", years[2]: "tons_lag1"})
    lag_cols = ["tons_lag3", "tons_lag2", "tons_lag1"]
    feat["tons_avg3"] = feat[lag_cols].mean(axis=1)
    feat["tons_median3"] = feat[lag_cols].median(axis=1)
    feat["tons_std3"] = feat[lag_cols].std(axis=1).fillna(0.0)
    feat["tons_min3"] = feat[lag_cols].min(axis=1)
    feat["tons_max3"] = feat[lag_cols].max(axis=1)
    feat["trend_lag1_lag3"] = feat["tons_lag1"] - feat["tons_lag3"]
    feat["ratio_lag1_lag3"] = (feat["tons_lag1"] + 1.0) / (feat["tons_lag3"] + 1.0)
    feat["nonzero_years"] = (feat[lag_cols] > 0).sum(axis=1)
    feat["is_intrastate"] = (feat["origin"] == feat["destination"]).astype(int)
    feat["target_year"] = target_year
    return target_routes[ROUTE].merge(feat, on=ROUTE, how="left").fillna(0.0)


def concentration_features(history: pd.DataFrame, target_year: int, target_routes: pd.DataFrame) -> pd.DataFrame:
    year = target_year - 3
    hist = history[history["year"] == year]
    wide = hist.groupby(ROUTE + ["commodity"], as_index=False)["tons"].sum().pivot_table(
        index=ROUTE, columns="commodity", values="tons", fill_value=0, aggfunc="sum"
    )
    total = wide.sum(axis=1).replace(0, np.nan)
    shares = wide.div(total, axis=0).fillna(0.0)
    arr = np.sort(shares.to_numpy(float), axis=1)
    entropy = -(np.clip(shares.to_numpy(float), 1e-12, 1.0) * np.log(np.clip(shares.to_numpy(float), 1e-12, 1.0))).sum(axis=1)
    feat = pd.DataFrame(index=shares.index)
    feat["sctg_active_lag1"] = (wide.to_numpy(float) > 0).sum(axis=1)
    feat["sctg_entropy_lag1"] = entropy
    feat["sctg_top1_share_lag1"] = arr[:, -1] if arr.shape[1] else 0.0
    feat["sctg_top3_share_lag1"] = arr[:, -3:].sum(axis=1) if arr.shape[1] >= 3 else arr.sum(axis=1)
    return target_routes[ROUTE].merge(feat.reset_index(), on=ROUTE, how="left").fillna(0.0)


def make_dataset(history: pd.DataFrame, target: pd.DataFrame, target_year: int) -> pd.DataFrame:
    target = target[ROUTE + ["target"]].copy()
    df = target.copy()
    baseline_specs = {
        "route_last": ("route", "last"),
        "route_avg3": ("route", "avg3"),
        "route_median3": ("route", "median3"),
        "route_weighted631": ("route", "weighted631"),
        "commodity_avg3": ("commodity", "avg3"),
        "commodity_median3": ("commodity", "median3"),
        "distance_median3": ("distance_band", "median3"),
        "cluster_median3": ("cluster", "median3"),
    }
    for name, (level, method) in baseline_specs.items():
        pred = bottomup_pred(history, target, target_year, level, method).rename(columns={"pred": name})
        df = df.merge(pred, on=ROUTE, how="left")
    df = df.merge(route_history_features(history, target_year, target), on=ROUTE, how="left")
    df = df.merge(concentration_features(history, target_year, target), on=ROUTE, how="left")
    df["base_pred"] = df["commodity_median3"]
    df["baseline_spread"] = df[["route_avg3", "route_median3", "commodity_avg3", "commodity_median3", "cluster_median3"]].std(axis=1).fillna(0.0)
    df["commodity_minus_route_median"] = df["commodity_median3"] - df["route_median3"]
    df["cluster_minus_commodity"] = df["cluster_median3"] - df["commodity_median3"]
    return df.fillna(0.0)


def rolling_train_dataset(train: pd.DataFrame) -> pd.DataFrame:
    years = sorted(train["year"].unique())
    lo = min(years)
    frames = []
    for target_year in years:
        if target_year - 5 < lo:
            continue
        target = route_target(train, target_year)
        if target.empty:
            continue
        frames.append(make_dataset(train[train["year"] <= target_year], target, target_year))
    return pd.concat(frames, ignore_index=True)


def preprocess_for(linear: bool, feature_cols: list[str]) -> ColumnTransformer:
    categorical = ["origin", "destination"]
    numeric = [col for col in feature_cols if col not in categorical]
    numeric_step = StandardScaler() if linear else "passthrough"
    return ColumnTransformer(
        transformers=[
            ("num", numeric_step, numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ],
        remainder="drop",
    )


def model_specs(feature_cols: list[str]) -> dict[str, tuple[Pipeline, str]]:
    specs: dict[str, tuple[Pipeline, str]] = {
        "ridge_residual": (
            Pipeline([("prep", preprocess_for(True, feature_cols)), ("model", Ridge(alpha=50.0))]),
            "residual",
        ),
        "huber_residual": (
            Pipeline([("prep", preprocess_for(True, feature_cols)), ("model", HuberRegressor(alpha=5.0, epsilon=1.35, max_iter=300))]),
            "residual",
        ),
        "extratrees_residual": (
            Pipeline(
                [
                    ("prep", preprocess_for(False, feature_cols)),
                    (
                        "model",
                        ExtraTreesRegressor(
                            n_estimators=250,
                            max_depth=8,
                            min_samples_leaf=20,
                            random_state=RANDOM_STATE,
                            n_jobs=1,
                        ),
                    ),
                ]
            ),
            "residual",
        ),
        "rf_logratio": (
            Pipeline(
                [
                    ("prep", preprocess_for(False, feature_cols)),
                    (
                        "model",
                        RandomForestRegressor(
                            n_estimators=250,
                            max_depth=8,
                            min_samples_leaf=20,
                            random_state=RANDOM_STATE,
                            n_jobs=1,
                        ),
                    ),
                ]
            ),
            "logratio",
        ),
    }
    if LGBMRegressor is not None:
        specs["lgbm_residual"] = (
            Pipeline(
                [
                    ("prep", preprocess_for(False, feature_cols)),
                    (
                        "model",
                        LGBMRegressor(
                            n_estimators=250,
                            learning_rate=0.025,
                            num_leaves=15,
                            min_child_samples=60,
                            subsample=0.8,
                            colsample_bytree=0.8,
                            reg_lambda=10.0,
                            random_state=RANDOM_STATE,
                            n_jobs=1,
                            verbosity=-1,
                        ),
                    ),
                ]
            ),
            "residual",
        )
    if XGBRegressor is not None:
        specs["xgb_residual"] = (
            Pipeline(
                [
                    ("prep", preprocess_for(False, feature_cols)),
                    (
                        "model",
                        XGBRegressor(
                            n_estimators=200,
                            learning_rate=0.025,
                            max_depth=3,
                            min_child_weight=30,
                            subsample=0.8,
                            colsample_bytree=0.8,
                            reg_lambda=20.0,
                            objective="reg:squarederror",
                            random_state=RANDOM_STATE,
                            n_jobs=1,
                        ),
                    ),
                ]
            ),
            "residual",
        )
    return specs


def fit_predict(model: Pipeline, target_kind: str, train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, feature_cols: list[str]) -> tuple[np.ndarray, np.ndarray]:
    eps = 1e-6
    if target_kind == "logratio":
        y_train = np.log((train_df["target"].to_numpy(float) + eps) / (train_df["base_pred"].to_numpy(float) + eps))
        model.fit(train_df[feature_cols], y_train)
        val_raw = val_df["base_pred"].to_numpy(float) * np.exp(model.predict(val_df[feature_cols]))
        test_raw = test_df["base_pred"].to_numpy(float) * np.exp(model.predict(test_df[feature_cols]))
    else:
        y_train = train_df["target"].to_numpy(float) - train_df["base_pred"].to_numpy(float)
        model.fit(train_df[feature_cols], y_train)
        val_raw = val_df["base_pred"].to_numpy(float) + model.predict(val_df[feature_cols])
        test_raw = test_df["base_pred"].to_numpy(float) + model.predict(test_df[feature_cols])
    return np.maximum(val_raw, 0.0), np.maximum(test_raw, 0.0)


def choose_alpha(val_frames: list[pd.DataFrame], raw_preds: list[np.ndarray], experiment: str) -> tuple[float, list[dict]]:
    rows = []
    best_alpha, best_score = 0.0, np.inf
    for alpha in SHRINK_GRID:
        split_rows = []
        for split, frame, raw_pred in zip(SPLITS, val_frames, raw_preds):
            pred = (1.0 - alpha) * frame["base_pred"].to_numpy(float) + alpha * raw_pred
            split_rows.append({"split": split, **metrics(frame["target"], pred)})
        score = weighted_rmse(split_rows)
        rows.append({"experiment": experiment, "alpha": alpha, "val_weighted_rmse": score})
        if score < best_score:
            best_alpha, best_score = alpha, score
    return best_alpha, rows


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    metric_rows = []
    alpha_rows = []
    feature_rows = []

    train_frames, val_frames, test_frames = [], [], []
    for split in SPLITS:
        raw = load(split)
        train_df = rolling_train_dataset(raw["train"])
        val_year = int(raw["val"]["year"].iloc[0])
        test_year = int(raw["test"]["year"].iloc[0])
        val_df = make_dataset(raw["train"], raw["val"].rename(columns={"tons": "target"}), val_year)
        test_hist = pd.concat([raw["train"], raw["context"]], ignore_index=True)
        test_df = make_dataset(test_hist, raw["test"].rename(columns={"tons": "target"}), test_year)
        train_frames.append(train_df)
        val_frames.append(val_df)
        test_frames.append(test_df)

        for baseline in [
            "route_last",
            "route_avg3",
            "route_median3",
            "route_weighted631",
            "commodity_avg3",
            "commodity_median3",
            "distance_median3",
            "cluster_median3",
        ]:
            metric_rows.append({"experiment": baseline, "split": split, "dataset": "val", **metrics(val_df["target"], val_df[baseline])})
            metric_rows.append({"experiment": baseline, "split": split, "dataset": "test", **metrics(test_df["target"], test_df[baseline])})

    feature_cols = [col for col in train_frames[0].columns if col not in ["target"]]
    for col in feature_cols:
        feature_rows.append({"feature": col})

    for model_name, (model, target_kind) in model_specs(feature_cols).items():
        val_raw_preds, test_raw_preds = [], []
        for train_df, val_df, test_df in zip(train_frames, val_frames, test_frames):
            val_pred, test_pred = fit_predict(model, target_kind, train_df, val_df, test_df, feature_cols)
            val_raw_preds.append(val_pred)
            test_raw_preds.append(test_pred)
        alpha, rows = choose_alpha(val_frames, val_raw_preds, model_name)
        alpha_rows.extend(rows)
        print(f"{model_name}: selected alpha={alpha}")
        for split, val_df, val_raw, test_df, test_raw in zip(SPLITS, val_frames, val_raw_preds, test_frames, test_raw_preds):
            val_pred = (1.0 - alpha) * val_df["base_pred"].to_numpy(float) + alpha * val_raw
            test_pred = (1.0 - alpha) * test_df["base_pred"].to_numpy(float) + alpha * test_raw
            metric_rows.append({"experiment": model_name, "alpha": alpha, "split": split, "dataset": "val", **metrics(val_df["target"], val_pred)})
            metric_rows.append({"experiment": model_name, "alpha": alpha, "split": split, "dataset": "test", **metrics(test_df["target"], test_pred)})

    metric_df = pd.DataFrame(metric_rows)
    metric_df.to_csv(RESULT_ROOT / "split_metrics.csv", index=False)
    pd.DataFrame(alpha_rows).to_csv(RESULT_ROOT / "alpha_grid.csv", index=False)
    pd.DataFrame(feature_rows).to_csv(RESULT_ROOT / "feature_columns.csv", index=False)

    for dataset in ["val", "test"]:
        board = leaderboard(metric_df, dataset)
        board.to_csv(RESULT_ROOT / f"{dataset}_weighted_leaderboard.csv", index=False)
        print(f"\n{dataset} leaderboard")
        print(board.head(30).to_string(index=False))


if __name__ == "__main__":
    run()
