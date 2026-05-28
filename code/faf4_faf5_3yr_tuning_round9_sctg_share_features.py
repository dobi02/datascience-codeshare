from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from lightgbm import LGBMRegressor
except Exception:  # pragma: no cover - optional dependency
    LGBMRegressor = None

try:
    from xgboost import XGBRegressor
except Exception:  # pragma: no cover - optional dependency
    XGBRegressor = None


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLIT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_fixed_year_splits"
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round9_sctg_share_features"
SPLITS = ["split_1", "split_2", "split_3"]
WEIGHTS = {"split_1": 0.2, "split_2": 0.3, "split_3": 0.5}
ROUTE = ["origin", "destination"]
SHRINK_GRID = [0.0, 0.1, 0.2, 0.35, 0.5, 0.7, 1.0]
RANDOM_STATE = 20260507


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
        for m in ["rmse", "mae", "wmape", "r2"]:
            row[f"weighted_{m}"] = float(sum(WEIGHTS[s] * group.loc[group["split"] == s, m].iloc[0] for s in SPLITS))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("weighted_rmse").reset_index(drop=True)


def route_target(history: pd.DataFrame, target_year: int) -> pd.DataFrame:
    part = history[history["year"] == target_year]
    return part.groupby(ROUTE, as_index=False)["tons"].sum().rename(columns={"tons": "target"})


def commodity_median3(history: pd.DataFrame, target: pd.DataFrame, target_year: int) -> pd.DataFrame:
    years = [year for year in [target_year - 5, target_year - 4, target_year - 3] if year >= 2017]
    table = (
        history.groupby(ROUTE + ["commodity", "year"], as_index=False)["tons"]
        .sum()
        .pivot_table(index=ROUTE + ["commodity"], columns="year", values="tons", fill_value=0, aggfunc="sum")
        .reindex(columns=years, fill_value=0)
    )
    pred_unit = table.median(axis=1) if len(years) else pd.Series(0.0, index=table.index)
    pred = pred_unit.groupby(level=ROUTE).sum().reset_index(name="base_pred")
    out = target[ROUTE + ["target"]].merge(pred, on=ROUTE, how="left")
    out["base_pred"] = out["base_pred"].fillna(0.0)
    return out


def history_table(history: pd.DataFrame, years: list[int]) -> pd.DataFrame:
    return (
        history.groupby(ROUTE + ["year"], as_index=False)["tons"]
        .sum()
        .pivot_table(index=ROUTE, columns="year", values="tons", fill_value=0, aggfunc="sum")
        .reindex(columns=years, fill_value=0)
    )


def entropy_from_shares(shares: np.ndarray) -> np.ndarray:
    clipped = np.clip(shares, 1e-12, 1.0)
    return -(clipped * np.log(clipped)).sum(axis=1)


def share_features(
    history: pd.DataFrame,
    target_year: int,
    commodities: list[str],
    mode: str,
) -> pd.DataFrame:
    years = [target_year - 5, target_year - 4, target_year - 3]
    hist = history[history["year"].isin(years)].copy()
    route_year = history_table(hist, years)
    feat = route_year.reset_index()
    feat = feat.rename(columns={years[0]: "tons_lag3", years[1]: "tons_lag2", years[2]: "tons_lag1"})
    lag_cols = ["tons_lag3", "tons_lag2", "tons_lag1"]
    feat["tons_avg3"] = feat[lag_cols].mean(axis=1)
    feat["tons_median3"] = feat[lag_cols].median(axis=1)
    feat["tons_max3"] = feat[lag_cols].max(axis=1)
    feat["tons_std3"] = feat[lag_cols].std(axis=1).fillna(0.0)
    feat["nonzero_years"] = (feat[lag_cols] > 0).sum(axis=1)
    feat["target_year"] = target_year

    by_comm = (
        hist.groupby(ROUTE + ["commodity", "year"], as_index=False)["tons"]
        .sum()
        .pivot_table(index=ROUTE + ["commodity"], columns="year", values="tons", fill_value=0, aggfunc="sum")
        .reindex(columns=years, fill_value=0)
    )
    comm_cube = []
    idx = route_year.index
    lag_names = ["lag3", "lag2", "lag1"]
    for year, lag_name in zip(years, lag_names):
        wide = by_comm[year].unstack("commodity", fill_value=0).reindex(index=idx, columns=commodities, fill_value=0)
        denom = route_year[year].replace(0, np.nan).to_numpy()[:, None]
        shares = np.nan_to_num(wide.to_numpy(float) / denom, nan=0.0, posinf=0.0, neginf=0.0)
        comm_cube.append(pd.DataFrame(shares, index=idx, columns=commodities))

        arr = np.sort(shares, axis=1)
        feat[f"sctg_active_{lag_name}"] = (wide.to_numpy(float) > 0).sum(axis=1)
        feat[f"sctg_entropy_{lag_name}"] = entropy_from_shares(shares)
        feat[f"sctg_top1_share_{lag_name}"] = arr[:, -1] if arr.shape[1] else 0.0
        feat[f"sctg_top3_share_{lag_name}"] = arr[:, -3:].sum(axis=1) if arr.shape[1] >= 3 else arr.sum(axis=1)

    share_lag3, share_lag2, share_lag1 = comm_cube
    share_avg = (share_lag3 + share_lag2 + share_lag1) / 3.0
    mix_shift = np.abs(share_lag1.to_numpy(float) - share_lag3.to_numpy(float)).sum(axis=1)
    feat["sctg_mix_shift_l1_lag1_lag3"] = mix_shift
    feat["sctg_active_avg3"] = feat[[f"sctg_active_{lag_name}" for lag_name in lag_names]].mean(axis=1)
    feat["sctg_entropy_avg3"] = feat[[f"sctg_entropy_{lag_name}" for lag_name in lag_names]].mean(axis=1)
    feat["sctg_top1_share_avg3"] = feat[[f"sctg_top1_share_{lag_name}" for lag_name in lag_names]].mean(axis=1)
    feat["sctg_top3_share_avg3"] = feat[[f"sctg_top3_share_{lag_name}" for lag_name in lag_names]].mean(axis=1)

    frames = [feat.set_index(ROUTE)]
    if mode in {"lag1", "full"}:
        frames.append(share_lag1.add_prefix("share_lag1__"))
    if mode in {"avg", "full"}:
        frames.append(share_avg.add_prefix("share_avg3__"))
    if mode in {"trend", "full"}:
        trend = share_lag1 - share_lag3
        frames.append(trend.add_prefix("share_trend__"))
    out = pd.concat(frames, axis=1).reset_index()
    return out


def cluster_share_features(history: pd.DataFrame, target_year: int) -> pd.DataFrame:
    tmp = history.copy()
    tmp["commodity"] = tmp["commodity"].map(cluster_for)
    return share_features(tmp, target_year, sorted(CLUSTERS) + ["other"], mode="full")


def train_years(raw_train: pd.DataFrame) -> list[int]:
    years = sorted(raw_train["year"].unique())
    lo, hi = min(years), max(years)
    return [year for year in years if year - 5 >= lo and year <= hi]


def make_dataset(
    history: pd.DataFrame,
    target: pd.DataFrame,
    target_year: int,
    commodities: list[str],
    feature_builder: Callable[[pd.DataFrame, int], pd.DataFrame],
) -> pd.DataFrame:
    base = commodity_median3(history, target, target_year)
    features = feature_builder(history, target_year)
    df = base.merge(features, on=ROUTE, how="left")
    df = df.fillna(0.0)
    return df


def make_split_training(
    raw_train: pd.DataFrame,
    commodities: list[str],
    feature_builder: Callable[[pd.DataFrame, int], pd.DataFrame],
) -> pd.DataFrame:
    frames = []
    for year in train_years(raw_train):
        target = route_target(raw_train, year)
        if target.empty:
            continue
        frames.append(make_dataset(raw_train[raw_train["year"] <= year], target, year, commodities, feature_builder))
    return pd.concat(frames, ignore_index=True)


def numeric_columns(df: pd.DataFrame) -> list[str]:
    return [col for col in df.columns if col not in ROUTE + ["target"] and pd.api.types.is_numeric_dtype(df[col])]


def model_specs() -> dict[str, object]:
    specs: dict[str, object] = {
        "ridge_residual": make_pipeline(StandardScaler(), Ridge(alpha=100.0)),
        "huber_residual": make_pipeline(StandardScaler(), HuberRegressor(alpha=10.0, epsilon=1.35, max_iter=300)),
        "extratrees_residual": ExtraTreesRegressor(
            n_estimators=500,
            max_depth=8,
            min_samples_leaf=20,
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
        "rf_logratio": RandomForestRegressor(
            n_estimators=400,
            max_depth=8,
            min_samples_leaf=20,
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
    }
    if LGBMRegressor is not None:
        specs["lgbm_residual"] = LGBMRegressor(
            n_estimators=300,
            learning_rate=0.025,
            num_leaves=15,
            min_child_samples=60,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=10.0,
            random_state=RANDOM_STATE,
            n_jobs=1,
            verbosity=-1,
        )
    if XGBRegressor is not None:
        specs["xgb_residual"] = XGBRegressor(
            n_estimators=250,
            learning_rate=0.025,
            max_depth=3,
            min_child_weight=30,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=20.0,
            objective="reg:squarederror",
            random_state=RANDOM_STATE,
            n_jobs=1,
        )
    return specs


def fit_predict_model(model, train_df, val_df, test_df, feature_cols, target_kind: str) -> tuple[np.ndarray, np.ndarray]:
    eps = 1e-6
    x_train = train_df[feature_cols].to_numpy(float)
    x_val = val_df[feature_cols].to_numpy(float)
    x_test = test_df[feature_cols].to_numpy(float)
    if target_kind == "logratio":
        y_train = np.log((train_df["target"].to_numpy(float) + eps) / (train_df["base_pred"].to_numpy(float) + eps))
        model.fit(x_train, y_train)
        val_raw = val_df["base_pred"].to_numpy(float) * np.exp(model.predict(x_val))
        test_raw = test_df["base_pred"].to_numpy(float) * np.exp(model.predict(x_test))
    else:
        y_train = train_df["target"].to_numpy(float) - train_df["base_pred"].to_numpy(float)
        model.fit(x_train, y_train)
        val_raw = val_df["base_pred"].to_numpy(float) + model.predict(x_val)
        test_raw = test_df["base_pred"].to_numpy(float) + model.predict(x_test)
    return np.maximum(val_raw, 0.0), np.maximum(test_raw, 0.0)


def choose_shrink(val_frames: list[pd.DataFrame], candidate_preds: list[np.ndarray], name: str) -> tuple[float, float, list[dict]]:
    rows = []
    best_alpha, best_score = 0.0, np.inf
    for alpha in SHRINK_GRID:
        split_rows = []
        for split, frame, raw_pred in zip(SPLITS, val_frames, candidate_preds):
            pred = (1.0 - alpha) * frame["base_pred"].to_numpy(float) + alpha * raw_pred
            split_rows.append({"split": split, **metrics(frame["target"], pred)})
        score = weighted_rmse(split_rows)
        rows.append({"experiment": name, "alpha": alpha, "val_weighted_rmse": score})
        if score < best_score:
            best_alpha, best_score = alpha, score
    return best_alpha, best_score, rows


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    raw_by_split = {split: load(split) for split in SPLITS}
    commodities_by_split = {
        split: sorted(raw_by_split[split]["train"].groupby("commodity")["tons"].sum().sort_values(ascending=False).index)
        for split in SPLITS
    }

    feature_sets: dict[str, Callable[[pd.DataFrame, int], pd.DataFrame]] = {}
    for mode in ["lag1", "avg", "trend", "full"]:
        feature_sets[f"sctg_share_{mode}"] = lambda history, target_year, mode=mode: share_features(
            history,
            target_year,
            sorted(history["commodity"].dropna().unique()),
            mode=mode,
        )
    feature_sets["sctg_cluster_share_full"] = cluster_share_features

    metric_rows = []
    shrink_rows = []
    feature_rows = []

    for feature_set, builder in feature_sets.items():
        train_frames, val_frames, test_frames = [], [], []
        for split in SPLITS:
            raw = raw_by_split[split]
            commodities = commodities_by_split[split]
            train_df = make_split_training(raw["train"], commodities, builder)
            val_year = int(raw["val"]["year"].iloc[0])
            test_year = int(raw["test"]["year"].iloc[0])
            val_df = make_dataset(raw["train"], raw["val"].rename(columns={"tons": "target"}), val_year, commodities, builder)
            test_hist = pd.concat([raw["train"], raw["context"]], ignore_index=True)
            test_df = make_dataset(test_hist, raw["test"].rename(columns={"tons": "target"}), test_year, commodities, builder)
            train_frames.append(train_df)
            val_frames.append(val_df)
            test_frames.append(test_df)

            metric_rows.append({"experiment": "commodity_median3", "feature_set": "baseline", "split": split, "dataset": "val", **metrics(val_df["target"], val_df["base_pred"])})
            metric_rows.append({"experiment": "commodity_median3", "feature_set": "baseline", "split": split, "dataset": "test", **metrics(test_df["target"], test_df["base_pred"])})

        for split, train_df in zip(SPLITS, train_frames):
            cols = numeric_columns(train_df)
            for col in cols:
                feature_rows.append({"feature_set": feature_set, "split": split, "feature": col})

        for model_name, model in model_specs().items():
            target_kind = "logratio" if model_name.endswith("logratio") else "residual"
            val_raw_preds, test_raw_preds = [], []
            for train_df, val_df, test_df in zip(train_frames, val_frames, test_frames):
                feature_cols = numeric_columns(train_df)
                val_pred, test_pred = fit_predict_model(model, train_df, val_df, test_df, feature_cols, target_kind)
                val_raw_preds.append(val_pred)
                test_raw_preds.append(test_pred)

            exp = f"{feature_set}_{model_name}"
            alpha, score, rows = choose_shrink(val_frames, val_raw_preds, exp)
            shrink_rows.extend(rows)
            for split, val_df, val_raw, test_df, test_raw in zip(SPLITS, val_frames, val_raw_preds, test_frames, test_raw_preds):
                val_pred = (1.0 - alpha) * val_df["base_pred"].to_numpy(float) + alpha * val_raw
                test_pred = (1.0 - alpha) * test_df["base_pred"].to_numpy(float) + alpha * test_raw
                metric_rows.append({"experiment": exp, "feature_set": feature_set, "alpha": alpha, "split": split, "dataset": "val", **metrics(val_df["target"], val_pred)})
                metric_rows.append({"experiment": exp, "feature_set": feature_set, "alpha": alpha, "split": split, "dataset": "test", **metrics(test_df["target"], test_pred)})
            print(f"{exp}: selected alpha={alpha}, val weighted RMSE={score:.4f}")

    metric_df = pd.DataFrame(metric_rows).drop_duplicates(subset=["experiment", "split", "dataset"])
    metric_df.to_csv(RESULT_ROOT / "split_metrics.csv", index=False)
    pd.DataFrame(shrink_rows).to_csv(RESULT_ROOT / "shrink_grid.csv", index=False)
    pd.DataFrame(feature_rows).drop_duplicates().to_csv(RESULT_ROOT / "feature_columns.csv", index=False)

    for dataset in ["val", "test"]:
        board = leaderboard(metric_df, dataset)
        board.to_csv(RESULT_ROOT / f"{dataset}_weighted_leaderboard.csv", index=False)
        print(f"\n{dataset} top 40")
        print(board.head(40).to_string(index=False))


if __name__ == "__main__":
    run()
