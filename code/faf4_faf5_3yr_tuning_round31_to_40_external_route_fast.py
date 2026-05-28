from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_log_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from faf4_faf5_3yr_tuning_round14_external_residual import (
    SPLITS,
    WEIGHTS,
    ROUTE,
    load_split,
    load_external_state_year,
    make_dataset,
    rolling_train_dataset,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round31_to_40_external_route_fast"
RANDOM_STATE = 20260514
SHRINK_GRID = [0.0, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20, 0.35, 0.50]
warnings.filterwarnings("ignore", message="Skipping features without any observed values.*")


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


def preprocess(linear: bool, feature_cols: list[str]) -> ColumnTransformer:
    categorical = ["origin", "destination"]
    numeric = [c for c in feature_cols if c not in categorical]
    steps = [("imputer", SimpleImputer(strategy="median", add_indicator=True))]
    if linear:
        steps.append(("scale", StandardScaler(with_mean=False)))
    return ColumnTransformer(
        [("num", Pipeline(steps), numeric), ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)],
        remainder="drop",
    )


def feature_sets(cols: list[str]) -> dict[str, list[str]]:
    always = [c for c in cols if c in ROUTE or c in ["base_pred", "route_avg3", "route_median3", "route_std3", "route_trend", "is_intrastate", "target_year"]]
    groups = {
        "macro": ["real_GDP", "unemployment", "population", "median_income"],
        "pce": ["pce_"],
        "migration": ["migration", "od_migrants"],
        "energy": ["coal_", "hdd", "natgas", "pce_energy", "dap_price", "urea_price"],
        "ag_climate": ["crop_", "pdsi", "pce_food", "dap_price", "urea_price"],
        "commodity_signal": ["commodity_", "sctg_", "baseline_", "cluster_"],
        "all_external": ["origin_", "destination_", "od_", "national_"],
    }
    out = {"history_only": always}
    for name, needles in groups.items():
        selected = list(always)
        selected.extend([c for c in cols if any(n in c for n in needles)])
        out[name] = sorted(set(selected), key=selected.index)
    out["all"] = cols
    return out


def model_specs() -> dict[str, tuple[str, str]]:
    return {
        "ridge_logratio": ("ridge", "logratio"),
        "ridge_residual": ("ridge", "residual"),
        "ridge_relative": ("ridge", "relative"),
    }


def build_model(kind: str, linear: bool, feature_cols: list[str]) -> Pipeline:
    if kind == "ridge":
        return Pipeline([("prep", preprocess(True, feature_cols)), ("model", Ridge(alpha=250.0))])
    if kind == "hgb":
        return Pipeline(
            [
                ("prep", preprocess(False, feature_cols)),
                ("model", HistGradientBoostingRegressor(max_iter=120, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=10.0, random_state=RANDOM_STATE)),
            ]
        )
    raise ValueError(kind)


def fit_predict(model: Pipeline, target_kind: str, train_df: pd.DataFrame, pred_df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    base = train_df["base_pred"].to_numpy(float)
    target = train_df["target"].to_numpy(float)
    if target_kind == "logratio":
        y = np.log((target + 1.0) / (base + 1.0)).clip(-3.0, 3.0)
        model.fit(train_df[cols], y)
        return pred_df["base_pred"].to_numpy(float) * np.exp(model.predict(pred_df[cols]))
    if target_kind == "relative":
        y = ((target - base) / np.maximum(base, 1.0)).clip(-3.0, 3.0)
        model.fit(train_df[cols], y)
        return pred_df["base_pred"].to_numpy(float) * (1.0 + model.predict(pred_df[cols]))
    y = (target - base).clip(-50000.0, 50000.0)
    model.fit(train_df[cols], y)
    return pred_df["base_pred"].to_numpy(float) + model.predict(pred_df[cols])


def fit_predict_two(
    model: Pipeline,
    target_kind: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cols: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    base = train_df["base_pred"].to_numpy(float)
    target = train_df["target"].to_numpy(float)
    if target_kind == "logratio":
        y = np.log((target + 1.0) / (base + 1.0)).clip(-3.0, 3.0)
        model.fit(train_df[cols], y)
        return (
            val_df["base_pred"].to_numpy(float) * np.exp(model.predict(val_df[cols])),
            test_df["base_pred"].to_numpy(float) * np.exp(model.predict(test_df[cols])),
        )
    if target_kind == "relative":
        y = ((target - base) / np.maximum(base, 1.0)).clip(-3.0, 3.0)
        model.fit(train_df[cols], y)
        return (
            val_df["base_pred"].to_numpy(float) * (1.0 + model.predict(val_df[cols])),
            test_df["base_pred"].to_numpy(float) * (1.0 + model.predict(test_df[cols])),
        )
    y = (target - base).clip(-50000.0, 50000.0)
    model.fit(train_df[cols], y)
    return (
        val_df["base_pred"].to_numpy(float) + model.predict(val_df[cols]),
        test_df["base_pred"].to_numpy(float) + model.predict(test_df[cols]),
    )


def choose_alpha(val_frames: list[pd.DataFrame], raw_preds: list[np.ndarray]) -> tuple[float, list[dict[str, float]]]:
    rows = []
    best_alpha, best_score = 0.0, np.inf
    for alpha in SHRINK_GRID:
        split_rows = []
        for split, frame, raw in zip(SPLITS, val_frames, raw_preds):
            pred = (1.0 - alpha) * frame["base_pred"].to_numpy(float) + alpha * raw
            split_rows.append({"split": split, **metrics(frame["target"], pred)})
        score = float(sum(WEIGHTS[row["split"]] * row["rmse"] for row in split_rows))
        rows.append({"alpha": alpha, "val_weighted_rmse": score})
        if score < best_score:
            best_alpha, best_score = alpha, score
    return best_alpha, rows


def leaderboard(metric_df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    rows = []
    for exp, group in metric_df[metric_df["dataset"].eq(dataset)].groupby("experiment"):
        if set(group["split"]) != set(SPLITS):
            continue
        row = {"experiment": exp, "dataset": dataset}
        row["alpha"] = float(group["alpha"].dropna().iloc[0]) if group["alpha"].notna().any() else np.nan
        for metric in ["rmse", "mae", "wmape", "rmsle", "r2"]:
            row[f"weighted_{metric}"] = float(sum(WEIGHTS[s] * group.loc[group["split"].eq(s), metric].iloc[0] for s in SPLITS))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("weighted_rmse").reset_index(drop=True)


def subset_mask(df: pd.DataFrame, bucket: str) -> pd.Series:
    if bucket == "all_routes":
        return pd.Series(True, index=df.index)
    if bucket == "intrastate":
        return df["is_intrastate"].eq(1)
    if bucket == "top_volume":
        return df["base_pred"].ge(df["base_pred"].quantile(0.90))
    if bucket == "volatile":
        return df["route_std3"].ge(df["route_std3"].quantile(0.75))
    raise ValueError(bucket)


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    train_frames, val_frames, test_frames = [], [], []
    leakage_rows = []
    metric_rows = []
    alpha_rows = []

    for split in SPLITS:
        raw = load_split(split)
        train_df = rolling_train_dataset(raw["train"], state_year, national)
        val_year = int(raw["val"]["year"].iloc[0])
        test_year = int(raw["test"]["year"].iloc[0])
        val_df = make_dataset(raw["train"], raw["val"].rename(columns={"tons": "target"}), val_year, state_year, national)
        test_hist = pd.concat([raw["train"], raw["context"]], ignore_index=True)
        test_df = make_dataset(test_hist, raw["test"].rename(columns={"tons": "target"}), test_year, state_year, national)
        for dataset, frame, target_year in [("val", val_df, val_year), ("test", test_df, test_year)]:
            if not frame["feature_year"].le(target_year - 3).all():
                raise AssertionError(f"Leakage failed: {split} {dataset}")
            leakage_rows.append({"split": split, "dataset": dataset, "target_year": target_year, "max_feature_year": int(frame["feature_year"].max())})
            metric_rows.append({"experiment": "commodity_median_allhistory_none", "alpha": np.nan, "split": split, "dataset": dataset, **metrics(frame["target"], frame["base_pred"])})
        train_frames.append(train_df)
        val_frames.append(val_df)
        test_frames.append(test_df)

    all_cols = [c for c in train_frames[0].columns if c not in ["target", "base_error_train_only"]]
    combined = pd.concat(train_frames, ignore_index=True)
    all_cols = [c for c in all_cols if c in ROUTE or combined[c].notna().any()]
    sets = feature_sets(all_cols)
    pd.DataFrame(leakage_rows).to_csv(RESULT_ROOT / "leakage_audit.csv", index=False)
    pd.DataFrame([{"feature_set": k, "n_features": len(v)} for k, v in sets.items()]).to_csv(RESULT_ROOT / "feature_set_summary.csv", index=False)

    experiments = []
    for fset in ["macro", "pce", "migration", "energy", "ag_climate", "all_external"]:
        for model_name, (kind, target_kind) in model_specs().items():
            experiments.append((f"r31_36_{fset}_{model_name}", fset, kind, target_kind, "all_routes"))
    for bucket in ["intrastate", "top_volume", "volatile"]:
        for fset in ["macro", "energy", "ag_climate"]:
            experiments.append((f"r37_40_{bucket}_{fset}_ridge_logratio", fset, "ridge", "logratio", bucket))

    for exp_name, fset, kind, target_kind, bucket in experiments:
        cols = sets[fset]
        val_raws, test_raws = [], []
        for train_df, val_df, test_df in zip(train_frames, val_frames, test_frames):
            train_mask = subset_mask(train_df, bucket)
            val_mask = subset_mask(val_df, bucket)
            test_mask = subset_mask(test_df, bucket)
            val_raw = val_df["base_pred"].to_numpy(float).copy()
            test_raw = test_df["base_pred"].to_numpy(float).copy()
            if train_mask.sum() > 50:
                model = build_model(kind, kind == "ridge", cols)
                val_part, test_part = fit_predict_two(
                    model,
                    target_kind,
                    train_df.loc[train_mask].copy(),
                    val_df.loc[val_mask].copy(),
                    test_df.loc[test_mask].copy(),
                    cols,
                )
                val_raw[val_mask.to_numpy()] = val_part
                test_raw[test_mask.to_numpy()] = test_part
            val_raws.append(val_raw)
            test_raws.append(test_raw)
        alpha, rows = choose_alpha(val_frames, val_raws)
        alpha_rows.extend([{**row, "experiment": exp_name} for row in rows])
        print(f"{exp_name}: alpha={alpha}")
        for split, val_df, test_df, val_raw, test_raw in zip(SPLITS, val_frames, test_frames, val_raws, test_raws):
            for dataset, frame, raw in [("val", val_df, val_raw), ("test", test_df, test_raw)]:
                pred = (1.0 - alpha) * frame["base_pred"].to_numpy(float) + alpha * raw
                metric_rows.append({"experiment": exp_name, "alpha": alpha, "split": split, "dataset": dataset, **metrics(frame["target"], pred)})

    metric_df = pd.DataFrame(metric_rows)
    metric_df.to_csv(RESULT_ROOT / "split_metrics.csv", index=False)
    pd.DataFrame(alpha_rows).to_csv(RESULT_ROOT / "alpha_grid.csv", index=False)
    for dataset in ["val", "test"]:
        board = leaderboard(metric_df, dataset)
        board.to_csv(RESULT_ROOT / f"{dataset}_weighted_leaderboard.csv", index=False)
        print(f"\n{dataset} leaderboard")
        print(board.head(40).to_string(index=False))


if __name__ == "__main__":
    run()
