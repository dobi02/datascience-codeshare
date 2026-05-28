from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline

from faf4_faf5_3yr_tuning_round10_residual_learning import (
    SPLITS,
    WEIGHTS,
    load,
    make_dataset,
    model_specs,
    rolling_train_dataset,
    route_target,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round11_residual_stabilized"
ROUTE = ["origin", "destination"]
SHRINK_GRID = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5]
EPS = 1e-6


def metrics(y, pred) -> dict[str, float]:
    y = np.asarray(y, float)
    pred = np.nan_to_num(np.asarray(pred, float), nan=0.0, posinf=1e9, neginf=0.0)
    pred = np.maximum(pred, 0.0)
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


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [col for col in df.columns if col != "target"]


def train_target(df: pd.DataFrame, target_kind: str) -> tuple[np.ndarray, dict[str, float]]:
    residual = df["target"].to_numpy(float) - df["base_pred"].to_numpy(float)
    base = df["base_pred"].to_numpy(float)
    params: dict[str, float] = {}
    if target_kind == "residual_clip_q95":
        cap = float(np.quantile(np.abs(residual), 0.95))
        params["cap"] = cap
        return np.clip(residual, -cap, cap), params
    if target_kind == "residual_clip_q90":
        cap = float(np.quantile(np.abs(residual), 0.90))
        params["cap"] = cap
        return np.clip(residual, -cap, cap), params
    if target_kind == "scaled_residual":
        return residual / np.sqrt(base + 1.0), params
    if target_kind == "relative_residual":
        return residual / (base + 100.0), params
    if target_kind == "signed_log_residual":
        return np.sign(residual) * np.log1p(np.abs(residual)), params
    if target_kind == "logratio_clip":
        y = np.log((df["target"].to_numpy(float) + EPS) / (base + EPS))
        cap = float(np.quantile(np.abs(y), 0.95))
        params["cap"] = cap
        return np.clip(y, -cap, cap), params
    raise ValueError(target_kind)


def inverse_prediction(df: pd.DataFrame, raw: np.ndarray, target_kind: str) -> np.ndarray:
    base = df["base_pred"].to_numpy(float)
    raw = np.nan_to_num(np.asarray(raw, float), nan=0.0, posinf=20.0, neginf=-20.0)
    if target_kind.startswith("residual_clip"):
        return base + raw
    if target_kind == "scaled_residual":
        return base + raw * np.sqrt(base + 1.0)
    if target_kind == "relative_residual":
        return base + raw * (base + 100.0)
    if target_kind == "signed_log_residual":
        raw = np.clip(raw, -12.0, 12.0)
        return base + np.sign(raw) * np.expm1(np.abs(raw))
    if target_kind == "logratio_clip":
        raw = np.clip(raw, -8.0, 8.0)
        return base * np.exp(raw)
    raise ValueError(target_kind)


def sample_weights(df: pd.DataFrame, mode: str) -> np.ndarray | None:
    base = df["base_pred"].to_numpy(float)
    if mode == "none":
        return None
    if mode == "sqrt_base":
        w = np.sqrt(base + 1.0)
    elif mode == "top_volume":
        threshold = np.quantile(base, 0.95)
        w = np.where(base >= threshold, 5.0, 1.0)
    elif mode == "intrastate":
        w = np.where(df["is_intrastate"].to_numpy(float) > 0, 3.0, 1.0)
    else:
        raise ValueError(mode)
    return w / np.mean(w)


def fit_raw(
    model: Pipeline,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cols: list[str],
    target_kind: str,
    weight_mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    y_train, _ = train_target(train_df, target_kind)
    weights = sample_weights(train_df, weight_mode)
    fit_kwargs = {"model__sample_weight": weights} if weights is not None else {}
    model.fit(train_df[cols], y_train, **fit_kwargs)
    val_raw = model.predict(val_df[cols])
    test_raw = model.predict(test_df[cols])
    return inverse_prediction(val_df, val_raw, target_kind), inverse_prediction(test_df, test_raw, target_kind)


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


def make_val_as_train_sample(raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    val_year = int(raw["val"]["year"].iloc[0])
    target = raw["val"].rename(columns={"tons": "target"})
    return make_dataset(raw["train"], target, val_year)


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    raw_by_split = {split: load(split) for split in SPLITS}

    train_frames, val_frames, test_frames, train_plus_val_frames = [], [], [], []
    metric_rows = []
    alpha_rows = []
    for split in SPLITS:
        raw = raw_by_split[split]
        train_df = rolling_train_dataset(raw["train"])
        val_year = int(raw["val"]["year"].iloc[0])
        test_year = int(raw["test"]["year"].iloc[0])
        val_df = make_dataset(raw["train"], raw["val"].rename(columns={"tons": "target"}), val_year)
        test_hist = pd.concat([raw["train"], raw["context"]], ignore_index=True)
        test_df = make_dataset(test_hist, raw["test"].rename(columns={"tons": "target"}), test_year)
        val_as_train = make_val_as_train_sample(raw)
        train_plus_val = pd.concat([train_df, val_as_train], ignore_index=True)

        train_frames.append(train_df)
        val_frames.append(val_df)
        test_frames.append(test_df)
        train_plus_val_frames.append(train_plus_val)

        for baseline in ["commodity_median3", "cluster_median3", "route_avg3", "route_last"]:
            metric_rows.append({"experiment": baseline, "split": split, "dataset": "val", **metrics(val_df["target"], val_df[baseline])})
            metric_rows.append({"experiment": baseline, "split": split, "dataset": "test", **metrics(test_df["target"], test_df[baseline])})

    cols = feature_columns(train_frames[0])
    base_specs = model_specs(cols)
    selected_specs = {
        "ridge": base_specs["ridge_residual"][0],
        "huber": base_specs["huber_residual"][0],
        "extratrees": base_specs["extratrees_residual"][0],
    }
    if "lgbm_residual" in base_specs:
        selected_specs["lgbm"] = base_specs["lgbm_residual"][0]
    if "xgb_residual" in base_specs:
        selected_specs["xgb"] = base_specs["xgb_residual"][0]

    target_kinds = [
        "residual_clip_q95",
        "residual_clip_q90",
        "scaled_residual",
        "relative_residual",
        "signed_log_residual",
        "logratio_clip",
    ]
    weight_modes = ["none", "sqrt_base", "top_volume", "intrastate"]

    selected_rows = []
    for target_kind in target_kinds:
        for weight_mode in weight_modes:
            for model_name, model in selected_specs.items():
                exp = f"{model_name}_{target_kind}_{weight_mode}"
                val_raw_preds, test_raw_preds = [], []
                for train_df, val_df, test_df in zip(train_frames, val_frames, test_frames):
                    val_pred, test_pred = fit_raw(clone(model), train_df, val_df, test_df, cols, target_kind, weight_mode)
                    val_raw_preds.append(val_pred)
                    test_raw_preds.append(test_pred)
                alpha, rows = choose_alpha(val_frames, val_raw_preds, exp)
                alpha_rows.extend(rows)
                selected_rows.append({"experiment": exp, "alpha": alpha})
                for split, val_df, val_raw, test_df, test_raw in zip(SPLITS, val_frames, val_raw_preds, test_frames, test_raw_preds):
                    val_pred = (1.0 - alpha) * val_df["base_pred"].to_numpy(float) + alpha * val_raw
                    test_pred = (1.0 - alpha) * test_df["base_pred"].to_numpy(float) + alpha * test_raw
                    metric_rows.append({"experiment": exp, "alpha": alpha, "split": split, "dataset": "val", **metrics(val_df["target"], val_pred)})
                    metric_rows.append({"experiment": exp, "alpha": alpha, "split": split, "dataset": "test", **metrics(test_df["target"], test_pred)})

                if alpha > 0:
                    test_refit_preds = []
                    for train_plus_val, test_df in zip(train_plus_val_frames, test_frames):
                        y_train, _ = train_target(train_plus_val, target_kind)
                        weights = sample_weights(train_plus_val, weight_mode)
                        fit_kwargs = {"model__sample_weight": weights} if weights is not None else {}
                        refit_model = clone(model)
                        refit_model.fit(train_plus_val[cols], y_train, **fit_kwargs)
                        raw_test = inverse_prediction(test_df, refit_model.predict(test_df[cols]), target_kind)
                        pred = (1.0 - alpha) * test_df["base_pred"].to_numpy(float) + alpha * raw_test
                        test_refit_preds.append(pred)
                    for split, test_df, pred in zip(SPLITS, test_frames, test_refit_preds):
                        metric_rows.append({"experiment": f"{exp}_refit_train_val", "alpha": alpha, "split": split, "dataset": "test", **metrics(test_df["target"], pred)})

    metric_df = pd.DataFrame(metric_rows)
    metric_df.to_csv(RESULT_ROOT / "split_metrics.csv", index=False)
    pd.DataFrame(alpha_rows).to_csv(RESULT_ROOT / "alpha_grid.csv", index=False)
    pd.DataFrame(selected_rows).to_csv(RESULT_ROOT / "selected_alpha.csv", index=False)
    pd.DataFrame({"feature": cols}).to_csv(RESULT_ROOT / "feature_columns.csv", index=False)

    for dataset in ["val", "test"]:
        board = leaderboard(metric_df, dataset)
        board.to_csv(RESULT_ROOT / f"{dataset}_weighted_leaderboard.csv", index=False)
        print(f"\n{dataset} leaderboard")
        print(board.head(40).to_string(index=False))


if __name__ == "__main__":
    run()
