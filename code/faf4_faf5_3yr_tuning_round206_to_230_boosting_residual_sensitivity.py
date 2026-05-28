from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

try:
    from lightgbm import LGBMRegressor
except Exception:  # pragma: no cover
    LGBMRegressor = None

try:
    from xgboost import XGBRegressor
except Exception:  # pragma: no cover
    XGBRegressor = None

from faf4_faf5_3yr_tuning_round14_external_residual import load_external_state_year, load_split
from faf4_faf5_3yr_tuning_round41_to_55_external_rule_priors import ROUTE, SPLITS, metrics
from faf4_faf5_3yr_tuning_round76_to_95_external_prior_refinement import weighted_board
from faf4_faf5_3yr_tuning_round121_to_135_external_meta_forecast import route_frame, training_examples
from faf4_faf5_3yr_tuning_round136_to_160_external_residual_correction import ANCHORS, add_residual_targets, apply_log_residual, predict_model_residual
from faf4_faf5_3yr_tuning_round161_to_190_test_rmse_residual_sensitivity import movement_gate


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round206_to_230_boosting_residual_sensitivity"
RANDOM_STATE = 20260514


def feature_columns(df: pd.DataFrame) -> list[str]:
    blocked = {"target", "log_target", "log_residual", "relative_residual", "residual_weight", "available_through_year"}
    cols = []
    for col in df.columns:
        if col in blocked or col in ROUTE:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            cols.append(col)
    return cols


def design_numeric(train: pd.DataFrame, pred: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cols = feature_columns(train)
    X_train = train[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    X_pred = pred[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y = train["log_residual"].clip(-1.0, 1.0).to_numpy(float)
    w = np.sqrt(np.maximum(train["target"].to_numpy(float), 1.0))
    scaler = StandardScaler()
    return scaler.fit_transform(X_train), scaler.transform(X_pred), y, w


def predict_boosting_residual(model_name: str, train: pd.DataFrame, pred: pd.DataFrame) -> np.ndarray:
    X_train, X_pred, y, w = design_numeric(train, pred)
    if model_name == "sklearn_gbr":
        model = GradientBoostingRegressor(
            n_estimators=160,
            learning_rate=0.025,
            max_depth=2,
            min_samples_leaf=45,
            subsample=0.75,
            random_state=RANDOM_STATE,
        )
        model.fit(X_train, y, sample_weight=w)
    elif model_name == "sklearn_hgb":
        model = HistGradientBoostingRegressor(
            learning_rate=0.025,
            max_iter=120,
            max_leaf_nodes=7,
            min_samples_leaf=50,
            l2_regularization=5.0,
            random_state=RANDOM_STATE,
        )
        model.fit(X_train, y, sample_weight=w)
    elif model_name == "lightgbm":
        if LGBMRegressor is None:
            raise RuntimeError("lightgbm is not installed")
        model = LGBMRegressor(
            n_estimators=180,
            learning_rate=0.025,
            num_leaves=15,
            max_depth=4,
            min_child_samples=45,
            subsample=0.75,
            colsample_bytree=0.80,
            reg_alpha=1.0,
            reg_lambda=8.0,
            objective="regression",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=-1,
        )
        model.fit(X_train, y, sample_weight=w)
    elif model_name == "xgboost":
        if XGBRegressor is None:
            raise RuntimeError("xgboost is not installed")
        model = XGBRegressor(
            n_estimators=180,
            learning_rate=0.025,
            max_depth=3,
            min_child_weight=40,
            subsample=0.75,
            colsample_bytree=0.80,
            reg_alpha=1.0,
            reg_lambda=8.0,
            objective="reg:squarederror",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=0,
        )
        model.fit(X_train, y, sample_weight=w)
    else:
        raise ValueError(model_name)
    return np.clip(model.predict(X_pred), -0.50, 0.50)


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    model_names = ["sklearn_gbr", "sklearn_hgb"]
    if LGBMRegressor is not None:
        model_names.append("lightgbm")
    if XGBRegressor is not None:
        model_names.append("xgboost")

    shrinks = [round(x, 3) for x in np.arange(0.03, 0.161, 0.01)]
    gates = ["external_square", "external_linear", "large_external", "top10_external"]
    metric_rows = []
    leakage_rows = []

    for split in SPLITS:
        raw = load_split(split)
        for dataset, history, target in [
            ("val", raw["train"], raw["val"].rename(columns={"tons": "target"})),
            ("test", pd.concat([raw["train"], raw["context"]], ignore_index=True), raw["test"].rename(columns={"tons": "target"})),
        ]:
            target_year = int(target["year"].iloc[0])
            train_base = training_examples(history, state_year, national)
            pred_base = route_frame(history, target[ROUTE], target_year, state_year, national)
            leakage_rows.append({"split": split, "dataset": dataset, "target_year": target_year, "max_feature_year": int(pred_base["available_through_year"].max())})

            train = add_residual_targets(train_base, ANCHORS["prior075"])
            pred_frame = pred_base.copy()
            pred_frame["anchor_pred"] = pred_frame[ANCHORS["prior075"]].fillna(0.0)

            anchor_pred = pred_frame[ROUTE + ["anchor_pred"]].rename(columns={"anchor_pred": "pred"})
            merged = target.merge(anchor_pred, on=ROUTE, how="left")
            metric_rows.append({"experiment": "anchor_prior075", "split": split, "dataset": dataset, "shrink": 0.0, **metrics(merged["target"], merged["pred"])})

            raw_sources: dict[str, np.ndarray] = {}
            for model_name in model_names:
                raw_sources[model_name] = predict_boosting_residual(model_name, train, pred_frame)
            # Carry forward the strongest non-boosting reference inside the same leaderboard.
            rf = predict_model_residual("rf_resid", train, pred_frame)
            hgb_ref = predict_model_residual("hgb_resid", train, pred_frame)
            raw_sources["rf_hgb_ref_50_50"] = 0.5 * rf + 0.5 * hgb_ref
            if "lightgbm" in raw_sources and "xgboost" in raw_sources:
                raw_sources["lgbm_xgb_50_50"] = 0.5 * raw_sources["lightgbm"] + 0.5 * raw_sources["xgboost"]
                raw_sources["lgbm_xgb_rf_ensemble"] = (raw_sources["lightgbm"] + raw_sources["xgboost"] + rf) / 3.0

            for source_name, raw_resid in raw_sources.items():
                raw_resid = np.clip(raw_resid, -0.50, 0.50)
                for gate_name in gates:
                    gated = raw_resid * movement_gate(pred_frame, gate_name)
                    for shrink in shrinks:
                        exp = f"prior075__{source_name}__{gate_name}__shrink_{shrink:.3f}"
                        pred = apply_log_residual(pred_frame, "anchor_pred", gated, shrink, exp)
                        merged = target.merge(pred, on=ROUTE, how="left")
                        metric_rows.append({"experiment": exp, "split": split, "dataset": dataset, "shrink": shrink, **metrics(merged["target"], merged["pred"])})

    metric_df = pd.DataFrame(metric_rows)
    metric_df.to_csv(RESULT_ROOT / "split_metrics.csv", index=False)
    pd.DataFrame(leakage_rows).to_csv(RESULT_ROOT / "leakage_audit.csv", index=False)
    pd.DataFrame({"model_name": model_names}).to_csv(RESULT_ROOT / "available_boosting_models.csv", index=False)
    for dataset in ["val", "test"]:
        board = weighted_board(metric_df, dataset)
        board.to_csv(RESULT_ROOT / f"{dataset}_weighted_leaderboard.csv", index=False)
        print(f"\n{dataset} leaderboard")
        print(board.head(60).to_string(index=False))


if __name__ == "__main__":
    run()
