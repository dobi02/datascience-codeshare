from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from faf4_faf5_3yr_tuning_round14_external_residual import load_external_state_year, load_split
from faf4_faf5_3yr_tuning_round41_to_55_external_rule_priors import ROUTE, SPLITS, metrics
from faf4_faf5_3yr_tuning_round76_to_95_external_prior_refinement import weighted_board
from faf4_faf5_3yr_tuning_round121_to_135_external_meta_forecast import route_frame, training_examples


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round136_to_160_external_residual_correction"
RANDOM_STATE = 20260514


ANCHORS = {
    "median": "base_pred",
    "prior075": "prior_shrink075",
    "prior100": "prior_current",
}


def add_residual_targets(train: pd.DataFrame, anchor: str) -> pd.DataFrame:
    out = train.copy()
    out["anchor_pred"] = out[anchor].fillna(0.0)
    out["log_residual"] = np.log1p(out["target"]) - np.log1p(out["anchor_pred"])
    out["relative_residual"] = (out["target"] - out["anchor_pred"]) / np.maximum(out["anchor_pred"], 100.0)
    out["residual_weight"] = np.sqrt(np.maximum(out["target"], 1.0))
    return out


def feature_columns(df: pd.DataFrame) -> list[str]:
    blocked = {"target", "log_target", "log_residual", "relative_residual", "residual_weight", "available_through_year"}
    cols = []
    for col in df.columns:
        if col in blocked or col in ROUTE:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            cols.append(col)
    return cols


def aligned_numeric(train: pd.DataFrame, pred: pd.DataFrame, cols: list[str]) -> tuple[np.ndarray, np.ndarray]:
    X_train = train[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(float)
    X_pred = pred[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(float)
    return X_train, X_pred


def apply_log_residual(pred_frame: pd.DataFrame, anchor: str, log_resid: np.ndarray, shrink: float, name: str) -> pd.DataFrame:
    out = pred_frame[ROUTE].copy()
    base = pred_frame[anchor].fillna(0.0).to_numpy(float)
    out["pred"] = np.maximum(base * np.exp(shrink * np.clip(log_resid, -0.50, 0.50)), 0.0)
    out["experiment"] = name
    return out


def regime_key(frame: pd.DataFrame) -> pd.Series:
    base_bucket = pd.qcut(np.log1p(frame["anchor_pred"]).rank(method="first"), 5, labels=False, duplicates="drop").fillna(0).astype(int)
    motor = pd.cut(frame["destination_pcechg_ratio_motor_vehicles"].fillna(1.0), [-np.inf, 0.98, 1.02, np.inf], labels=["motor_down", "motor_flat", "motor_up"])
    pop = pd.cut(frame["od_avg_ratio_pop"].fillna(1.0), [-np.inf, 0.995, 1.01, np.inf], labels=["pop_down", "pop_flat", "pop_up"])
    energy = pd.cut(frame["destination_ratio_pce_energy"].fillna(1.0), [-np.inf, 0.98, 1.02, np.inf], labels=["energy_down", "energy_flat", "energy_up"])
    intra = np.where(frame["is_intrastate"].eq(1), "intra", "inter")
    return intra.astype(str) + "_b" + base_bucket.astype(str) + "_" + motor.astype(str) + "_" + pop.astype(str) + "_" + energy.astype(str)


def predict_regime_mean(train: pd.DataFrame, pred: pd.DataFrame, min_n: int = 8) -> np.ndarray:
    train = train.copy()
    pred = pred.copy()
    train["_regime"] = regime_key(train)
    pred["_regime"] = regime_key(pred)
    stats = train.groupby("_regime")["log_residual"].agg(["mean", "count"])
    global_mean = float(np.average(train["log_residual"], weights=train["residual_weight"]))
    pred_mean = pred["_regime"].map(stats["mean"]).fillna(global_mean)
    pred_count = pred["_regime"].map(stats["count"]).fillna(0.0)
    shrink = pred_count / (pred_count + min_n)
    return (shrink * pred_mean + (1.0 - shrink) * global_mean).to_numpy(float)


def predict_external_knn(train: pd.DataFrame, pred: pd.DataFrame, k: int) -> np.ndarray:
    cols = [
        c
        for c in feature_columns(train)
        if c.startswith(("ratio_", "origin_ratio", "destination_ratio", "od_avg_ratio", "national_ratio", "origin_pcechg", "destination_pcechg", "od_avg_pcechg"))
        or c
        in {
            "log_base_pred",
            "log_prior_current",
            "log_prior_shrink075",
            "prior_current_delta_log",
            "prior_shrink_delta_log",
            "is_intrastate",
        }
    ]
    X_train, X_pred = aligned_numeric(train, pred, cols)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_pred = scaler.transform(X_pred)
    nn = NearestNeighbors(n_neighbors=min(k, len(train)), metric="euclidean")
    nn.fit(X_train)
    dist, idx = nn.kneighbors(X_pred)
    weights = 1.0 / (dist + 1e-3)
    resid = train["log_residual"].to_numpy(float)[idx]
    return np.sum(weights * resid, axis=1) / np.sum(weights, axis=1)


def predict_model_residual(model_name: str, train: pd.DataFrame, pred: pd.DataFrame) -> np.ndarray:
    num_cols = feature_columns(train)
    cats = ["origin", "destination"]
    combined = pd.concat([train[num_cols + cats], pred[num_cols + cats]], ignore_index=True)
    combined[num_cols] = combined[num_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    X = pd.get_dummies(combined, columns=cats)
    X_train = X.iloc[: len(train)]
    X_pred = X.iloc[len(train) :]
    y = train["log_residual"].clip(-1.0, 1.0).to_numpy(float)
    w = train["residual_weight"].to_numpy(float)

    if model_name == "ridge_resid":
        scaler = StandardScaler(with_mean=False)
        model = Ridge(alpha=500.0)
        model.fit(scaler.fit_transform(X_train), y, sample_weight=w)
        raw = model.predict(scaler.transform(X_pred))
    elif model_name == "hgb_resid":
        model = HistGradientBoostingRegressor(
            learning_rate=0.025,
            max_iter=90,
            max_leaf_nodes=7,
            min_samples_leaf=60,
            l2_regularization=5.0,
            random_state=RANDOM_STATE,
        )
        model.fit(X_train, y, sample_weight=w)
        raw = model.predict(X_pred)
    elif model_name == "rf_resid":
        model = RandomForestRegressor(
            n_estimators=120,
            max_depth=8,
            min_samples_leaf=40,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        model.fit(X_train, y, sample_weight=w)
        raw = model.predict(X_pred)
    else:
        raise ValueError(model_name)
    return np.clip(raw, -0.50, 0.50)


def gated(raw: np.ndarray, pred_frame: pd.DataFrame, mode: str) -> np.ndarray:
    if mode == "all":
        return raw
    if mode == "large_route":
        gate = (pred_frame["anchor_pred"] >= pred_frame["anchor_pred"].quantile(0.80)).astype(float).to_numpy()
        return raw * gate
    if mode == "external_move":
        cols = [
            "destination_pcechg_ratio_motor_vehicles",
            "od_avg_ratio_pop",
            "destination_ratio_pce_energy",
            "origin_ratio_crop_wheat",
            "national_ratio_dap_price_usd_mt",
        ]
        movement = np.max(np.abs(np.log(pred_frame[cols].fillna(1.0).clip(0.70, 1.40).to_numpy(float))), axis=1)
        gate = (movement / np.log(1.40)).clip(0.0, 1.0)
        return raw * gate
    raise ValueError(mode)


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    metric_rows = []
    leakage_rows = []
    shrinks = [0.0, 0.05, 0.10, 0.20, 0.35, 0.50]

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

            for anchor_name, anchor_col in ANCHORS.items():
                train = add_residual_targets(train_base, anchor_col)
                pred_frame = pred_base.copy()
                pred_frame["anchor_pred"] = pred_frame[anchor_col].fillna(0.0)

                anchor_pred = pred_frame[ROUTE + ["anchor_pred"]].rename(columns={"anchor_pred": "pred"})
                merged = target.merge(anchor_pred, on=ROUTE, how="left")
                metric_rows.append({"experiment": f"anchor_{anchor_name}", "split": split, "dataset": dataset, "shrink": 0.0, **metrics(merged["target"], merged["pred"])})

                residual_sources = {
                    "regime_mean": predict_regime_mean(train, pred_frame),
                    "knn25_external": predict_external_knn(train, pred_frame, 25),
                    "knn75_external": predict_external_knn(train, pred_frame, 75),
                    "ridge_resid": predict_model_residual("ridge_resid", train, pred_frame),
                    "hgb_resid": predict_model_residual("hgb_resid", train, pred_frame),
                    "rf_resid": predict_model_residual("rf_resid", train, pred_frame),
                }
                for source_name, raw_resid in residual_sources.items():
                    for gate_name in ["all", "large_route", "external_move"]:
                        gated_resid = gated(raw_resid, pred_frame, gate_name)
                        for shrink in shrinks:
                            exp = f"{anchor_name}__{source_name}__{gate_name}__shrink_{shrink:.2f}"
                            pred = apply_log_residual(pred_frame, "anchor_pred", gated_resid, shrink, exp)
                            merged = target.merge(pred, on=ROUTE, how="left")
                            metric_rows.append({"experiment": exp, "split": split, "dataset": dataset, "shrink": shrink, **metrics(merged["target"], merged["pred"])})

    metric_df = pd.DataFrame(metric_rows)
    metric_df.to_csv(RESULT_ROOT / "split_metrics.csv", index=False)
    pd.DataFrame(leakage_rows).to_csv(RESULT_ROOT / "leakage_audit.csv", index=False)
    for dataset in ["val", "test"]:
        board = weighted_board(metric_df, dataset)
        board.to_csv(RESULT_ROOT / f"{dataset}_weighted_leaderboard.csv", index=False)
        print(f"\n{dataset} leaderboard")
        print(board.head(50).to_string(index=False))


if __name__ == "__main__":
    run()
