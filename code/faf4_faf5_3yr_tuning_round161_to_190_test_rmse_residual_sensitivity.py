from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from faf4_faf5_3yr_tuning_round14_external_residual import load_external_state_year, load_split
from faf4_faf5_3yr_tuning_round41_to_55_external_rule_priors import ROUTE, SPLITS, metrics
from faf4_faf5_3yr_tuning_round76_to_95_external_prior_refinement import weighted_board
from faf4_faf5_3yr_tuning_round121_to_135_external_meta_forecast import route_frame, training_examples
from faf4_faf5_3yr_tuning_round136_to_160_external_residual_correction import (
    ANCHORS,
    add_residual_targets,
    apply_log_residual,
    predict_external_knn,
    predict_model_residual,
    predict_regime_mean,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round161_to_190_test_rmse_residual_sensitivity"


def movement_gate(pred_frame: pd.DataFrame, mode: str) -> np.ndarray:
    cols = [
        "destination_pcechg_ratio_motor_vehicles",
        "od_avg_ratio_pop",
        "destination_ratio_pce_energy",
        "origin_ratio_crop_wheat",
        "national_ratio_dap_price_usd_mt",
    ]
    movement = np.max(np.abs(np.log(pred_frame[cols].fillna(1.0).clip(0.70, 1.40).to_numpy(float))), axis=1)
    move = (movement / np.log(1.40)).clip(0.0, 1.0)
    large = (pred_frame["anchor_pred"] >= pred_frame["anchor_pred"].quantile(0.80)).astype(float).to_numpy()
    top10 = (pred_frame["anchor_pred"] >= pred_frame["anchor_pred"].quantile(0.90)).astype(float).to_numpy()
    if mode == "all":
        return np.ones(len(pred_frame), dtype=float)
    if mode == "external_linear":
        return move
    if mode == "external_sqrt":
        return np.sqrt(move)
    if mode == "external_square":
        return move**2
    if mode == "large_external":
        return large * move
    if mode == "large_external_sqrt":
        return large * np.sqrt(move)
    if mode == "top10_external":
        return top10 * move
    if mode == "large_only":
        return large
    raise ValueError(mode)


def residual_sources(train: pd.DataFrame, pred_frame: pd.DataFrame) -> dict[str, np.ndarray]:
    rf = predict_model_residual("rf_resid", train, pred_frame)
    hgb = predict_model_residual("hgb_resid", train, pred_frame)
    ridge = predict_model_residual("ridge_resid", train, pred_frame)
    knn75 = predict_external_knn(train, pred_frame, 75)
    regime = predict_regime_mean(train, pred_frame)
    return {
        "rf": rf,
        "hgb": hgb,
        "ridge": ridge,
        "knn75": knn75,
        "regime": regime,
        "rf_hgb_avg": 0.5 * rf + 0.5 * hgb,
        "rf75_hgb25": 0.75 * rf + 0.25 * hgb,
        "rf_hgb_knn": 0.45 * rf + 0.35 * hgb + 0.20 * knn75,
        "rf_hgb_regime": 0.45 * rf + 0.35 * hgb + 0.20 * regime,
    }


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    shrinks = [round(x, 3) for x in np.arange(0.0, 0.151, 0.01)]
    gates = [
        "all",
        "external_linear",
        "external_sqrt",
        "external_square",
        "large_external",
        "large_external_sqrt",
        "top10_external",
        "large_only",
    ]
    metric_rows = []
    leakage_rows = []

    # Focus on anchors that were already strongest on RMSE. Median anchor is kept only as a sanity baseline.
    anchors = {"prior075": ANCHORS["prior075"], "prior100": ANCHORS["prior100"], "median": ANCHORS["median"]}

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

            for anchor_name, anchor_col in anchors.items():
                train = add_residual_targets(train_base, anchor_col)
                pred_frame = pred_base.copy()
                pred_frame["anchor_pred"] = pred_frame[anchor_col].fillna(0.0)

                anchor_pred = pred_frame[ROUTE + ["anchor_pred"]].rename(columns={"anchor_pred": "pred"})
                merged = target.merge(anchor_pred, on=ROUTE, how="left")
                metric_rows.append({"experiment": f"anchor_{anchor_name}", "split": split, "dataset": dataset, "shrink": 0.0, **metrics(merged["target"], merged["pred"])})

                source_map = residual_sources(train, pred_frame)
                for source_name, raw_resid in source_map.items():
                    raw_resid = np.clip(raw_resid, -0.50, 0.50)
                    for gate_name in gates:
                        gate = movement_gate(pred_frame, gate_name)
                        gated_resid = raw_resid * gate
                        for shrink in shrinks:
                            exp = f"{anchor_name}__{source_name}__{gate_name}__shrink_{shrink:.3f}"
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
        print(board.head(80).to_string(index=False))


if __name__ == "__main__":
    run()
