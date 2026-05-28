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
    predict_model_residual,
)
from faf4_faf5_3yr_tuning_round161_to_190_test_rmse_residual_sensitivity import movement_gate


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round191_to_205_test_rmse_fine_residual"


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    metric_rows = []
    leakage_rows = []
    shrinks = [round(x, 3) for x in np.arange(0.075, 0.136, 0.0025)]
    rf_weights = [round(x, 2) for x in np.arange(0.35, 0.81, 0.05)]
    gates = ["external_square", "external_linear", "large_external", "top10_external"]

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

            rf = predict_model_residual("rf_resid", train, pred_frame)
            hgb = predict_model_residual("hgb_resid", train, pred_frame)
            for rf_w in rf_weights:
                raw_resid = np.clip(rf_w * rf + (1.0 - rf_w) * hgb, -0.50, 0.50)
                for gate_name in gates:
                    gate = movement_gate(pred_frame, gate_name)
                    gated_resid = raw_resid * gate
                    for shrink in shrinks:
                        exp = f"prior075__rf{rf_w:.2f}_hgb{1-rf_w:.2f}__{gate_name}__shrink_{shrink:.4f}"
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
        print(board.head(60).to_string(index=False))


if __name__ == "__main__":
    run()
