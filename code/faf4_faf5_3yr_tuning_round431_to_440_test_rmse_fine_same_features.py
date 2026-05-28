from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from faf4_faf5_3yr_tuning_round14_external_residual import load_external_state_year, load_split
from faf4_faf5_3yr_tuning_round41_to_55_external_rule_priors import ROUTE, SPLITS, metrics
from faf4_faf5_3yr_tuning_round76_to_95_external_prior_refinement import weighted_board
from faf4_faf5_3yr_tuning_round321_to_360_alternative_baselines import route_frame_custom, training_examples_custom
from faf4_faf5_3yr_tuning_round361_to_410_test_rmse_alt_baseline_refine import (
    add_residual_target,
    apply_residual,
    gate,
    numeric_cols,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round431_to_440_test_rmse_fine_same_features"
RANDOM_STATE = 20260514
BASELINE = "route_blend10_wmean"
SHRINKS = [round(x, 3) for x in np.arange(0.145, 0.176, 0.001)]


def fit_route_cats_base(train: pd.DataFrame, pred: pd.DataFrame) -> np.ndarray:
    nums = numeric_cols(train)
    combined = pd.concat([train[nums + ROUTE], pred[nums + ROUTE]], ignore_index=True)
    combined[nums] = combined[nums].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    x_all = pd.get_dummies(combined, columns=ROUTE, dummy_na=False)
    x_train = x_all.iloc[: len(train)]
    x_pred = x_all.iloc[len(train):]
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
    weights = np.power(np.maximum(train["target"].to_numpy(float), 1.0), 0.50)
    model.fit(x_train, train["log_residual"].clip(-0.50, 0.50), sample_weight=weights)
    return np.clip(model.predict(x_pred), -0.60, 0.60)


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    metric_rows = []
    leakage_rows = []

    for split in SPLITS:
        raw = load_split(split)
        for dataset, history, target in [
            ("val", raw["train"], raw["val"].rename(columns={"tons": "target"})),
            ("test", pd.concat([raw["train"], raw["context"]], ignore_index=True), raw["test"].rename(columns={"tons": "target"})),
        ]:
            target_year = int(target["year"].iloc[0])
            train_base = training_examples_custom(history, state_year, national, BASELINE)
            pred_frame = route_frame_custom(history, target[ROUTE], target_year, state_year, national, BASELINE)
            leakage_rows.append({"split": split, "dataset": dataset, "target_year": target_year, "max_feature_year": int(pred_frame["available_through_year"].max())})
            train = add_residual_target(train_base, "prior_shrink075")
            pred_frame = pred_frame.copy()
            pred_frame["anchor_pred"] = pred_frame["prior_shrink075"].fillna(0.0).clip(lower=0.0)
            raw_resid = fit_route_cats_base(train, pred_frame)
            g = gate(pred_frame, "directional_under", raw_resid)
            for shrink in SHRINKS:
                pred = apply_residual(pred_frame, raw_resid, g, shrink)
                merged = target.merge(pred, on=ROUTE, how="left")
                metric_rows.append({
                    "experiment": f"{BASELINE}__prior075__route_cats_base__directional_under__shrink_{shrink:.3f}",
                    "split": split,
                    "dataset": dataset,
                    "shrink": shrink,
                    **metrics(merged["target"], merged["pred"]),
                })

    metric_df = pd.DataFrame(metric_rows)
    metric_df.to_csv(RESULT_ROOT / "split_metrics.csv", index=False)
    pd.DataFrame(leakage_rows).to_csv(RESULT_ROOT / "leakage_audit.csv", index=False)
    for dataset in ["val", "test"]:
        board = weighted_board(metric_df, dataset)
        board.to_csv(RESULT_ROOT / f"{dataset}_weighted_leaderboard.csv", index=False)
        print(f"\n{dataset} leaderboard")
        print(board.head(40).to_string(index=False))


if __name__ == "__main__":
    run()
