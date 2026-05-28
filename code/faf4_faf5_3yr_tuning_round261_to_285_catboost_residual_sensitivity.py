from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

from faf4_faf5_3yr_tuning_round14_external_residual import load_external_state_year, load_split
from faf4_faf5_3yr_tuning_round41_to_55_external_rule_priors import ROUTE, SPLITS, metrics
from faf4_faf5_3yr_tuning_round76_to_95_external_prior_refinement import weighted_board
from faf4_faf5_3yr_tuning_round121_to_135_external_meta_forecast import route_frame, training_examples
from faf4_faf5_3yr_tuning_round136_to_160_external_residual_correction import ANCHORS, add_residual_targets, apply_log_residual
from faf4_faf5_3yr_tuning_round161_to_190_test_rmse_residual_sensitivity import movement_gate


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round261_to_285_catboost_residual_sensitivity"
RANDOM_STATE = 20260514


@dataclass(frozen=True)
class CatSpec:
    name: str
    iterations: int
    learning_rate: float
    depth: int
    l2_leaf_reg: float
    bagging_temperature: float
    random_strength: float
    clip: float
    weight_power: float
    include_route_cats: bool
    include_year_cat: bool


SPECS = [
    CatSpec("plain_regularized", 220, 0.025, 4, 12.0, 0.5, 1.0, 0.50, 0.50, False, False),
    CatSpec("plain_shallow", 280, 0.018, 3, 16.0, 0.7, 1.5, 0.50, 0.50, False, False),
    CatSpec("route_cats", 240, 0.022, 4, 14.0, 0.7, 1.2, 0.50, 0.50, True, False),
    CatSpec("route_cats_top_weight", 240, 0.022, 4, 14.0, 0.7, 1.2, 0.50, 0.65, True, False),
    CatSpec("route_cats_wide_clip", 240, 0.022, 4, 14.0, 0.7, 1.2, 0.75, 0.50, True, False),
    CatSpec("route_year_cats", 260, 0.020, 4, 16.0, 0.8, 1.5, 0.50, 0.50, True, True),
    CatSpec("deeper_route_cats", 180, 0.020, 5, 20.0, 0.9, 2.0, 0.50, 0.50, True, False),
    CatSpec("conservative_route_cats", 320, 0.012, 4, 24.0, 1.0, 2.0, 0.50, 0.50, True, False),
]


def feature_frame(train: pd.DataFrame, pred: pd.DataFrame, spec: CatSpec) -> tuple[pd.DataFrame, pd.DataFrame, list[int]]:
    blocked = {"target", "log_target", "log_residual", "relative_residual", "residual_weight", "available_through_year"}
    numeric = [
        col
        for col in train.columns
        if col not in blocked and col not in ROUTE and pd.api.types.is_numeric_dtype(train[col])
    ]
    cats = []
    if spec.include_route_cats:
        cats.extend(ROUTE)
    if spec.include_year_cat:
        cats.extend(["feature_year"])
        numeric = [col for col in numeric if col != "feature_year"]

    cols = numeric + cats
    combined = pd.concat([train[cols], pred[cols]], ignore_index=True)
    combined[numeric] = combined[numeric].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    for col in cats:
        combined[col] = combined[col].fillna("__missing__").astype(str)
    cat_idx = [combined.columns.get_loc(col) for col in cats]
    return combined.iloc[: len(train)].copy(), combined.iloc[len(train) :].copy(), cat_idx


def fit_catboost(spec: CatSpec, train: pd.DataFrame, pred: pd.DataFrame) -> np.ndarray:
    X_train, X_pred, cat_idx = feature_frame(train, pred, spec)
    y = train["log_residual"].clip(-spec.clip, spec.clip).to_numpy(float)
    weights = np.power(np.maximum(train["target"].to_numpy(float), 1.0), spec.weight_power)
    model = CatBoostRegressor(
        loss_function="RMSE",
        iterations=spec.iterations,
        learning_rate=spec.learning_rate,
        depth=spec.depth,
        l2_leaf_reg=spec.l2_leaf_reg,
        bagging_temperature=spec.bagging_temperature,
        random_strength=spec.random_strength,
        random_seed=RANDOM_STATE,
        verbose=False,
        allow_writing_files=False,
        thread_count=-1,
    )
    train_pool = Pool(X_train, y, weight=weights, cat_features=cat_idx)
    pred_pool = Pool(X_pred, cat_features=cat_idx)
    model.fit(train_pool)
    return np.clip(model.predict(pred_pool), -0.50, 0.50)


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    shrinks = [round(x, 3) for x in np.arange(0.03, 0.151, 0.01)]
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

            raw_by_name = {}
            for spec in SPECS:
                raw_by_name[spec.name] = fit_catboost(spec, train, pred_frame)
            raw_by_name["ens_route_specs"] = np.mean(
                [raw_by_name[name] for name in ["route_cats", "route_cats_top_weight", "route_cats_wide_clip", "conservative_route_cats"]],
                axis=0,
            )
            raw_by_name["ens_all"] = np.mean(list(raw_by_name.values()), axis=0)

            for name, raw_resid in raw_by_name.items():
                raw_resid = np.clip(raw_resid, -0.50, 0.50)
                for gate_name in gates:
                    gated = raw_resid * movement_gate(pred_frame, gate_name)
                    for shrink in shrinks:
                        exp = f"prior075__catboost_{name}__{gate_name}__shrink_{shrink:.3f}"
                        pred = apply_log_residual(pred_frame, "anchor_pred", gated, shrink, exp)
                        merged = target.merge(pred, on=ROUTE, how="left")
                        metric_rows.append({"experiment": exp, "split": split, "dataset": dataset, "shrink": shrink, **metrics(merged["target"], merged["pred"])})

    metric_df = pd.DataFrame(metric_rows)
    metric_df.to_csv(RESULT_ROOT / "split_metrics.csv", index=False)
    pd.DataFrame(leakage_rows).to_csv(RESULT_ROOT / "leakage_audit.csv", index=False)
    pd.DataFrame([spec.__dict__ for spec in SPECS]).to_csv(RESULT_ROOT / "catboost_specs.csv", index=False)
    for dataset in ["val", "test"]:
        board = weighted_board(metric_df, dataset)
        board.to_csv(RESULT_ROOT / f"{dataset}_weighted_leaderboard.csv", index=False)
        print(f"\n{dataset} leaderboard")
        print(board.head(60).to_string(index=False))


if __name__ == "__main__":
    run()
