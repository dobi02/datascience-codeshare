from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from lightgbm import LGBMRegressor
except Exception as exc:  # pragma: no cover
    raise SystemExit("lightgbm is required for this experiment") from exc

from faf4_faf5_3yr_tuning_round14_external_residual import load_external_state_year, load_split
from faf4_faf5_3yr_tuning_round41_to_55_external_rule_priors import ROUTE, SPLITS, metrics
from faf4_faf5_3yr_tuning_round76_to_95_external_prior_refinement import weighted_board
from faf4_faf5_3yr_tuning_round121_to_135_external_meta_forecast import route_frame, training_examples
from faf4_faf5_3yr_tuning_round136_to_160_external_residual_correction import ANCHORS, add_residual_targets, apply_log_residual
from faf4_faf5_3yr_tuning_round161_to_190_test_rmse_residual_sensitivity import movement_gate


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round231_to_260_lightgbm_residual_refinement"
RANDOM_STATE = 20260514


@dataclass(frozen=True)
class LgbSpec:
    name: str
    n_estimators: int
    learning_rate: float
    num_leaves: int
    max_depth: int
    min_child_samples: int
    reg_alpha: float
    reg_lambda: float
    subsample: float
    colsample_bytree: float
    clip: float
    weight_power: float
    with_route_cats: bool


SPECS = [
    LgbSpec("base_numeric", 180, 0.025, 15, 4, 45, 1.0, 8.0, 0.75, 0.80, 0.50, 0.50, False),
    LgbSpec("more_trees_slow", 280, 0.015, 15, 4, 45, 1.0, 8.0, 0.80, 0.80, 0.50, 0.50, False),
    LgbSpec("shallower_regularized", 220, 0.020, 7, 3, 70, 2.0, 12.0, 0.85, 0.75, 0.50, 0.50, False),
    LgbSpec("larger_leaves", 180, 0.025, 31, 5, 55, 1.0, 10.0, 0.75, 0.80, 0.50, 0.50, False),
    LgbSpec("top_weighted", 180, 0.025, 15, 4, 45, 1.0, 8.0, 0.75, 0.80, 0.50, 0.65, False),
    LgbSpec("light_weighted", 180, 0.025, 15, 4, 45, 1.0, 8.0, 0.75, 0.80, 0.50, 0.35, False),
    LgbSpec("wide_clip", 180, 0.025, 15, 4, 45, 1.0, 8.0, 0.75, 0.80, 0.75, 0.50, False),
    LgbSpec("route_cats_base", 180, 0.025, 15, 4, 45, 1.0, 8.0, 0.75, 0.80, 0.50, 0.50, True),
    LgbSpec("route_cats_regularized", 220, 0.018, 15, 4, 70, 2.0, 14.0, 0.85, 0.75, 0.50, 0.50, True),
    LgbSpec("route_cats_top_weighted", 180, 0.025, 15, 4, 55, 1.0, 10.0, 0.75, 0.80, 0.50, 0.65, True),
]


def numeric_cols(df: pd.DataFrame) -> list[str]:
    blocked = {"target", "log_target", "log_residual", "relative_residual", "residual_weight", "available_through_year"}
    return [
        col
        for col in df.columns
        if col not in blocked and col not in ROUTE and pd.api.types.is_numeric_dtype(df[col])
    ]


def design(train: pd.DataFrame, pred: pd.DataFrame, with_route_cats: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    nums = numeric_cols(train)
    if with_route_cats:
        combined = pd.concat([train[nums + ROUTE], pred[nums + ROUTE]], ignore_index=True)
        combined[nums] = combined[nums].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        X = pd.get_dummies(combined, columns=ROUTE, dummy_na=False)
    else:
        combined = pd.concat([train[nums], pred[nums]], ignore_index=True)
        X = combined.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return X.iloc[: len(train)].copy(), X.iloc[len(train) :].copy()


def fit_lgb(spec: LgbSpec, train: pd.DataFrame, pred: pd.DataFrame) -> np.ndarray:
    X_train, X_pred = design(train, pred, spec.with_route_cats)
    y = train["log_residual"].clip(-spec.clip, spec.clip).to_numpy(float)
    weights = np.power(np.maximum(train["target"].to_numpy(float), 1.0), spec.weight_power)
    model = LGBMRegressor(
        n_estimators=spec.n_estimators,
        learning_rate=spec.learning_rate,
        num_leaves=spec.num_leaves,
        max_depth=spec.max_depth,
        min_child_samples=spec.min_child_samples,
        subsample=spec.subsample,
        colsample_bytree=spec.colsample_bytree,
        reg_alpha=spec.reg_alpha,
        reg_lambda=spec.reg_lambda,
        objective="regression",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=-1,
    )
    model.fit(X_train, y, sample_weight=weights)
    return np.clip(model.predict(X_pred), -0.50, 0.50)


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    shrinks = [round(x, 3) for x in np.arange(0.055, 0.121, 0.005)]
    metric_rows = []
    leakage_rows = []
    prediction_cache: dict[tuple[str, str, str], np.ndarray] = {}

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
                raw_resid = fit_lgb(spec, train, pred_frame)
                raw_by_name[spec.name] = raw_resid
                prediction_cache[(split, dataset, spec.name)] = raw_resid

            ensembles = {
                "ens_base_slow_shallow": ["base_numeric", "more_trees_slow", "shallower_regularized"],
                "ens_base_larger_top": ["base_numeric", "larger_leaves", "top_weighted"],
                "ens_route_cats": ["route_cats_base", "route_cats_regularized", "route_cats_top_weighted"],
                "ens_all_numeric": ["base_numeric", "more_trees_slow", "shallower_regularized", "larger_leaves", "top_weighted", "light_weighted"],
                "ens_all": [spec.name for spec in SPECS],
            }
            for name, members in ensembles.items():
                raw_by_name[name] = np.mean([raw_by_name[m] for m in members], axis=0)

            gate = movement_gate(pred_frame, "external_square")
            for name, raw_resid in raw_by_name.items():
                gated = np.clip(raw_resid, -0.50, 0.50) * gate
                for shrink in shrinks:
                    exp = f"prior075__lgb_refine_{name}__external_square__shrink_{shrink:.3f}"
                    pred = apply_log_residual(pred_frame, "anchor_pred", gated, shrink, exp)
                    merged = target.merge(pred, on=ROUTE, how="left")
                    metric_rows.append({"experiment": exp, "split": split, "dataset": dataset, "shrink": shrink, **metrics(merged["target"], merged["pred"])})

    metric_df = pd.DataFrame(metric_rows)
    metric_df.to_csv(RESULT_ROOT / "split_metrics.csv", index=False)
    pd.DataFrame(leakage_rows).to_csv(RESULT_ROOT / "leakage_audit.csv", index=False)
    pd.DataFrame([spec.__dict__ for spec in SPECS]).to_csv(RESULT_ROOT / "lightgbm_specs.csv", index=False)
    for dataset in ["val", "test"]:
        board = weighted_board(metric_df, dataset)
        board.to_csv(RESULT_ROOT / f"{dataset}_weighted_leaderboard.csv", index=False)
        print(f"\n{dataset} leaderboard")
        print(board.head(60).to_string(index=False))


if __name__ == "__main__":
    run()
