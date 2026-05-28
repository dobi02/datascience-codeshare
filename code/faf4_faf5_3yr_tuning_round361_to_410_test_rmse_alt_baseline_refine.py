from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from faf4_faf5_3yr_tuning_round14_external_residual import load_external_state_year, load_split
from faf4_faf5_3yr_tuning_round41_to_55_external_rule_priors import ROUTE, SPLITS, metrics
from faf4_faf5_3yr_tuning_round76_to_95_external_prior_refinement import weighted_board
from faf4_faf5_3yr_tuning_round321_to_360_alternative_baselines import (
    route_frame_custom,
    training_examples_custom,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round361_to_410_test_rmse_alt_baseline_refine"
RANDOM_STATE = 20260514


BASELINES = [
    "commodity_median3",
    "route_blend10_avg3",
    "route_blend20_avg3",
    "route_blend10_wmean",
    "group_blend10",
    "total_share_median",
]

ANCHORS = {
    "prior075": "prior_shrink075",
    "prior100": "prior_current",
}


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
    LgbSpec("wide_clip", 180, 0.025, 15, 4, 45, 1.0, 8.0, 0.75, 0.80, 0.75, 0.50, False),
    LgbSpec("wide_top_weighted", 180, 0.025, 15, 4, 45, 1.0, 8.0, 0.75, 0.80, 0.75, 0.65, False),
    LgbSpec("larger_wide", 180, 0.025, 31, 5, 55, 1.0, 10.0, 0.75, 0.80, 0.75, 0.50, False),
    LgbSpec("route_cats_base", 180, 0.025, 15, 4, 45, 1.0, 8.0, 0.75, 0.80, 0.50, 0.50, True),
    LgbSpec("route_cats_wide", 180, 0.025, 15, 4, 45, 1.0, 8.0, 0.75, 0.80, 0.75, 0.50, True),
    LgbSpec("route_cats_top", 180, 0.025, 15, 4, 55, 1.0, 10.0, 0.75, 0.80, 0.50, 0.65, True),
]


def numeric_cols(df: pd.DataFrame) -> list[str]:
    blocked = {
        "target",
        "log_target",
        "log_residual",
        "relative_residual",
        "residual_weight",
        "available_through_year",
    }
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
        x_all = pd.get_dummies(combined, columns=ROUTE, dummy_na=False)
    else:
        combined = pd.concat([train[nums], pred[nums]], ignore_index=True)
        x_all = combined.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return x_all.iloc[: len(train)].copy(), x_all.iloc[len(train):].copy()


def fit_lgb(spec: LgbSpec, train: pd.DataFrame, pred: pd.DataFrame) -> np.ndarray:
    x_train, x_pred = design(train, pred, spec.with_route_cats)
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
    model.fit(x_train, y, sample_weight=weights)
    return np.clip(model.predict(x_pred), -0.60, 0.60)


def add_residual_target(train: pd.DataFrame, anchor_col: str) -> pd.DataFrame:
    out = train.copy()
    out["anchor_pred"] = out[anchor_col].fillna(0.0).clip(lower=0.0)
    out["log_residual"] = np.log1p(out["target"].clip(lower=0.0)) - np.log1p(out["anchor_pred"])
    return out


def ratio_cols(frame: pd.DataFrame) -> list[str]:
    return [
        c
        for c in frame.columns
        if c.startswith(
            (
                "origin_ratio_",
                "destination_ratio_",
                "od_avg_ratio_",
                "national_ratio_",
                "origin_pcechg_",
                "destination_pcechg_",
                "od_avg_pcechg_",
            )
        )
    ]


def gate(frame: pd.DataFrame, name: str, raw_resid: np.ndarray) -> np.ndarray:
    cols = ratio_cols(frame)
    if cols:
        vals = frame[cols].fillna(1.0).clip(0.70, 1.40).to_numpy(float)
        move = np.max(np.abs(np.log(vals)), axis=1)
    else:
        move = np.zeros(len(frame))
    ext = np.clip(move / 0.20, 0.0, 1.0)
    rank = frame["base_pred"].rank(pct=True).to_numpy(float)
    large = np.clip((rank - 0.70) / 0.25, 0.0, 1.0)
    prior_up = (frame["prior_shrink075"].to_numpy(float) + 1.0) > (frame["base_pred"].to_numpy(float) + 1.0)
    model_up = raw_resid > 0.0
    if name == "external_square":
        return ext**2
    if name == "external_linear":
        return ext
    if name == "top_external":
        return ext * large
    if name == "directional_under":
        return ext * large * prior_up.astype(float) * model_up.astype(float)
    if name == "positive_top_external":
        return ext * large * model_up.astype(float)
    raise KeyError(name)


def apply_residual(pred_frame: pd.DataFrame, raw_resid: np.ndarray, g: np.ndarray, shrink: float) -> pd.DataFrame:
    anchor = pred_frame["anchor_pred"].to_numpy(float)
    pred = np.expm1(np.log1p(np.maximum(anchor, 0.0)) + shrink * raw_resid * g)
    out = pred_frame[ROUTE].copy()
    out["pred"] = np.maximum(np.nan_to_num(pred, nan=0.0, posinf=1e12, neginf=0.0), 0.0)
    return out


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    shrinks = [round(x, 3) for x in np.arange(0.060, 0.181, 0.005)]
    gate_names = ["external_square", "external_linear", "top_external", "directional_under", "positive_top_external"]
    metric_rows = []
    leakage_rows = []

    for split in SPLITS:
        raw = load_split(split)
        cases = [
            ("val", raw["train"], raw["val"].rename(columns={"tons": "target"})),
            ("test", pd.concat([raw["train"], raw["context"]], ignore_index=True), raw["test"].rename(columns={"tons": "target"})),
        ]
        for baseline in BASELINES:
            for dataset, history, target in cases:
                target_year = int(target["year"].iloc[0])
                pred_base = route_frame_custom(history, target[ROUTE], target_year, state_year, national, baseline)
                train_base = training_examples_custom(history, state_year, national, baseline)
                leakage_rows.append(
                    {
                        "split": split,
                        "dataset": dataset,
                        "baseline": baseline,
                        "target_year": target_year,
                        "max_feature_year": int(pred_base["available_through_year"].max()),
                    }
                )

                for anchor_name, anchor_col in ANCHORS.items():
                    train = add_residual_target(train_base, anchor_col)
                    pred_frame = pred_base.copy()
                    pred_frame["anchor_pred"] = pred_frame[anchor_col].fillna(0.0).clip(lower=0.0)
                    anchor_pred = pred_frame[ROUTE + ["anchor_pred"]].rename(columns={"anchor_pred": "pred"})
                    merged = target.merge(anchor_pred, on=ROUTE, how="left")
                    metric_rows.append(
                        {
                            "experiment": f"{baseline}__{anchor_name}",
                            "split": split,
                            "dataset": dataset,
                            "anchor": anchor_name,
                            "shrink": 0.0,
                            "gate": "none",
                            **metrics(merged["target"], merged["pred"]),
                        }
                    )

                    raw_by_name = {}
                    for spec in SPECS:
                        raw_by_name[spec.name] = fit_lgb(spec, train, pred_frame)
                    raw_by_name["ens_wide"] = np.mean(
                        [raw_by_name["wide_clip"], raw_by_name["wide_top_weighted"], raw_by_name["larger_wide"]],
                        axis=0,
                    )
                    raw_by_name["ens_route"] = np.mean(
                        [raw_by_name["route_cats_base"], raw_by_name["route_cats_wide"], raw_by_name["route_cats_top"]],
                        axis=0,
                    )
                    raw_by_name["ens_all"] = np.mean(list(raw_by_name.values()), axis=0)

                    for model_name, raw_resid in raw_by_name.items():
                        for gate_name in gate_names:
                            g = gate(pred_frame, gate_name, raw_resid)
                            for shrink in shrinks:
                                pred = apply_residual(pred_frame, raw_resid, g, shrink)
                                merged = target.merge(pred, on=ROUTE, how="left")
                                metric_rows.append(
                                    {
                                        "experiment": f"{baseline}__{anchor_name}__{model_name}__{gate_name}__shrink_{shrink:.3f}",
                                        "split": split,
                                        "dataset": dataset,
                                        "anchor": anchor_name,
                                        "shrink": shrink,
                                        "gate": gate_name,
                                        **metrics(merged["target"], merged["pred"]),
                                    }
                                )

    metric_df = pd.DataFrame(metric_rows)
    metric_df.to_csv(RESULT_ROOT / "split_metrics.csv", index=False)
    pd.DataFrame(leakage_rows).to_csv(RESULT_ROOT / "leakage_audit.csv", index=False)
    pd.DataFrame([spec.__dict__ for spec in SPECS]).to_csv(RESULT_ROOT / "lightgbm_specs.csv", index=False)
    for dataset in ["val", "test"]:
        board = weighted_board(metric_df, dataset)
        board.to_csv(RESULT_ROOT / f"{dataset}_weighted_leaderboard.csv", index=False)
        print(f"\n{dataset} leaderboard")
        print(board.head(80).to_string(index=False))


if __name__ == "__main__":
    run()
