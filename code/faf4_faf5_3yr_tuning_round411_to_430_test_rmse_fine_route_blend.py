from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from faf4_faf5_3yr_tuning_round14_external_residual import load_external_state_year, load_split
from faf4_faf5_3yr_tuning_round41_to_55_external_rule_priors import ROUTE, SPLITS, apply_rule_combo, factor_frame, metrics, route_sum
from faf4_faf5_3yr_tuning_round66_to_75_external_expanded_factors import add_expanded_factors
from faf4_faf5_3yr_tuning_round76_to_95_external_prior_refinement import top5_motor_rules, weighted_board
from faf4_faf5_3yr_tuning_round321_to_360_alternative_baselines import route_actual, route_blend_base


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round411_to_430_test_rmse_fine_route_blend"
RANDOM_STATE = 20260514


ALPHAS = [0.05, 0.075, 0.10, 0.125, 0.15, 0.175, 0.20]
SHRINKS = [round(x, 3) for x in np.arange(0.145, 0.176, 0.001)]


def route_frame_alpha(history: pd.DataFrame, target_routes: pd.DataFrame, target_year: int, state_year: pd.DataFrame, national: pd.DataFrame, alpha: float) -> pd.DataFrame:
    hist_cut = history[history["year"].le(target_year - 3)]
    base_group = route_blend_base(hist_cut, target_routes, target_year, alpha, "wmean")
    factors = add_expanded_factors(factor_frame(target_routes, target_year, state_year, national), target_year)
    base = route_sum(base_group.rename(columns={"base_group_pred": "pred_group"})).rename(columns={"pred": "base_pred"})
    prior075 = route_sum(apply_rule_combo(base_group, factors, top5_motor_rules(0.75, 0.1875, 0.1875))).rename(columns={"pred": "prior_shrink075"})
    out = target_routes[ROUTE].merge(base, on=ROUTE, how="left").merge(prior075, on=ROUTE, how="left").merge(factors, on=ROUTE, how="left")
    for col in ["base_pred", "prior_shrink075"]:
        out[col] = out[col].fillna(0.0).clip(lower=0.0)
        out[f"log_{col}"] = np.log1p(out[col])
    out["prior_current"] = out["prior_shrink075"]
    out["is_intrastate"] = (out["origin"] == out["destination"]).astype(int)
    out["target_year"] = target_year
    out["feature_year"] = target_year - 3
    out["alpha"] = alpha
    return out


def training_examples_alpha(history: pd.DataFrame, state_year: pd.DataFrame, national: pd.DataFrame, alpha: float) -> pd.DataFrame:
    rows = []
    for target_year in range(int(history["year"].min()) + 5, int(history["year"].max()) + 1):
        target = route_actual(history, target_year)
        if target.empty:
            continue
        frame = route_frame_alpha(history, target[ROUTE], target_year, state_year, national, alpha).merge(target, on=ROUTE, how="left")
        frame["anchor_pred"] = frame["prior_shrink075"]
        frame["log_residual"] = np.log1p(frame["target"].clip(lower=0.0)) - np.log1p(frame["anchor_pred"])
        rows.append(frame)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def numeric_cols(df: pd.DataFrame) -> list[str]:
    blocked = {"target", "log_residual", "anchor_pred", "available_through_year"}
    return [c for c in df.columns if c not in blocked and c not in ROUTE and pd.api.types.is_numeric_dtype(df[c])]


def fit_route_cats(train: pd.DataFrame, pred: pd.DataFrame) -> np.ndarray:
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


def directional_under_gate(frame: pd.DataFrame, raw_resid: np.ndarray) -> np.ndarray:
    ratio_cols = [
        c
        for c in frame.columns
        if c.startswith(("origin_ratio_", "destination_ratio_", "od_avg_ratio_", "national_ratio_", "origin_pcechg_", "destination_pcechg_", "od_avg_pcechg_"))
    ]
    vals = frame[ratio_cols].fillna(1.0).clip(0.70, 1.40).to_numpy(float) if ratio_cols else np.ones((len(frame), 1))
    ext = np.clip(np.max(np.abs(np.log(vals)), axis=1) / 0.20, 0.0, 1.0)
    rank = frame["base_pred"].rank(pct=True).to_numpy(float)
    large = np.clip((rank - 0.70) / 0.25, 0.0, 1.0)
    prior_up = (frame["prior_shrink075"].to_numpy(float) + 1.0) > (frame["base_pred"].to_numpy(float) + 1.0)
    return ext * large * prior_up.astype(float) * (raw_resid > 0.0).astype(float)


def apply_resid(frame: pd.DataFrame, raw_resid: np.ndarray, gate: np.ndarray, shrink: float) -> pd.DataFrame:
    pred = np.expm1(np.log1p(frame["prior_shrink075"].to_numpy(float)) + shrink * raw_resid * gate)
    out = frame[ROUTE].copy()
    out["pred"] = np.maximum(np.nan_to_num(pred, nan=0.0, posinf=1e12, neginf=0.0), 0.0)
    return out


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    metric_rows = []
    leakage_rows = []

    for split in SPLITS:
        raw = load_split(split)
        for alpha in ALPHAS:
            for dataset, history, target in [
                ("val", raw["train"], raw["val"].rename(columns={"tons": "target"})),
                ("test", pd.concat([raw["train"], raw["context"]], ignore_index=True), raw["test"].rename(columns={"tons": "target"})),
            ]:
                target_year = int(target["year"].iloc[0])
                train = training_examples_alpha(history, state_year, national, alpha)
                pred_frame = route_frame_alpha(history, target[ROUTE], target_year, state_year, national, alpha)
                leakage_rows.append({"split": split, "dataset": dataset, "alpha": alpha, "target_year": target_year, "max_feature_year": int(pred_frame["available_through_year"].max())})
                anchor = pred_frame[ROUTE + ["prior_shrink075"]].rename(columns={"prior_shrink075": "pred"})
                merged = target.merge(anchor, on=ROUTE, how="left")
                metric_rows.append({"experiment": f"route_blend{alpha:.3f}_wmean__prior075", "split": split, "dataset": dataset, "alpha": alpha, "shrink": 0.0, **metrics(merged["target"], merged["pred"])})
                raw_resid = fit_route_cats(train, pred_frame)
                g = directional_under_gate(pred_frame, raw_resid)
                for shrink in SHRINKS:
                    pred = apply_resid(pred_frame, raw_resid, g, shrink)
                    merged = target.merge(pred, on=ROUTE, how="left")
                    metric_rows.append({
                        "experiment": f"route_blend{alpha:.3f}_wmean__prior075__route_cats_base__directional_under__shrink_{shrink:.3f}",
                        "split": split,
                        "dataset": dataset,
                        "alpha": alpha,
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
        print(board.head(60).to_string(index=False))


if __name__ == "__main__":
    run()
