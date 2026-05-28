from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from lightgbm import LGBMRegressor

from faf4_faf5_3yr_tuning_round14_external_residual import load_external_state_year, load_split
from faf4_faf5_3yr_tuning_round41_to_55_external_rule_priors import ROUTE, SPLITS, metrics
from faf4_faf5_3yr_tuning_round76_to_95_external_prior_refinement import weighted_board
from faf4_faf5_3yr_tuning_round121_to_135_external_meta_forecast import route_frame, training_examples
from faf4_faf5_3yr_tuning_round136_to_160_external_residual_correction import ANCHORS, add_residual_targets, apply_log_residual
from faf4_faf5_3yr_tuning_round161_to_190_test_rmse_residual_sensitivity import movement_gate


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round286_to_320_feature_engineered_residual"
RANDOM_STATE = 20260514


REGION = {
    "Connecticut": "Northeast", "Maine": "Northeast", "Massachusetts": "Northeast", "New Hampshire": "Northeast",
    "Rhode Island": "Northeast", "Vermont": "Northeast", "New Jersey": "Northeast", "New York": "Northeast",
    "Pennsylvania": "Northeast",
    "Illinois": "Midwest", "Indiana": "Midwest", "Michigan": "Midwest", "Ohio": "Midwest", "Wisconsin": "Midwest",
    "Iowa": "Midwest", "Kansas": "Midwest", "Minnesota": "Midwest", "Missouri": "Midwest", "Nebraska": "Midwest",
    "North Dakota": "Midwest", "South Dakota": "Midwest",
    "Delaware": "South", "Florida": "South", "Georgia": "South", "Maryland": "South", "North Carolina": "South",
    "South Carolina": "South", "Virginia": "South", "District of Columbia": "South", "West Virginia": "South",
    "Alabama": "South", "Kentucky": "South", "Mississippi": "South", "Tennessee": "South", "Arkansas": "South",
    "Louisiana": "South", "Oklahoma": "South", "Texas": "South",
    "Arizona": "West", "Colorado": "West", "Idaho": "West", "Montana": "West", "Nevada": "West",
    "New Mexico": "West", "Utah": "West", "Wyoming": "West", "Alaska": "West", "California": "West",
    "Hawaii": "West", "Oregon": "West", "Washington": "West",
}


def add_engineered_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["origin_region"] = out["origin"].map(REGION).fillna("Other")
    out["destination_region"] = out["destination"].map(REGION).fillna("Other")
    out["same_region"] = (out["origin_region"] == out["destination_region"]).astype(int)
    out["region_pair"] = out["origin_region"] + "_to_" + out["destination_region"]

    for col in ["base_pred", "prior_current", "prior_shrink075"]:
        out[f"log_{col}"] = np.log1p(out[col].fillna(0.0))
    out["prior075_ratio"] = (out["prior_shrink075"] + 1.0) / (out["base_pred"] + 1.0)
    out["prior100_ratio"] = (out["prior_current"] + 1.0) / (out["base_pred"] + 1.0)
    out["prior_gap_ratio"] = (out["prior_current"] + 1.0) / (out["prior_shrink075"] + 1.0)

    group = out.groupby("target_year", dropna=False)
    out["origin_base_total"] = out.groupby(["target_year", "origin"])["base_pred"].transform("sum")
    out["dest_base_total"] = out.groupby(["target_year", "destination"])["base_pred"].transform("sum")
    out["origin_prior_total"] = out.groupby(["target_year", "origin"])["prior_shrink075"].transform("sum")
    out["dest_prior_total"] = out.groupby(["target_year", "destination"])["prior_shrink075"].transform("sum")
    out["route_share_origin_base"] = out["base_pred"] / out["origin_base_total"].replace(0.0, np.nan)
    out["route_share_dest_base"] = out["base_pred"] / out["dest_base_total"].replace(0.0, np.nan)
    out["origin_prior_shift"] = (out["origin_prior_total"] + 1.0) / (out["origin_base_total"] + 1.0)
    out["dest_prior_shift"] = (out["dest_prior_total"] + 1.0) / (out["dest_base_total"] + 1.0)

    ratio_cols = [c for c in out.columns if c.startswith(("origin_ratio_", "destination_ratio_", "od_avg_ratio_", "national_ratio_", "origin_pcechg_", "destination_pcechg_", "od_avg_pcechg_"))]
    log_moves = []
    for col in ratio_cols:
        val = out[col].fillna(1.0).clip(0.70, 1.40)
        out[f"logmove_{col}"] = np.log(val)
        log_moves.append(f"logmove_{col}")
    if log_moves:
        vals = out[log_moves].to_numpy(float)
        out["external_abs_move_max"] = np.max(np.abs(vals), axis=1)
        out["external_abs_move_mean"] = np.mean(np.abs(vals), axis=1)
        out["external_signed_move_sum"] = np.sum(vals, axis=1)

    paired = [
        "ratio_gdp", "ratio_pop", "ratio_income", "ratio_pce_goods", "ratio_pce_durable", "ratio_pce_energy",
        "pcechg_ratio_motor_vehicles", "pcechg_ratio_furnishings", "pcechg_ratio_transport_services",
    ]
    for suffix in paired:
        o = f"origin_{suffix}"
        d = f"destination_{suffix}"
        if o in out and d in out:
            out[f"od_logdiff_{suffix}"] = np.log(out[d].fillna(1.0).clip(0.70, 1.40)) - np.log(out[o].fillna(1.0).clip(0.70, 1.40))
            out[f"od_product_{suffix}"] = out[o].fillna(1.0) * out[d].fillna(1.0)

    out["base_rank_pct_year"] = group["base_pred"].rank(pct=True)
    out["prior_delta_abs"] = np.abs(np.log(out["prior075_ratio"].clip(0.50, 1.80)))
    out["large_intrastate"] = ((out["is_intrastate"] == 1) & (out["base_rank_pct_year"] >= 0.90)).astype(int)
    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def prepare(train_base: pd.DataFrame, pred_base: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    return add_engineered_features(train_base), add_engineered_features(pred_base)


def numeric_columns(train: pd.DataFrame) -> list[str]:
    blocked = {"target", "log_target", "log_residual", "relative_residual", "residual_weight", "available_through_year"}
    return [
        c for c in train.columns
        if c not in blocked and c not in ROUTE and c not in {"origin_region", "destination_region", "region_pair"}
        and pd.api.types.is_numeric_dtype(train[c])
    ]


def fit_lgb(train: pd.DataFrame, pred: pd.DataFrame, variant: str) -> np.ndarray:
    nums = numeric_columns(train)
    if variant == "lgb_route_region":
        cats = ROUTE + ["origin_region", "destination_region", "region_pair"]
        combined = pd.concat([train[nums + cats], pred[nums + cats]], ignore_index=True)
        combined[nums] = combined[nums].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        X = pd.get_dummies(combined, columns=cats)
        X_train = X.iloc[: len(train)]
        X_pred = X.iloc[len(train):]
    else:
        X_train = train[nums].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        X_pred = pred[nums].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    clip = 0.75 if "wide" in variant else 0.50
    w_power = 0.65 if "top" in variant else 0.50
    model = LGBMRegressor(
        n_estimators=220 if "slow" not in variant else 320,
        learning_rate=0.020 if "slow" not in variant else 0.014,
        num_leaves=15 if "wide" not in variant else 31,
        max_depth=4 if "wide" not in variant else 5,
        min_child_samples=50,
        subsample=0.80,
        colsample_bytree=0.80,
        reg_alpha=1.5,
        reg_lambda=10.0,
        objective="regression",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=-1,
    )
    y = train["log_residual"].clip(-clip, clip).to_numpy(float)
    weights = np.power(np.maximum(train["target"].to_numpy(float), 1.0), w_power)
    model.fit(X_train, y, sample_weight=weights)
    return np.clip(model.predict(X_pred), -0.55, 0.55)


def fit_cat(train: pd.DataFrame, pred: pd.DataFrame, variant: str) -> np.ndarray:
    nums = numeric_columns(train)
    cats = ROUTE + ["origin_region", "destination_region", "region_pair"]
    combined = pd.concat([train[nums + cats], pred[nums + cats]], ignore_index=True)
    combined[nums] = combined[nums].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    for col in cats:
        combined[col] = combined[col].fillna("__missing__").astype(str)
    X_train = combined.iloc[: len(train)]
    X_pred = combined.iloc[len(train):]
    cat_idx = [X_train.columns.get_loc(c) for c in cats]
    clip = 0.75 if "wide" in variant else 0.50
    weights = np.power(np.maximum(train["target"].to_numpy(float), 1.0), 0.55)
    model = CatBoostRegressor(
        loss_function="RMSE",
        iterations=260,
        learning_rate=0.020,
        depth=4,
        l2_leaf_reg=16.0,
        bagging_temperature=0.8,
        random_strength=1.5,
        random_seed=RANDOM_STATE,
        verbose=False,
        allow_writing_files=False,
        thread_count=-1,
    )
    model.fit(Pool(X_train, train["log_residual"].clip(-clip, clip), weight=weights, cat_features=cat_idx))
    return np.clip(model.predict(Pool(X_pred, cat_features=cat_idx)), -0.55, 0.55)


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    shrinks = [round(x, 3) for x in np.arange(0.025, 0.131, 0.005)]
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
            train, pred_frame = prepare(train, pred_frame)

            anchor_pred = pred_frame[ROUTE + ["anchor_pred"]].rename(columns={"anchor_pred": "pred"})
            merged = target.merge(anchor_pred, on=ROUTE, how="left")
            metric_rows.append({"experiment": "anchor_prior075", "split": split, "dataset": dataset, "shrink": 0.0, **metrics(merged["target"], merged["pred"])})

            raw_sources = {
                "lgb_fe": fit_lgb(train, pred_frame, "lgb_fe"),
                "lgb_fe_wide": fit_lgb(train, pred_frame, "lgb_fe_wide"),
                "lgb_fe_top": fit_lgb(train, pred_frame, "lgb_fe_top"),
                "lgb_fe_slow": fit_lgb(train, pred_frame, "lgb_fe_slow"),
                "lgb_route_region": fit_lgb(train, pred_frame, "lgb_route_region"),
                "cat_route_region": fit_cat(train, pred_frame, "cat_route_region"),
                "cat_route_region_wide": fit_cat(train, pred_frame, "cat_route_region_wide"),
            }
            raw_sources["ens_lgb_fe"] = np.mean([raw_sources["lgb_fe"], raw_sources["lgb_fe_wide"], raw_sources["lgb_fe_slow"]], axis=0)
            raw_sources["ens_lgb_cat"] = np.mean([raw_sources["lgb_fe_wide"], raw_sources["lgb_route_region"], raw_sources["cat_route_region"]], axis=0)

            gates = {
                "external_square": movement_gate(pred_frame, "external_square"),
                "external_linear": movement_gate(pred_frame, "external_linear"),
                "large_external": movement_gate(pred_frame, "large_external"),
            }
            # New gate: strongest correction where prior moves and route is large/intrastate.
            gates["engineered_gate"] = np.maximum(
                gates["external_square"],
                0.5 * pred_frame["large_intrastate"].to_numpy(float) * np.sqrt(np.clip(pred_frame["prior_delta_abs"].to_numpy(float) / 0.20, 0.0, 1.0)),
            ).clip(0.0, 1.0)

            for source_name, raw_resid in raw_sources.items():
                raw_resid = np.clip(raw_resid, -0.55, 0.55)
                for gate_name, gate in gates.items():
                    gated = raw_resid * gate
                    for shrink in shrinks:
                        exp = f"prior075__fe_{source_name}__{gate_name}__shrink_{shrink:.3f}"
                        pred = apply_log_residual(pred_frame, "anchor_pred", gated, shrink, exp)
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
