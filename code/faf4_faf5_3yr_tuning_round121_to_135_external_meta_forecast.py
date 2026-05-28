from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from faf4_faf5_3yr_tuning_round14_external_residual import load_external_state_year, load_split
from faf4_faf5_3yr_tuning_round41_to_55_external_rule_priors import (
    ROUTE,
    SPLITS,
    apply_rule_combo,
    factor_frame,
    group_base,
    metrics,
    route_sum,
)
from faf4_faf5_3yr_tuning_round66_to_75_external_expanded_factors import add_expanded_factors
from faf4_faf5_3yr_tuning_round76_to_95_external_prior_refinement import top5_motor_rules, weighted_board


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round121_to_135_external_meta_forecast"
RANDOM_STATE = 20260514


def route_actual(history: pd.DataFrame, target_year: int) -> pd.DataFrame:
    return history[history["year"].eq(target_year)].groupby(ROUTE, as_index=False)["tons"].sum().rename(columns={"tons": "target"})


def route_frame(history: pd.DataFrame, target_routes: pd.DataFrame, target_year: int, state_year: pd.DataFrame, national: pd.DataFrame) -> pd.DataFrame:
    hist_cut = history[history["year"].le(target_year - 3)]
    base_group = group_base(hist_cut, target_routes, target_year)
    base = route_sum(base_group.rename(columns={"base_group_pred": "pred_group"})).rename(columns={"pred": "base_pred"})
    factors = add_expanded_factors(factor_frame(target_routes, target_year, state_year, national), target_year)

    prior_current = route_sum(apply_rule_combo(base_group, factors, top5_motor_rules(1.0, 0.25, 0.25))).rename(columns={"pred": "prior_current"})
    prior_shrink = route_sum(apply_rule_combo(base_group, factors, top5_motor_rules(0.75, 0.1875, 0.1875))).rename(columns={"pred": "prior_shrink075"})

    out = target_routes[ROUTE].merge(base, on=ROUTE, how="left")
    out = out.merge(prior_current, on=ROUTE, how="left")
    out = out.merge(prior_shrink, on=ROUTE, how="left")
    out = out.merge(factors, on=ROUTE, how="left")
    for col in ["base_pred", "prior_current", "prior_shrink075"]:
        out[col] = out[col].fillna(0.0)
        out[f"log_{col}"] = np.log1p(out[col])
    out["prior_current_delta_log"] = out["log_prior_current"] - out["log_base_pred"]
    out["prior_shrink_delta_log"] = out["log_prior_shrink075"] - out["log_base_pred"]
    out["is_intrastate"] = (out["origin"] == out["destination"]).astype(int)
    out["target_year"] = target_year
    out["feature_year"] = target_year - 3
    return out


def training_examples(history: pd.DataFrame, state_year: pd.DataFrame, national: pd.DataFrame) -> pd.DataFrame:
    rows = []
    min_year = int(history["year"].min())
    max_year = int(history["year"].max())
    for target_year in range(min_year + 5, max_year + 1):
        target = route_actual(history, target_year)
        if target.empty:
            continue
        frame = route_frame(history, target[ROUTE], target_year, state_year, national)
        frame = frame.merge(target, on=ROUTE, how="left")
        frame["log_target"] = np.log1p(frame["target"])
        rows.append(frame)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def numeric_cols(df: pd.DataFrame) -> list[str]:
    blocked = {"target", "log_target", "available_through_year"}
    cols = []
    for col in df.columns:
        if col in blocked or col in ROUTE:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            cols.append(col)
    return cols


def design_matrix(train: pd.DataFrame, pred: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    nums = numeric_cols(train)
    cats = ["origin", "destination"]
    combined = pd.concat([train[nums + cats], pred[nums + cats]], ignore_index=True)
    combined[nums] = combined[nums].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    X = pd.get_dummies(combined, columns=cats, dummy_na=False)
    return X.iloc[: len(train)].copy(), X.iloc[len(train) :].copy()


def model_predict(model_name: str, train: pd.DataFrame, pred: pd.DataFrame) -> np.ndarray:
    X_train, X_pred = design_matrix(train, pred)
    y = train["log_target"].to_numpy(float)
    weights = np.sqrt(np.maximum(train["target"].to_numpy(float), 1.0))
    if model_name == "ridge":
        scaler = StandardScaler(with_mean=False)
        Xs = scaler.fit_transform(X_train)
        model = Ridge(alpha=100.0)
        model.fit(Xs, y, sample_weight=weights)
        log_pred = model.predict(scaler.transform(X_pred))
    elif model_name == "hgb":
        model = HistGradientBoostingRegressor(
            learning_rate=0.035,
            max_iter=150,
            max_leaf_nodes=15,
            min_samples_leaf=25,
            l2_regularization=2.0,
            random_state=RANDOM_STATE,
        )
        model.fit(X_train, y, sample_weight=weights)
        log_pred = model.predict(X_pred)
    elif model_name == "extra_trees":
        model = ExtraTreesRegressor(
            n_estimators=160,
            max_depth=10,
            min_samples_leaf=15,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        model.fit(X_train, y, sample_weight=weights)
        log_pred = model.predict(X_pred)
    elif model_name == "random_forest":
        model = RandomForestRegressor(
            n_estimators=120,
            max_depth=10,
            min_samples_leaf=20,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        model.fit(X_train, y, sample_weight=weights)
        log_pred = model.predict(X_pred)
    else:
        raise ValueError(model_name)
    return np.maximum(np.expm1(log_pred), 0.0)


def blend_pred(frame: pd.DataFrame, model_pred: np.ndarray, anchor: str, alpha: float) -> pd.DataFrame:
    anchor_pred = frame[anchor].to_numpy(float)
    out = frame[ROUTE].copy()
    out["pred"] = (1.0 - alpha) * anchor_pred + alpha * model_pred
    return out


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    model_names = ["ridge", "hgb", "extra_trees", "random_forest"]
    alphas = [0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.00]
    anchors = ["base_pred", "prior_shrink075", "prior_current"]
    metric_rows = []
    leakage_rows = []

    for split in SPLITS:
        raw = load_split(split)
        for dataset, history, target in [
            ("val", raw["train"], raw["val"].rename(columns={"tons": "target"})),
            ("test", pd.concat([raw["train"], raw["context"]], ignore_index=True), raw["test"].rename(columns={"tons": "target"})),
        ]:
            target_year = int(target["year"].iloc[0])
            train = training_examples(history, state_year, national)
            pred_frame = route_frame(history, target[ROUTE], target_year, state_year, national)
            leakage_rows.append({"split": split, "dataset": dataset, "target_year": target_year, "max_feature_year": int(pred_frame["available_through_year"].max())})

            for anchor in anchors:
                pred = pred_frame[ROUTE + [anchor]].rename(columns={anchor: "pred"})
                merged = target.merge(pred, on=ROUTE, how="left")
                metric_rows.append({"experiment": f"anchor_{anchor}", "split": split, "dataset": dataset, "alpha": 0.0, **metrics(merged["target"], merged["pred"])})

            for model_name in model_names:
                model_pred = model_predict(model_name, train, pred_frame)
                for anchor in anchors:
                    for alpha in alphas:
                        exp = f"{model_name}_meta_from_{anchor}_alpha_{alpha:.2f}"
                        pred = blend_pred(pred_frame, model_pred, anchor, alpha)
                        merged = target.merge(pred, on=ROUTE, how="left")
                        metric_rows.append({"experiment": exp, "split": split, "dataset": dataset, "alpha": alpha, **metrics(merged["target"], merged["pred"])})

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
