from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from faf4_faf5_3yr_tuning_round14_external_residual import load_external_state_year, load_split
from faf4_faf5_3yr_tuning_round41_to_55_external_rule_priors import (
    GROUPS,
    ROUTE,
    SPLITS,
    WEIGHTS,
    add_group,
    factor_frame,
    group_base,
    metrics,
    route_sum,
)
from faf4_faf5_3yr_tuning_round66_to_75_external_expanded_factors import add_expanded_factors
from faf4_faf5_3yr_tuning_round76_to_95_external_prior_refinement import weighted_board


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round106_to_120_external_group_logratio_models"
RANDOM_STATE = 20260514


def actual_group(df: pd.DataFrame, target_year: int) -> pd.DataFrame:
    grouped = add_group(df[df["year"].eq(target_year)])
    return grouped.groupby(ROUTE + ["commodity_group"], as_index=False)["tons"].sum().rename(columns={"tons": "actual_group"})


def build_group_frame(history: pd.DataFrame, target_routes: pd.DataFrame, target_year: int, state_year: pd.DataFrame, national: pd.DataFrame) -> pd.DataFrame:
    hist_cut = history[history["year"].le(target_year - 3)]
    base = group_base(hist_cut, target_routes, target_year)
    factors = add_expanded_factors(factor_frame(target_routes, target_year, state_year, national), target_year)
    out = base.merge(factors, on=ROUTE, how="left")
    out["target_year"] = target_year
    out["feature_year"] = target_year - 3
    out["log_base_group"] = np.log1p(out["base_group_pred"])
    out["base_route_sum"] = out.groupby(ROUTE)["base_group_pred"].transform("sum")
    out["group_base_share"] = out["base_group_pred"] / out["base_route_sum"].replace(0.0, np.nan)
    out["group_base_share"] = out["group_base_share"].fillna(0.0)
    out["is_intrastate"] = (out["origin"] == out["destination"]).astype(int)
    return out


def training_examples(history: pd.DataFrame, state_year: pd.DataFrame, national: pd.DataFrame) -> pd.DataFrame:
    min_year = int(history["year"].min())
    max_year = int(history["year"].max())
    rows = []
    for target_year in range(min_year + 5, max_year + 1):
        target_routes = history[history["year"].eq(target_year)][ROUTE].drop_duplicates()
        if target_routes.empty:
            continue
        frame = build_group_frame(history, target_routes, target_year, state_year, national)
        actual = actual_group(history, target_year)
        frame = frame.merge(actual, on=ROUTE + ["commodity_group"], how="left")
        frame["actual_group"] = frame["actual_group"].fillna(0.0)
        frame["log_ratio_target"] = np.log1p(frame["actual_group"]) - np.log1p(frame["base_group_pred"])
        rows.append(frame)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def numeric_cols(df: pd.DataFrame) -> list[str]:
    blocked = {"actual_group", "log_ratio_target", "base_group_pred", "available_through_year"}
    cols = []
    for col in df.columns:
        if col in blocked or col in ROUTE or col == "commodity_group":
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            cols.append(col)
    return cols


def design_matrix(train: pd.DataFrame, pred: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    cats = ["commodity_group", "origin", "destination"]
    nums = numeric_cols(train)
    combined = pd.concat([train[nums + cats], pred[nums + cats]], ignore_index=True)
    combined[nums] = combined[nums].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    X = pd.get_dummies(combined, columns=cats, dummy_na=False)
    X_train = X.iloc[: len(train)].copy()
    X_pred = X.iloc[len(train) :].copy()
    return X_train, X_pred, list(X.columns)


def fit_predict_model(model_name: str, train: pd.DataFrame, pred_frame: pd.DataFrame) -> np.ndarray:
    X_train, X_pred, _ = design_matrix(train, pred_frame)
    y = train["log_ratio_target"].clip(-2.0, 2.0).to_numpy(float)
    weights = np.sqrt(np.maximum(train["base_group_pred"].to_numpy(float), 1.0))

    if model_name == "ridge":
        scaler = StandardScaler(with_mean=False)
        Xs = scaler.fit_transform(X_train)
        model = Ridge(alpha=100.0)
        model.fit(Xs, y, sample_weight=weights)
        raw = model.predict(scaler.transform(X_pred))
    elif model_name == "extra_trees":
        model = ExtraTreesRegressor(
            n_estimators=120,
            max_depth=10,
            min_samples_leaf=20,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        model.fit(X_train, y, sample_weight=weights)
        raw = model.predict(X_pred)
    elif model_name == "random_forest":
        model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            min_samples_leaf=25,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        model.fit(X_train, y, sample_weight=weights)
        raw = model.predict(X_pred)
    elif model_name == "hgb":
        model = HistGradientBoostingRegressor(
            learning_rate=0.04,
            max_iter=120,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            min_samples_leaf=30,
            random_state=RANDOM_STATE,
        )
        model.fit(X_train, y, sample_weight=weights)
        raw = model.predict(X_pred)
    else:
        raise ValueError(model_name)
    return np.clip(raw, -0.75, 0.75)


def predict_with_shrink(pred_frame: pd.DataFrame, raw_logratio: np.ndarray, shrink: float, name: str) -> pd.DataFrame:
    out = pred_frame[ROUTE + ["commodity_group", "base_group_pred"]].copy()
    out["pred_group"] = out["base_group_pred"] * np.exp(shrink * raw_logratio)
    out["experiment"] = name
    return route_sum(out)


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    model_names = ["ridge", "extra_trees", "random_forest", "hgb"]
    shrinks = [0.0, 0.10, 0.20, 0.35, 0.50, 0.75, 1.00]
    metric_rows = []
    leakage_rows = []

    for split in SPLITS:
        raw = load_split(split)
        for dataset, history, target in [
            ("val", raw["train"], raw["val"].rename(columns={"tons": "target"})),
            ("test", pd.concat([raw["train"], raw["context"]], ignore_index=True), raw["test"].rename(columns={"tons": "target"})),
        ]:
            target_year = int(target["year"].iloc[0])
            target_routes = target[ROUTE].drop_duplicates()
            train_frame = training_examples(history, state_year, national)
            pred_frame = build_group_frame(history, target_routes, target_year, state_year, national)
            leakage_rows.append({"split": split, "dataset": dataset, "target_year": target_year, "max_feature_year": int(pred_frame["available_through_year"].max())})

            base_pred = route_sum(pred_frame.rename(columns={"base_group_pred": "pred_group"}))
            merged = target.merge(base_pred, on=ROUTE, how="left")
            metric_rows.append({"experiment": "baseline", "split": split, "dataset": dataset, "shrink": 0.0, **metrics(merged["target"], merged["pred"])})

            for model_name in model_names:
                raw_logratio = fit_predict_model(model_name, train_frame, pred_frame)
                for shrink in shrinks:
                    exp = f"{model_name}_group_logratio_shrink_{shrink:.2f}"
                    pred = predict_with_shrink(pred_frame, raw_logratio, shrink, exp)
                    merged = target.merge(pred, on=ROUTE, how="left")
                    metric_rows.append({"experiment": exp, "split": split, "dataset": dataset, "shrink": shrink, **metrics(merged["target"], merged["pred"])})

    metric_df = pd.DataFrame(metric_rows)
    metric_df.to_csv(RESULT_ROOT / "split_metrics.csv", index=False)
    pd.DataFrame(leakage_rows).to_csv(RESULT_ROOT / "leakage_audit.csv", index=False)
    for dataset in ["val", "test"]:
        board = weighted_board(metric_df, dataset)
        board.to_csv(RESULT_ROOT / f"{dataset}_weighted_leaderboard.csv", index=False)
        print(f"\n{dataset} leaderboard")
        print(board.head(35).to_string(index=False))


if __name__ == "__main__":
    run()
