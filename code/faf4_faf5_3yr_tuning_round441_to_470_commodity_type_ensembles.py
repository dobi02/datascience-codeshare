from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_log_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from faf4_faf5_3yr_tuning_round41_to_55_external_rule_priors import GROUPS, ROUTE, SPLITS, WEIGHTS, add_group


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLIT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_fixed_year_splits"
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round441_to_470_commodity_type_ensembles"
RANDOM_STATE = 20260514

ENTITY = ROUTE + ["commodity"]
TARGET_COLUMNS = ENTITY + ["year", "tons"]
STAT_MODELS = ["median3", "wmean3", "avg3", "lag1", "trend"]
SUPERVISED_MODELS = ["ridge_log"]


def load_split_with_commodity(split: str) -> dict[str, pd.DataFrame]:
    root = SPLIT_ROOT / split
    return {
        "train": pd.read_csv(root / "train.csv"),
        "context": pd.read_csv(root / "context.csv"),
        "val": pd.read_csv(root / "val.csv"),
        "test": pd.read_csv(root / "test.csv"),
        "val_commodity": pd.read_csv(root / "val_commodity.csv"),
        "test_commodity": pd.read_csv(root / "test_commodity.csv"),
    }


def metrics(y, pred) -> dict[str, float]:
    y = np.asarray(y, float)
    pred = np.maximum(np.nan_to_num(np.asarray(pred, float), nan=0.0, posinf=1e12, neginf=0.0), 0.0)
    den = np.sum(np.abs(y))
    return {
        "rmse": float(np.sqrt(np.mean((y - pred) ** 2))),
        "mae": float(mean_absolute_error(y, pred)),
        "wmape": float(np.sum(np.abs(y - pred)) / den) if den else np.nan,
        "rmsle": float(np.sqrt(mean_squared_log_error(np.maximum(y, 0.0), pred))),
        "r2": float(r2_score(y, pred)),
    }


def weighted_board(metric_df: pd.DataFrame, dataset: str, level: str = "route") -> pd.DataFrame:
    rows = []
    scoped = metric_df[metric_df["dataset"].eq(dataset) & metric_df["level"].eq(level)]
    for exp, group in scoped.groupby("experiment"):
        if set(group["split"]) != set(SPLITS):
            continue
        row = {"experiment": exp, "dataset": dataset, "level": level}
        for metric in ["rmse", "mae", "wmape", "rmsle", "r2"]:
            row[f"weighted_{metric}"] = float(sum(WEIGHTS[s] * group.loc[group["split"].eq(s), metric].iloc[0] for s in SPLITS))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("weighted_rmse").reset_index(drop=True)


def commodity_actual(history: pd.DataFrame, target_year: int) -> pd.DataFrame:
    return (
        history[history["year"].eq(target_year)]
        .groupby(ENTITY + ["year"], as_index=False)["tons"]
        .sum()
    )


def route_sum(pred: pd.DataFrame, pred_col: str = "pred") -> pd.DataFrame:
    return pred.groupby(ROUTE, as_index=False)[pred_col].sum().rename(columns={pred_col: "pred"})


def feature_frame(history: pd.DataFrame, target_pairs: pd.DataFrame, target_year: int) -> pd.DataFrame:
    years = [target_year - 5, target_year - 4, target_year - 3]
    hist = history[history["year"].isin(years)]
    entity_table = (
        hist.groupby(ENTITY + ["year"], as_index=False)["tons"]
        .sum()
        .pivot_table(index=ENTITY, columns="year", values="tons", aggfunc="sum")
        .reindex(columns=years)
    )
    route_table = (
        hist.groupby(ROUTE + ["year"], as_index=False)["tons"]
        .sum()
        .pivot_table(index=ROUTE, columns="year", values="tons", aggfunc="sum")
        .reindex(columns=years)
    )
    commodity_table = (
        hist.groupby(["commodity", "year"], as_index=False)["tons"]
        .sum()
        .pivot_table(index=["commodity"], columns="year", values="tons", aggfunc="sum")
        .reindex(columns=years)
    )

    out = add_group(target_pairs[ENTITY].drop_duplicates())
    out = out.merge(entity_table.reset_index(), on=ENTITY, how="left")
    out = out.rename(columns={years[0]: "lag3_oldest", years[1]: "lag2", years[2]: "lag1"})
    out["median3"] = out[["lag1", "lag2", "lag3_oldest"]].median(axis=1, skipna=True).fillna(0.0)
    out["avg3"] = out[["lag1", "lag2", "lag3_oldest"]].mean(axis=1, skipna=True).fillna(0.0)
    valid_weight = out[["lag3_oldest", "lag2", "lag1"]].notna().mul([0.20, 0.30, 0.50], axis=1).sum(axis=1).replace(0.0, np.nan)
    out["wmean3"] = (
        out[["lag3_oldest", "lag2", "lag1"]].fillna(0.0).mul([0.20, 0.30, 0.50], axis=1).sum(axis=1) / valid_weight
    ).fillna(0.0)
    out["trend"] = (out["lag1"].fillna(out["median3"]) + 0.5 * (out["lag1"].fillna(0.0) - out["lag2"].fillna(out["lag1"].fillna(0.0)))).clip(lower=0.0)
    out["has_lag1"] = out["lag1"].notna().astype(int)
    out["has_lag2"] = out["lag2"].notna().astype(int)
    out["has_lag3"] = out["lag3_oldest"].notna().astype(int)

    route = route_table.reset_index().rename(columns={years[0]: "route_lag3_oldest", years[1]: "route_lag2", years[2]: "route_lag1"})
    route["route_median3"] = route[["route_lag1", "route_lag2", "route_lag3_oldest"]].median(axis=1, skipna=True).fillna(0.0)
    out = out.merge(route, on=ROUTE, how="left")

    comm = commodity_table.reset_index().rename(columns={years[0]: "commodity_lag3_oldest", years[1]: "commodity_lag2", years[2]: "commodity_lag1"})
    comm["commodity_median3"] = comm[["commodity_lag1", "commodity_lag2", "commodity_lag3_oldest"]].median(axis=1, skipna=True).fillna(0.0)
    out = out.merge(comm, on="commodity", how="left")

    out["target_year"] = target_year
    out["available_through_year"] = target_year - 3
    for col in ["lag1", "lag2", "lag3_oldest", "route_lag1", "route_lag2", "route_lag3_oldest", "commodity_lag1", "commodity_lag2", "commodity_lag3_oldest"]:
        out[col] = out[col].fillna(0.0)
    out["log_median3"] = np.log1p(out["median3"])
    out["log_wmean3"] = np.log1p(out["wmean3"])
    out["route_share_lag1"] = out["lag1"] / out["route_lag1"].replace(0.0, np.nan)
    out["commodity_share_lag1"] = out["lag1"] / out["commodity_lag1"].replace(0.0, np.nan)
    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def make_training_examples(history: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for target_year in range(int(history["year"].min()) + 5, int(history["year"].max()) + 1):
        actual = commodity_actual(history, target_year)
        if actual.empty:
            continue
        frame = feature_frame(history, actual[ENTITY], target_year).merge(actual[TARGET_COLUMNS], on=ENTITY, how="left")
        rows.append(frame)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def supervised_features(df: pd.DataFrame) -> list[str]:
    blocked = {"tons", "year", "available_through_year"}
    return [
        c
        for c in df.columns
        if c not in blocked and c not in ENTITY and c != "commodity_group" and pd.api.types.is_numeric_dtype(df[c])
    ]


def predict_supervised(train_ex: pd.DataFrame, pred_frame: pd.DataFrame, model_name: str) -> pd.DataFrame:
    out_rows = []
    features = supervised_features(train_ex)
    fallback = pred_frame[ENTITY + ["commodity_group", "median3"]].rename(columns={"median3": "pred"})
    for group in GROUPS:
        train_g = train_ex[train_ex["commodity_group"].eq(group)]
        pred_g = pred_frame[pred_frame["commodity_group"].eq(group)]
        if train_g.empty or pred_g.empty or train_g["tons"].notna().sum() < 50:
            out_rows.append(fallback[fallback["commodity_group"].eq(group)][ENTITY + ["pred"]])
            continue

        x_train = train_g[features].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        y_train = np.log1p(train_g["tons"].clip(lower=0.0))
        x_pred = pred_g[features].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        weights = np.power(np.maximum(train_g["tons"].to_numpy(float), 1.0), 0.35)

        if model_name == "ridge_log":
            model = Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=15.0))])
            model.fit(x_train, y_train, ridge__sample_weight=weights)
            raw_pred = np.expm1(model.predict(x_pred))
            anchor = pred_g["median3"].to_numpy(float)
            cap_base = pred_g[["median3", "wmean3", "avg3", "lag1"]].max(axis=1).to_numpy(float)
            capped = np.minimum(np.maximum(raw_pred, 0.0), np.maximum(4.0 * cap_base, anchor + 1.0))
            pred = 0.85 * anchor + 0.15 * capped
        else:
            raise KeyError(model_name)

        part = pred_g[ENTITY].copy()
        part["pred"] = np.maximum(np.nan_to_num(pred, nan=0.0, posinf=1e12, neginf=0.0), 0.0)
        out_rows.append(part)
    return pd.concat(out_rows, ignore_index=True)


def predict_stat(pred_frame: pd.DataFrame, model_name: str) -> pd.DataFrame:
    if model_name == "median3":
        pred = pred_frame["median3"]
    elif model_name == "wmean3":
        pred = pred_frame["wmean3"]
    elif model_name == "avg3":
        pred = pred_frame["avg3"]
    elif model_name == "lag1":
        pred = pred_frame["lag1"]
    elif model_name == "trend":
        pred = pred_frame["trend"]
    else:
        raise KeyError(model_name)
    out = pred_frame[ENTITY].copy()
    out["pred"] = pred.clip(lower=0.0).fillna(0.0)
    return out


def select_stat_by_group(history: pd.DataFrame) -> dict[str, str]:
    score_rows = []
    for target_year in range(int(history["year"].min()) + 5, int(history["year"].max()) + 1):
        actual = commodity_actual(history, target_year)
        if actual.empty:
            continue
        frame = feature_frame(history, actual[ENTITY], target_year).merge(actual[TARGET_COLUMNS], on=ENTITY, how="left")
        for model_name in STAT_MODELS:
            pred = predict_stat(frame, model_name)
            joined = frame[ENTITY + ["commodity_group", "tons"]].merge(pred, on=ENTITY, how="left")
            for group, group_df in joined.groupby("commodity_group"):
                score_rows.append({
                    "commodity_group": group,
                    "model": model_name,
                    "sse": float(np.sum((group_df["tons"].to_numpy(float) - group_df["pred"].to_numpy(float)) ** 2)),
                    "n": len(group_df),
                })
    if not score_rows:
        return {group: "median3" for group in GROUPS}
    scores = pd.DataFrame(score_rows).groupby(["commodity_group", "model"], as_index=False).agg(sse=("sse", "sum"), n=("n", "sum"))
    scores["rmse"] = np.sqrt(scores["sse"] / scores["n"].clip(lower=1))
    return scores.sort_values("rmse").groupby("commodity_group")["model"].first().to_dict()


def predict_policy(pred_frame: pd.DataFrame, train_ex: pd.DataFrame, history: pd.DataFrame, policy: str) -> tuple[pd.DataFrame, dict[str, str]]:
    if policy.startswith("all_"):
        model_name = policy.removeprefix("all_")
        if model_name in STAT_MODELS:
            return predict_stat(pred_frame, model_name), {group: model_name for group in GROUPS}
        if model_name in SUPERVISED_MODELS:
            return predict_supervised(train_ex, pred_frame, model_name), {group: model_name for group in GROUPS}
        raise KeyError(policy)

    if policy == "type_mixed_defensive":
        mapping = {
            "ag_food": "median3",
            "bulk": "wmean3",
            "chemicals": "median3",
            "fuel": "lag1",
            "manufactured": "ridge_log",
            "other": "median3",
        }
    elif policy == "type_mixed_growth":
        mapping = {
            "ag_food": "ridge_log",
            "bulk": "lag1",
            "chemicals": "ridge_log",
            "fuel": "wmean3",
            "manufactured": "ridge_log",
            "other": "median3",
        }
    elif policy == "type_history_selected_stat":
        mapping = {group: select_stat_by_group(history).get(group, "median3") for group in GROUPS}
    else:
        raise KeyError(policy)

    pred_parts = []
    supervised_cache: dict[str, pd.DataFrame] = {}
    for group, model_name in mapping.items():
        if model_name in STAT_MODELS:
            pred = predict_stat(pred_frame[pred_frame["commodity_group"].eq(group)], model_name)
        else:
            if model_name not in supervised_cache:
                supervised_cache[model_name] = predict_supervised(train_ex, pred_frame, model_name)
            pred = supervised_cache[model_name].merge(
                pred_frame.loc[pred_frame["commodity_group"].eq(group), ENTITY], on=ENTITY, how="inner"
            )
        pred_parts.append(pred)
    return pd.concat(pred_parts, ignore_index=True), mapping


def add_metric_rows(
    rows: list[dict[str, object]],
    experiment: str,
    split: str,
    dataset: str,
    commodity_target: pd.DataFrame,
    route_target: pd.DataFrame,
    pred_commodity: pd.DataFrame,
) -> None:
    comm = commodity_target.merge(pred_commodity, on=ENTITY, how="left")
    rows.append({"experiment": experiment, "split": split, "dataset": dataset, "level": "commodity", **metrics(comm["tons"], comm["pred"])})
    route_pred = route_sum(pred_commodity)
    route = route_target.rename(columns={"tons": "target"}).merge(route_pred, on=ROUTE, how="left")
    rows.append({"experiment": experiment, "split": split, "dataset": dataset, "level": "route", **metrics(route["target"], route["pred"])})


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    metric_rows: list[dict[str, object]] = []
    leakage_rows: list[dict[str, object]] = []
    selection_rows: list[dict[str, object]] = []
    policies = [
        "all_median3",
        "all_wmean3",
        "all_avg3",
        "all_lag1",
        "all_trend",
        "all_ridge_log",
        "type_mixed_defensive",
        "type_mixed_growth",
        "type_history_selected_stat",
    ]

    for split in SPLITS:
        raw = load_split_with_commodity(split)
        cases = [
            ("val", raw["train"], raw["val"], raw["val_commodity"]),
            ("test", pd.concat([raw["train"], raw["context"]], ignore_index=True), raw["test"], raw["test_commodity"]),
        ]
        for dataset, history, route_target, commodity_target in cases:
            target_year = int(route_target["year"].iloc[0])
            pred_frame = feature_frame(history, commodity_target[ENTITY], target_year)
            train_ex = make_training_examples(history)
            leakage_rows.append({
                "split": split,
                "dataset": dataset,
                "target_year": target_year,
                "max_feature_year": int(pred_frame["available_through_year"].max()),
                "train_example_rows": len(train_ex),
            })
            for policy in policies:
                pred, mapping = predict_policy(pred_frame, train_ex, history, policy)
                add_metric_rows(metric_rows, policy, split, dataset, commodity_target, route_target, pred)
                for group, model_name in mapping.items():
                    selection_rows.append({"split": split, "dataset": dataset, "experiment": policy, "commodity_group": group, "model": model_name})

    metric_df = pd.DataFrame(metric_rows)
    metric_df.to_csv(RESULT_ROOT / "split_metrics.csv", index=False)
    pd.DataFrame(leakage_rows).to_csv(RESULT_ROOT / "leakage_audit.csv", index=False)
    pd.DataFrame(selection_rows).drop_duplicates().to_csv(RESULT_ROOT / "policy_group_models.csv", index=False)

    for dataset in ["val", "test"]:
        for level in ["route", "commodity"]:
            board = weighted_board(metric_df, dataset, level)
            board.to_csv(RESULT_ROOT / f"{dataset}_{level}_weighted_leaderboard.csv", index=False)
            print(f"\n{dataset} {level} leaderboard")
            print(board.to_string(index=False))


if __name__ == "__main__":
    run()
