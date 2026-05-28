from __future__ import annotations

from pathlib import Path
import os
import sys
import warnings

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from faf4_faf5_3yr_tuning_round1801_to_1860_commodity_feature_search import (
    ROUTE,
    SPLITS,
    WEIGHTS,
    ENTITY,
    commodity_frame,
    corrected_values,
    fit_predict_marginal_lgbm,
    fit_predict_top,
    fit_predict_weighted,
    gate_values,
    generic_recent_bridge_values,
    generic_trend_values,
    load_external_state_year,
    load_split,
    metrics,
    prepare_pred_frame,
    prepare_train_frame,
    training_commodity_frame,
    add_marginal_features,
    add_marginal_features_by_row_year,
)


COMMODITY = os.environ.get("FOCUS_COMMODITY", "Fuel oils")
SLUG = (
    COMMODITY.lower()
    .replace("/", "_")
    .replace(".", "")
    .replace(" ", "_")
)
RESULT_ROOT = PROJECT_ROOT / "output" / os.environ.get(
    "FOCUS_RESULT_DIR",
    f"faf4_faf5_3yr_tuning_round1942_{SLUG}_large_route_focus",
)

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)


def weighted_board(rows: list[dict[str, object]], group_cols: list[str]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    out = []
    for keys, group in df.groupby(group_cols):
        if not isinstance(keys, tuple):
            keys = (keys,)
        if set(group["split"]) != set(SPLITS):
            continue
        row = dict(zip(group_cols, keys))
        metric_names = ["rmse", "mae", "wmape", "rmsle", "r2", "sse", "large_rmse", "large_mae", "large_wmape", "large_sse"]
        for metric in [m for m in metric_names if m in group.columns]:
            row[f"weighted_{metric}"] = float(
                sum(WEIGHTS[s] * group.loc[group["split"].eq(s), metric].iloc[0] for s in SPLITS)
            )
        out.append(row)
    return pd.DataFrame(out).sort_values(group_cols + ["weighted_rmse"]).reset_index(drop=True)


def metric_row(split: str, dataset: str, experiment: str, commodity_target: pd.DataFrame, pred: pd.DataFrame) -> dict[str, object]:
    scoped_pred = pred[pred["commodity"].eq(COMMODITY)].copy()
    actual = commodity_target[commodity_target["commodity"].eq(COMMODITY)].merge(
        scoped_pred[ENTITY + ["pred", "base_pred_rank"]], on=ENTITY, how="left"
    ).fillna({"pred": 0.0, "base_pred_rank": 0.0})
    err = actual["tons"].to_numpy(float) - actual["pred"].to_numpy(float)
    large = actual[actual["base_pred_rank"].ge(0.90)]
    large_err = large["tons"].to_numpy(float) - large["pred"].to_numpy(float)
    large_metrics = metrics(large["tons"], large["pred"])
    return {
        "split": split,
        "dataset": dataset,
        "experiment": experiment,
        "sse": float(np.square(err).sum()),
        **metrics(actual["tons"], actual["pred"]),
        "large_n": int(len(large)),
        "large_sse": float(np.square(large_err).sum()),
        "large_rmse": large_metrics["rmse"],
        "large_mae": large_metrics["mae"],
        "large_wmape": large_metrics["wmape"],
        "large_rmsle": large_metrics["rmsle"],
        "large_r2": large_metrics["r2"],
    }


def route_metric_row(split: str, dataset: str, experiment: str, route_target: pd.DataFrame, pred: pd.DataFrame) -> dict[str, object]:
    route_pred = pred.groupby(ROUTE, as_index=False)["pred"].sum()
    actual = route_target[ROUTE + ["tons"]].merge(route_pred, on=ROUTE, how="left").fillna({"pred": 0.0})
    err = actual["tons"].to_numpy(float) - actual["pred"].to_numpy(float)
    out = {"split": split, "dataset": dataset, "experiment": experiment, "sse": float(np.square(err).sum())}
    out.update(metrics(actual["tons"], actual["pred"]))
    return out


def commodity_memory_values(pred: pd.DataFrame, alpha: float, gate_name: str, clip: float) -> np.ndarray:
    work = pred[ENTITY + ["pred", "comm_lag5", "comm_lag4", "comm_lag3"]].copy()
    base = work["pred"].to_numpy(float)
    recent = (0.2 * work["comm_lag5"] + 0.3 * work["comm_lag4"] + 0.5 * work["comm_lag3"]).to_numpy(float)
    raw = np.log(np.clip((recent + 1.0) / (base + 1.0), np.exp(-clip), np.exp(clip)))
    rank = work["pred"].rank(pct=True)
    if gate_name == "top10":
        gate = rank.ge(0.90).to_numpy(float)
    elif gate_name == "top5":
        gate = rank.ge(0.95).to_numpy(float)
    elif gate_name == "large_intrastate":
        gate = (work["origin"].eq(work["destination"]) & rank.ge(0.80)).to_numpy(float)
    elif gate_name == "positive_top10":
        gate = (rank.ge(0.90) & (raw > 0.0)).astype(float)
    elif gate_name == "negative_top10":
        gate = (rank.ge(0.90) & (raw < 0.0)).astype(float)
    else:
        raise KeyError(gate_name)
    return np.clip(np.expm1(np.log1p(base) + alpha * raw * gate), 0.0, None)


def attach_base_rank(pred: pd.DataFrame) -> pd.DataFrame:
    out = pred.copy()
    out["base_pred_rank"] = out.groupby("commodity")["pred"].rank(pct=True)
    return out


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    commodity_rows = []
    route_rows = []

    for split in SPLITS:
        raw = load_split(split)
        for dataset, history, route_target, commodity_target in [
            ("val", raw["train"], raw["val"], raw["val_commodity"]),
            ("test", pd.concat([raw["train"], raw["context"]], ignore_index=True), raw["test"], raw["test_commodity"]),
        ]:
            target_year = int(route_target["year"].iloc[0])
            train_all = training_commodity_frame(history, state_year, national)
            pred_all = commodity_frame(history, commodity_target[ENTITY], target_year, state_year, national)
            base_pred = pred_all[ENTITY + ["commodity_group", "base_comm_pred", "comm_lag5", "comm_lag4", "comm_lag3"]].rename(
                columns={"base_comm_pred": "pred"}
            )
            base_pred = attach_base_rank(base_pred)
            gas_mask = base_pred["commodity"].eq(COMMODITY)
            gas_base = base_pred[gas_mask].copy()
            train_base = prepare_train_frame(train_all[train_all["commodity"].eq(COMMODITY)].copy(), COMMODITY, state_year, national)
            pred_base = prepare_pred_frame(pred_all[pred_all["commodity"].eq(COMMODITY)].copy(), COMMODITY, target_year, state_year, national)

            experiments: dict[str, np.ndarray] = {"base_median3": gas_base["pred"].to_numpy(float)}

            for gate in ["top10", "top5", "large_intrastate", "positive_top10", "negative_top10"]:
                for alpha in [0.15, 0.25, 0.35, 0.50, 0.70, 0.90]:
                    for clip in [0.20, 0.35, 0.50]:
                        name = f"{SLUG}_memory__{gate}__alpha_{alpha:.2f}__clip_{clip:.2f}"
                        experiments[name] = commodity_memory_values(gas_base, alpha, gate, clip)

            trend_base = pred_all[pred_all["commodity"].eq(COMMODITY)][ENTITY + ["base_comm_pred", "comm_lag5", "comm_lag3"]].rename(
                columns={"base_comm_pred": "pred"}
            )
            for gate in ["all", "top_base", "large_intrastate"]:
                for alpha in [0.15, 0.25, 0.40, 0.60, 0.80]:
                    name = f"generic_recent_trend__{gate}__alpha_{alpha:.2f}"
                    experiments[name] = generic_trend_values(trend_base, alpha, gate)

            for gate in ["all_positive", "top_base", "large_intrastate"]:
                for alpha in [0.25, 0.50, 0.75, 1.00]:
                    name = f"recent_max_bridge__{gate}__alpha_{alpha:.2f}"
                    experiments[name] = generic_recent_bridge_values(history, COMMODITY, gas_base, target_year, alpha, gate)

            train = add_marginal_features_by_row_year(train_base, history, state_year, national)
            pred_target = add_marginal_features(pred_base, history, target_year, state_year, national)
            model_outputs = {
                "existing_pow050_topboost": (fit_predict_weighted(train_base, pred_base, "pow050_topboost"), pred_base),
                "existing_top_subset": (fit_predict_top(train_base, pred_base, "subset_top5_pow050"), pred_base),
                "marginal_pow050_top": (fit_predict_marginal_lgbm(train, pred_target, "marginal_pow050_top"), pred_target),
                "marginal_pow070_top": (fit_predict_marginal_lgbm(train, pred_target, "marginal_pow070_top"), pred_target),
            }
            for model_name, (raw_resid, gate_source) in model_outputs.items():
                for gate in ["route_top5", "comm_top5", "positive_top5", "negative_top5", "positive_any_extreme", "negative_any_extreme"]:
                    try:
                        gate_values_arr = gate_values(gate_source, raw_resid, gate)
                    except KeyError:
                        continue
                    for shrink in [0.04, 0.08, 0.12, 0.16, 0.24, 0.32]:
                        name = f"{model_name}__{gate}__shrink_{shrink:.2f}"
                        experiments[name] = corrected_values(gas_base["pred"], raw_resid, shrink, gate_values_arr)

            for name, values in experiments.items():
                pred = base_pred.copy()
                pred.loc[gas_mask, "pred"] = values
                commodity_rows.append(metric_row(split, dataset, name, commodity_target, pred))
                route_rows.append(route_metric_row(split, dataset, name, route_target, pred))

    commodity_split = pd.DataFrame(commodity_rows)
    route_split = pd.DataFrame(route_rows)
    commodity_board = weighted_board(commodity_rows, ["dataset", "experiment"])
    route_board = weighted_board(route_rows, ["dataset", "experiment"])
    commodity_split.to_csv(RESULT_ROOT / "commodity_split_metrics.csv", index=False)
    route_split.to_csv(RESULT_ROOT / "route_split_metrics.csv", index=False)
    commodity_board.to_csv(RESULT_ROOT / "commodity_weighted_metrics.csv", index=False)
    route_board.to_csv(RESULT_ROOT / "route_weighted_metrics.csv", index=False)

    print("\nCOMMODITY TEST TOP BY LARGE RMSE")
    print(
        commodity_board[commodity_board["dataset"].eq("test")]
        .sort_values("weighted_large_rmse")
        .head(20)[["experiment", "weighted_rmse", "weighted_large_rmse", "weighted_large_wmape"]]
        .to_string(index=False)
    )
    print("\nCOMMODITY VAL TOP BY LARGE RMSE")
    print(
        commodity_board[commodity_board["dataset"].eq("val")]
        .sort_values("weighted_large_rmse")
        .head(20)[["experiment", "weighted_rmse", "weighted_large_rmse", "weighted_large_wmape"]]
        .to_string(index=False)
    )
    print("\nROUTE TEST TOP")
    print(route_board[route_board["dataset"].eq("test")].sort_values("weighted_rmse").head(20).to_string(index=False))


if __name__ == "__main__":
    run()
