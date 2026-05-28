from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from faf4_faf5_3yr_tuning_round41_to_55_external_rule_priors import ROUTE, SPLITS, WEIGHTS, metrics, route_sum
from faf4_faf5_3yr_tuning_round471_to_500_commodity_error_guided import ENTITY, commodity_median_base, load_split
from faf4_faf5_3yr_tuning_round571_to_620_route_total_sources_scalar import scalar_normalize
from faf4_faf5_3yr_tuning_round661_to_720_structure_search import load_external_state_year
from faf4_faf5_3yr_tuning_round721_to_780_instability_residual import add_residual_target
from faf4_faf5_3yr_tuning_round781_to_840_focus_instability_residual import (
    FOCUS_AG,
    FOCUS_BULK,
    FOCUS_COMMODITIES,
    FOCUS_FUEL,
    fit_models,
    focus_frame,
    route_pred_to_target,
    route_prediction,
    train_focus_frame,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round841_to_900_focus_delta_allocation"
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)


def weighted_board(metric_df: pd.DataFrame, dataset: str, level: str) -> pd.DataFrame:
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


def focus_shock_features(history: pd.DataFrame, target_year: int) -> pd.DataFrame:
    years = [target_year - 5, target_year - 4, target_year - 3]
    recent_year = target_year - 3
    hist = history[history["year"].isin(years)]
    wide = (
        hist.groupby(ENTITY + ["year"], as_index=False)["tons"]
        .sum()
        .pivot_table(index=ENTITY, columns="year", values="tons", aggfunc="sum")
        .reindex(columns=years)
    )
    if wide.empty:
        return pd.DataFrame(columns=ENTITY + ["is_focus", "is_focus_bulk", "is_focus_ag", "is_focus_fuel", "is_focus_shock"])
    recent = wide[recent_year].fillna(0.0)
    prev_med = wide[[years[0], years[1]]].median(axis=1, skipna=True).fillna(0.0)
    ratio = (recent + 1.0) / (prev_med + 1.0)
    out = wide.reset_index()[ENTITY]
    out["is_focus"] = out["commodity"].isin(FOCUS_COMMODITIES).astype(float)
    out["is_focus_bulk"] = out["commodity"].isin(FOCUS_BULK).astype(float)
    out["is_focus_ag"] = out["commodity"].isin(FOCUS_AG).astype(float)
    out["is_focus_fuel"] = out["commodity"].isin(FOCUS_FUEL).astype(float)
    out["is_focus_shock"] = (((ratio < 0.35) | (ratio > 2.75)).to_numpy(float) * out["is_focus"]).astype(float)
    return out


def allocate_route_delta(commodity_base: pd.DataFrame, route_pred: pd.DataFrame, history: pd.DataFrame, target_year: int, mode: str) -> pd.DataFrame:
    out = commodity_base.copy()
    shock = focus_shock_features(history, target_year)
    out = out.merge(shock, on=ENTITY, how="left").fillna({
        "is_focus": 0.0,
        "is_focus_bulk": 0.0,
        "is_focus_ag": 0.0,
        "is_focus_fuel": 0.0,
        "is_focus_shock": 0.0,
    })
    current = out.groupby(ROUTE, as_index=False)["pred"].sum().rename(columns={"pred": "base_route_pred"})
    route = current.merge(route_pred, on=ROUTE, how="left").fillna({"pred": 0.0})
    route["delta"] = route["pred"] - route["base_route_pred"]
    out = out.merge(route[ROUTE + ["delta"]], on=ROUTE, how="left")

    if mode == "scalar_all":
        return scalar_normalize(commodity_base, route_pred_to_target(route_pred), strength=1.0, cap=(0.85, 1.15))

    if mode == "focus_delta":
        weight = out["pred"].clip(lower=0.0) * out["is_focus"]
    elif mode == "focus_shock_delta":
        weight = out["pred"].clip(lower=0.0) * out["is_focus_shock"]
    elif mode == "focus_bulk_delta":
        weight = out["pred"].clip(lower=0.0) * np.maximum(out["is_focus_bulk"], out["is_focus_shock"])
    elif mode == "focus_hybrid_delta":
        weight = out["pred"].clip(lower=0.0) * (0.50 * out["is_focus"] + 0.75 * out["is_focus_shock"])
    else:
        raise KeyError(mode)

    fallback = out["pred"].clip(lower=0.0)
    weight_sum = weight.groupby([out["origin"], out["destination"]]).transform("sum")
    fallback_sum = fallback.groupby([out["origin"], out["destination"]]).transform("sum")
    share = np.where(weight_sum > 0.0, weight / weight_sum, np.where(fallback_sum > 0.0, fallback / fallback_sum, 0.0))
    out["pred"] = (out["pred"] + out["delta"] * share).clip(lower=0.0)

    return out[ENTITY + ["commodity_group", "pred"]]


def add_metric_rows(rows, experiment, split, dataset, route_target, commodity_target, route_pred, commodity_pred) -> None:
    route = route_target.rename(columns={"tons": "target"}).merge(route_pred, on=ROUTE, how="left").fillna({"pred": 0.0})
    rows.append({"experiment": experiment, "split": split, "dataset": dataset, "level": "route", **metrics(route["target"], route["pred"])})
    comm = commodity_target.merge(commodity_pred[ENTITY + ["pred"]], on=ENTITY, how="left").fillna({"pred": 0.0})
    rows.append({"experiment": experiment, "split": split, "dataset": dataset, "level": "commodity", **metrics(comm["tons"], comm["pred"])})


def route_rmse_breakdown(split: str, dataset: str, experiment: str, route_target: pd.DataFrame, route_pred: pd.DataFrame) -> pd.DataFrame:
    route = route_target.rename(columns={"tons": "target"}).merge(route_pred, on=ROUTE, how="left").fillna({"pred": 0.0})
    route["squared_error"] = (route["target"] - route["pred"]) ** 2
    route["abs_error"] = (route["target"] - route["pred"]).abs()
    out = route.copy()
    out["split"] = split
    out["dataset"] = dataset
    out["experiment"] = experiment
    out["route_rmse"] = np.sqrt(out["squared_error"])
    return out[["experiment", "split", "dataset"] + ROUTE + ["target", "pred", "route_rmse", "abs_error"]]


def commodity_rmse_breakdown(split: str, dataset: str, experiment: str, commodity_target: pd.DataFrame, commodity_pred: pd.DataFrame) -> pd.DataFrame:
    comm = commodity_target.merge(commodity_pred[ENTITY + ["pred"]], on=ENTITY, how="left").fillna({"pred": 0.0})
    comm["error"] = comm["tons"] - comm["pred"]
    out = (
        comm.groupby(["commodity"], as_index=False)
        .agg(
            n=("tons", "size"),
            actual=("tons", "sum"),
            pred=("pred", "sum"),
            rmse=("error", lambda s: float(np.sqrt(np.mean(np.square(s))))),
            mae=("error", lambda s: float(np.mean(np.abs(s)))),
            sse=("error", lambda s: float(np.sum(np.square(s)))),
        )
        .sort_values("rmse", ascending=False)
    )
    out["split"] = split
    out["dataset"] = dataset
    out["experiment"] = experiment
    return out[["experiment", "split", "dataset", "commodity", "n", "actual", "pred", "rmse", "mae", "sse"]]


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    metric_rows = []
    route_breakdowns = []
    commodity_breakdowns = []
    leakage_rows = []

    specs = [
        ("hgb_focus_resid", "commodity_instability_gate", 0.16),
        ("hybrid_extra_hgb", "commodity_instability_gate", 0.16),
        ("rf_focus_resid", "commodity_instability_gate", 0.16),
    ]
    allocation_modes = ["scalar_all", "focus_delta", "focus_shock_delta", "focus_bulk_delta", "focus_hybrid_delta"]

    for split in SPLITS:
        raw = load_split(split)
        cases = [
            ("val", raw["train"], raw["val"], raw["val_commodity"]),
            ("test", pd.concat([raw["train"], raw["context"]], ignore_index=True), raw["test"], raw["test_commodity"]),
        ]
        for dataset, history, route_target, commodity_target in cases:
            target_year = int(route_target["year"].iloc[0])
            train = add_residual_target(train_focus_frame(history, state_year, national), "prior_shrink075")
            pred_frame = focus_frame(history, route_target[ROUTE], target_year, state_year, national)
            leakage_rows.append({"split": split, "dataset": dataset, "target_year": target_year, "max_available_through_year": int(pred_frame["available_through_year"].max())})
            raw_resids = fit_models(train, pred_frame)
            commodity_base = commodity_median_base(history, commodity_target, target_year).rename(columns={"median3": "pred"})[
                ENTITY + ["commodity_group", "pred"]
            ]

            anchor_route = pred_frame[ROUTE + ["prior_shrink075"]].rename(columns={"prior_shrink075": "pred"})
            anchor_comm = scalar_normalize(commodity_base, route_pred_to_target(anchor_route), strength=1.0, cap=(0.85, 1.15))
            add_metric_rows(metric_rows, "prior_shrink075__scalar_all", split, dataset, route_target, commodity_target, anchor_route, anchor_comm)

            for model_name, gate_name, shrink in specs:
                route_pred = route_prediction(pred_frame, raw_resids[model_name], pred_frame[gate_name].to_numpy(float), shrink)
                for mode in allocation_modes:
                    exp = f"{model_name}__{gate_name}__shrink_{shrink:.2f}__alloc_{mode}"
                    comm_pred = allocate_route_delta(commodity_base, route_pred, history, target_year, mode)
                    route_from_comm = route_sum(comm_pred.rename(columns={"pred": "pred_group"})).rename(columns={"pred": "pred"})
                    add_metric_rows(metric_rows, exp, split, dataset, route_target, commodity_target, route_from_comm, comm_pred)
                    if dataset == "val":
                        route_breakdowns.append(route_rmse_breakdown(split, dataset, exp, route_target, route_from_comm))
                        commodity_breakdowns.append(commodity_rmse_breakdown(split, dataset, exp, commodity_target, comm_pred))

    metric_df = pd.DataFrame(metric_rows)
    metric_df.to_csv(RESULT_ROOT / "split_metrics.csv", index=False)
    pd.DataFrame(leakage_rows).to_csv(RESULT_ROOT / "leakage_audit.csv", index=False)
    pd.concat(route_breakdowns, ignore_index=True).to_csv(RESULT_ROOT / "val_route_rmse_breakdown.csv", index=False)
    pd.concat(commodity_breakdowns, ignore_index=True).to_csv(RESULT_ROOT / "val_commodity_rmse_breakdown.csv", index=False)
    for dataset in ["val", "test"]:
        for level in ["route", "commodity"]:
            board = weighted_board(metric_df, dataset, level)
            board.to_csv(RESULT_ROOT / f"{dataset}_{level}_weighted_leaderboard.csv", index=False)
            print(f"\n{dataset} {level} leaderboard")
            print(board.head(30).to_string(index=False))


if __name__ == "__main__":
    run()
