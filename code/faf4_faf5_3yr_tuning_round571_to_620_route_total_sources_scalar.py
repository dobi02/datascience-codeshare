from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from faf4_faf5_3yr_tuning_round14_external_residual import load_external_state_year
from faf4_faf5_3yr_tuning_round41_to_55_external_rule_priors import ROUTE, SPLITS, WEIGHTS, metrics, route_sum
from faf4_faf5_3yr_tuning_round321_to_360_alternative_baselines import (
    apply_log_residual,
    fit_fe_lgb,
    movement_gate,
    route_frame_custom,
    training_examples_custom,
)
from faf4_faf5_3yr_tuning_round361_to_410_test_rmse_alt_baseline_refine import add_residual_target, apply_residual, gate
from faf4_faf5_3yr_tuning_round431_to_440_test_rmse_fine_same_features import fit_route_cats_base
from faf4_faf5_3yr_tuning_round471_to_500_commodity_error_guided import ENTITY, commodity_median_base, load_split
from faf4_faf5_3yr_tuning_round501_to_540_top_commodity_shock_models import make_focus_prediction, select_focus_models


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round571_to_620_route_total_sources_scalar"


def route_total(df: pd.DataFrame, pred_col: str = "pred") -> pd.DataFrame:
    return df[ROUTE + [pred_col]].rename(columns={pred_col: "route_target_pred"})


def scalar_normalize(
    commodity_pred: pd.DataFrame,
    route_target: pd.DataFrame,
    strength: float = 1.0,
    cap: tuple[float, float] | None = None,
) -> pd.DataFrame:
    out = commodity_pred.merge(route_target, on=ROUTE, how="left")
    out["route_target_pred"] = out["route_target_pred"].fillna(0.0).clip(lower=0.0)
    out["current_route"] = out.groupby(ROUTE)["pred"].transform("sum")
    full_ratio = (out["route_target_pred"] + 1.0) / (out["current_route"] + 1.0)
    ratio = 1.0 + strength * (full_ratio - 1.0)
    if cap is not None:
        ratio = ratio.clip(cap[0], cap[1])
    out["pred"] = (out["pred"] * ratio).clip(lower=0.0)
    return out[ENTITY + ["commodity_group", "pred"]]


def add_metric_rows(rows, experiment, split, dataset, route_target, commodity_target, pred) -> None:
    comm = commodity_target.merge(pred[ENTITY + ["pred"]], on=ENTITY, how="left").fillna({"pred": 0.0})
    rows.append({"experiment": experiment, "split": split, "dataset": dataset, "level": "commodity", **metrics(comm["tons"], comm["pred"])})
    route_pred = route_sum(pred.rename(columns={"pred": "pred_group"})).rename(columns={"pred": "pred"})
    route = route_target.rename(columns={"tons": "target"}).merge(route_pred, on=ROUTE, how="left").fillna({"pred": 0.0})
    rows.append({"experiment": experiment, "split": split, "dataset": dataset, "level": "route", **metrics(route["target"], route["pred"])})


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


def route_sources(history: pd.DataFrame, route_target: pd.DataFrame, target_year: int, state_year: pd.DataFrame, national: pd.DataFrame) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}

    rb20 = route_frame_custom(history, route_target[ROUTE], target_year, state_year, national, "route_blend20_avg3")
    out["route_blend20_avg3_prior075"] = route_total(rb20, "prior_shrink075")
    train_rb20 = training_examples_custom(history, state_year, national, "route_blend20_avg3")
    rb20 = rb20.copy()
    rb20["anchor_pred"] = rb20["prior_shrink075"].fillna(0.0).clip(lower=0.0)
    raw = fit_fe_lgb(train_rb20, rb20)
    g = movement_gate(rb20, "directional_under")
    out["route_blend20_avg3_prior075_fe_lgb_du_0.060"] = apply_log_residual(rb20, raw, g, 0.060).rename(columns={"pred": "route_target_pred"})

    rb10 = route_frame_custom(history, route_target[ROUTE], target_year, state_year, national, "route_blend10_wmean")
    out["route_blend10_wmean_prior075"] = route_total(rb10, "prior_shrink075")
    train_rb10 = add_residual_target(training_examples_custom(history, state_year, national, "route_blend10_wmean"), "prior_shrink075")
    pred_rb10 = rb10.copy()
    pred_rb10["anchor_pred"] = pred_rb10["prior_shrink075"].fillna(0.0).clip(lower=0.0)
    raw_cats = fit_route_cats_base(train_rb10, pred_rb10)
    g_cats = gate(pred_rb10, "directional_under", raw_cats)
    out["route_blend10_wmean_prior075_route_cats_du_0.162"] = apply_residual(pred_rb10, raw_cats, g_cats, 0.162).rename(
        columns={"pred": "route_target_pred"}
    )
    return out


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    metric_rows = []
    leakage_rows = []
    selection_rows = []

    strengths = [0.50, 0.75, 1.00]
    caps: dict[str, tuple[float, float] | None] = {
        "uncapped": None,
        "cap_075_130": (0.75, 1.30),
        "cap_085_115": (0.85, 1.15),
    }

    for split in SPLITS:
        raw = load_split(split)
        cases = [
            ("val", raw["train"], raw["val"], raw["val_commodity"]),
            ("test", pd.concat([raw["train"], raw["context"]], ignore_index=True), raw["test"], raw["test_commodity"]),
        ]
        for dataset, history, target_route, target_comm in cases:
            target_year = int(target_route["year"].iloc[0])
            selected = select_focus_models(history)
            selected["split"] = split
            selected["dataset"] = dataset
            selection_rows.append(selected)
            leakage_rows.append({"split": split, "dataset": dataset, "target_year": target_year, "max_feature_year": target_year - 3})

            mixes = {
                "median3_mix": commodity_median_base(history, target_comm, target_year).rename(columns={"median3": "pred"})[
                    ENTITY + ["commodity_group", "pred"]
                ],
                "top_shrink010_mix": make_focus_prediction(history, target_comm, target_year, selected, shrink=0.10),
                "top_shrink025_mix": make_focus_prediction(history, target_comm, target_year, selected, shrink=0.25),
            }
            for mix_name, mix_pred in mixes.items():
                add_metric_rows(metric_rows, mix_name, split, dataset, target_route, target_comm, mix_pred)

            sources = route_sources(history, target_route, target_year, state_year, national)
            for source_name, source_pred in sources.items():
                for mix_name, mix_pred in mixes.items():
                    for strength in strengths:
                        for cap_name, cap in caps.items():
                            pred = scalar_normalize(mix_pred, source_pred, strength=strength, cap=cap)
                            add_metric_rows(
                                metric_rows,
                                f"{mix_name}__{source_name}__scalar_{strength:.2f}__{cap_name}",
                                split,
                                dataset,
                                target_route,
                                target_comm,
                                pred,
                            )

    metric_df = pd.DataFrame(metric_rows)
    metric_df.to_csv(RESULT_ROOT / "split_metrics.csv", index=False)
    pd.DataFrame(leakage_rows).to_csv(RESULT_ROOT / "leakage_audit.csv", index=False)
    pd.concat(selection_rows, ignore_index=True).to_csv(RESULT_ROOT / "focus_commodity_model_selection.csv", index=False)

    for dataset in ["val", "test"]:
        for level in ["route", "commodity"]:
            board = weighted_board(metric_df, dataset, level)
            board.to_csv(RESULT_ROOT / f"{dataset}_{level}_weighted_leaderboard.csv", index=False)
            print(f"\n{dataset} {level} leaderboard")
            print(board.head(30).to_string(index=False))


if __name__ == "__main__":
    run()
