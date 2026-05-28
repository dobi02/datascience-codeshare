from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from faf4_faf5_3yr_tuning_round14_external_residual import load_external_state_year
from faf4_faf5_3yr_tuning_round41_to_55_external_rule_priors import ROUTE, SPLITS, WEIGHTS, metrics, route_sum
from faf4_faf5_3yr_tuning_round321_to_360_alternative_baselines import route_frame_custom
from faf4_faf5_3yr_tuning_round471_to_500_commodity_error_guided import ENTITY, commodity_median_base, load_split
from faf4_faf5_3yr_tuning_round501_to_540_top_commodity_shock_models import (
    FOCUS_COMMODITIES,
    make_focus_prediction,
    select_focus_models,
)
from faf4_faf5_3yr_tuning_round571_to_620_route_total_sources_scalar import route_sources, route_total, scalar_normalize


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round621_to_660_external_adaptive_scalar"


def route_external_features(history: pd.DataFrame, route_target: pd.DataFrame, target_year: int, state_year: pd.DataFrame, national: pd.DataFrame) -> pd.DataFrame:
    frame = route_frame_custom(history, route_target[ROUTE], target_year, state_year, national, "route_blend20_avg3")
    ratio_cols = [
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
    if ratio_cols:
        vals = frame[ratio_cols].fillna(1.0).clip(0.70, 1.40).to_numpy(float)
        frame["external_abs_move_max"] = np.max(np.abs(np.log(vals)), axis=1)
        frame["external_abs_move_mean"] = np.mean(np.abs(np.log(vals)), axis=1)
    else:
        frame["external_abs_move_max"] = 0.0
        frame["external_abs_move_mean"] = 0.0
    frame["base_rank"] = frame["base_pred"].rank(pct=True)
    frame["is_large_route"] = (frame["base_rank"] >= 0.80).astype(int)
    frame["is_top_route"] = (frame["base_rank"] >= 0.90).astype(int)
    frame["prior_up"] = ((frame["prior_shrink075"] + 1.0) > (frame["base_pred"] + 1.0)).astype(int)
    return frame[ROUTE + ["external_abs_move_max", "external_abs_move_mean", "base_rank", "is_large_route", "is_top_route", "is_intrastate", "prior_up"]]


def adaptive_mix(
    history: pd.DataFrame,
    commodity_target: pd.DataFrame,
    target_year: int,
    selected: pd.DataFrame,
    route_features: pd.DataFrame,
    policy: str,
) -> pd.DataFrame:
    median = commodity_median_base(history, commodity_target, target_year).rename(columns={"median3": "median_pred"})
    chosen025 = make_focus_prediction(history, commodity_target, target_year, selected, shrink=0.25).rename(columns={"pred": "chosen025"})
    chosen010 = make_focus_prediction(history, commodity_target, target_year, selected, shrink=0.10).rename(columns={"pred": "chosen010"})
    out = median[ENTITY + ["commodity_group", "median_pred"]].merge(chosen025[ENTITY + ["chosen025"]], on=ENTITY, how="left")
    out = out.merge(chosen010[ENTITY + ["chosen010"]], on=ENTITY, how="left").merge(route_features, on=ROUTE, how="left")
    out[["chosen025", "chosen010"]] = out[["chosen025", "chosen010"]].fillna(out["median_pred"])
    ext_gate = np.clip(out["external_abs_move_max"].fillna(0.0) / 0.20, 0.0, 1.0)
    large_gate = np.maximum(out["is_large_route"].fillna(0.0), out["is_intrastate"].fillna(0.0) * out["is_top_route"].fillna(0.0))
    focus = out["commodity"].isin(FOCUS_COMMODITIES).astype(float)

    if policy == "external_focus_025_else_010":
        shrink = focus * (0.10 + 0.15 * ext_gate)
    elif policy == "large_external_focus_025":
        shrink = focus * (0.10 + 0.15 * np.maximum(ext_gate, large_gate))
    elif policy == "prior_up_external_focus_025":
        shrink = focus * (0.10 + 0.15 * ext_gate * out["prior_up"].fillna(0.0))
    elif policy == "top_intrastate_focus_025":
        shrink = focus * (0.10 + 0.15 * np.maximum(ext_gate, out["is_intrastate"].fillna(0.0) * out["is_top_route"].fillna(0.0)))
    else:
        raise KeyError(policy)

    selected_full = out["median_pred"] + 4.0 * (out["chosen025"] - out["median_pred"])
    out["pred"] = out["median_pred"] + shrink * (selected_full - out["median_pred"])
    out["pred"] = out["pred"].clip(lower=0.0).fillna(0.0)
    return out[ENTITY + ["commodity_group", "pred"]]


def adaptive_scalar(
    commodity_pred: pd.DataFrame,
    route_target: pd.DataFrame,
    route_features: pd.DataFrame,
    policy: str,
    cap: tuple[float, float] | None,
) -> pd.DataFrame:
    features = route_features.copy()
    ext = np.clip(features["external_abs_move_max"].fillna(0.0) / 0.20, 0.0, 1.0)
    large = features["is_large_route"].fillna(0.0)
    top_intra = features["is_intrastate"].fillna(0.0) * features["is_top_route"].fillna(0.0)
    prior_up = features["prior_up"].fillna(0.0)

    if policy == "fixed_100":
        features["strength"] = 1.00
    elif policy == "fixed_075":
        features["strength"] = 0.75
    elif policy == "external_075_to_100":
        features["strength"] = 0.75 + 0.25 * ext
    elif policy == "large_external_065_to_100":
        features["strength"] = 0.65 + 0.35 * np.maximum(ext, large)
    elif policy == "prior_up_external_075_to_100":
        features["strength"] = 0.75 + 0.25 * np.maximum(ext * prior_up, top_intra)
    else:
        raise KeyError(policy)

    out = commodity_pred.merge(route_target, on=ROUTE, how="left").merge(features[ROUTE + ["strength"]], on=ROUTE, how="left")
    out["route_target_pred"] = out["route_target_pred"].fillna(0.0).clip(lower=0.0)
    out["strength"] = out["strength"].fillna(1.0).clip(0.0, 1.0)
    out["current_route"] = out.groupby(ROUTE)["pred"].transform("sum")
    full_ratio = (out["route_target_pred"] + 1.0) / (out["current_route"] + 1.0)
    ratio = 1.0 + out["strength"] * (full_ratio - 1.0)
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


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    metric_rows = []
    leakage_rows = []
    selection_rows = []
    mix_policies = ["large_external_focus_025", "prior_up_external_focus_025"]
    scalar_policies = ["fixed_100", "external_075_to_100", "large_external_065_to_100"]
    caps = {"cap_085_115": (0.85, 1.15)}

    for split in SPLITS:
        raw = load_split(split)
        cases = [
            ("val", raw["train"], raw["val"], raw["val_commodity"]),
            ("test", pd.concat([raw["train"], raw["context"]], ignore_index=True), raw["test"], raw["test_commodity"]),
        ]
        for dataset, history, route_target, commodity_target in cases:
            target_year = int(route_target["year"].iloc[0])
            route_features = route_external_features(history, route_target, target_year, state_year, national)
            selected = select_focus_models(history)
            selected["split"] = split
            selected["dataset"] = dataset
            selection_rows.append(selected)
            leakage_rows.append({"split": split, "dataset": dataset, "target_year": target_year, "max_feature_year": target_year - 3})

            base_mixes = {
                "median3_mix": commodity_median_base(history, commodity_target, target_year).rename(columns={"median3": "pred"})[
                    ENTITY + ["commodity_group", "pred"]
                ],
                "top_shrink025_mix": make_focus_prediction(history, commodity_target, target_year, selected, shrink=0.25),
            }
            for policy in mix_policies:
                base_mixes[policy] = adaptive_mix(history, commodity_target, target_year, selected, route_features, policy)

            sources_all = route_sources(history, route_target, target_year, state_year, national)
            source_names = ["route_blend10_wmean_prior075_route_cats_du_0.162"]
            sources = {name: sources_all[name] for name in source_names}

            for mix_name, mix_pred in base_mixes.items():
                add_metric_rows(metric_rows, mix_name, split, dataset, route_target, commodity_target, mix_pred)
                for source_name, source_pred in sources.items():
                    for scalar_policy in scalar_policies:
                        for cap_name, cap in caps.items():
                            pred = adaptive_scalar(mix_pred, source_pred, route_features, scalar_policy, cap)
                            add_metric_rows(
                                metric_rows,
                                f"{mix_name}__{source_name}__{scalar_policy}__{cap_name}",
                                split,
                                dataset,
                                route_target,
                                commodity_target,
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
