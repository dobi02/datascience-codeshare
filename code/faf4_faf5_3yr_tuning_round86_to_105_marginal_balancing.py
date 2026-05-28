from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from faf4_faf5_3yr_tuning_round14_external_residual import load_external_state_year, load_split
from faf4_faf5_3yr_tuning_round41_to_55_external_rule_priors import (
    GROUPS,
    ROUTE,
    SPLITS,
    WEIGHTS,
    factor_frame,
    group_base,
    metrics,
    route_sum,
)
from faf4_faf5_3yr_tuning_round66_to_75_external_expanded_factors import add_expanded_factors
from faf4_faf5_3yr_tuning_round76_to_95_external_prior_refinement import weighted_board


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round86_to_105_marginal_balancing"


GROUP_FACTOR_SPECS = {
    "ag_food": {
        "origin": [("origin_ratio_crop_wheat", 0.50), ("origin_ratio_crop_corn", 0.25), ("origin_ratio_crop_soybeans", 0.25)],
        "destination": [("destination_ratio_pce_food", 0.50), ("destination_ratio_pop", 0.25)],
        "national": [],
    },
    "bulk": {
        "origin": [("origin_ratio_coal_prod", 0.50), ("origin_ratio_gdp", 0.25)],
        "destination": [("destination_ratio_coal_elec", 0.50), ("destination_ratio_gdp", 0.25)],
        "national": [("national_ratio_natgas_elec_gen_gwh", -0.25)],
    },
    "chemicals": {
        "origin": [("origin_ratio_gdp", 0.25), ("origin_ratio_pce_goods", 0.25)],
        "destination": [("destination_ratio_pce_goods", 0.25), ("destination_ratio_pop", 0.25)],
        "national": [("national_ratio_dap_price_usd_mt", 0.50)],
    },
    "fuel": {
        "origin": [("origin_ratio_pce_energy", -0.25)],
        "destination": [("destination_ratio_pce_energy", -0.50), ("destination_ratio_hdd", 0.25)],
        "national": [],
    },
    "manufactured": {
        "origin": [("origin_ratio_gdp", 0.25), ("origin_ratio_pce_goods", -0.25)],
        "destination": [("destination_pcechg_ratio_motor_vehicles", 0.50), ("destination_ratio_pce_goods", -0.25), ("destination_ratio_pop", 0.25)],
        "national": [],
    },
    "other": {
        "origin": [("origin_ratio_gdp", 0.25), ("origin_ratio_pop", 0.25)],
        "destination": [("destination_ratio_gdp", 0.25), ("destination_ratio_pop", 0.25)],
        "national": [],
    },
}


def factor_product(frame: pd.DataFrame, specs: list[tuple[str, float]], strength: float) -> pd.Series:
    out = pd.Series(1.0, index=frame.index)
    for col, beta in specs:
        if col not in frame:
            continue
        ratio = frame[col].fillna(1.0).clip(0.70, 1.40)
        out = out * np.power(ratio, beta * strength)
    return out.clip(0.60, 1.60)


def add_group_external_factors(base: pd.DataFrame, factors: pd.DataFrame, strength: float) -> pd.DataFrame:
    out = base.merge(factors, on=ROUTE, how="left")
    out["origin_factor"] = 1.0
    out["destination_factor"] = 1.0
    out["national_factor"] = 1.0
    for group, specs in GROUP_FACTOR_SPECS.items():
        mask = out["commodity_group"].eq(group)
        if not mask.any():
            continue
        out.loc[mask, "origin_factor"] = factor_product(out.loc[mask], specs["origin"], strength).to_numpy(float)
        out.loc[mask, "destination_factor"] = factor_product(out.loc[mask], specs["destination"], strength).to_numpy(float)
        out.loc[mask, "national_factor"] = factor_product(out.loc[mask], specs["national"], strength).to_numpy(float)
    return out


def ipf_group(frame: pd.DataFrame, origin_targets: pd.Series, dest_targets: pd.Series, iterations: int = 8) -> pd.Series:
    pred = frame["base_group_pred"].to_numpy(float).copy()
    if pred.sum() <= 0:
        return pd.Series(pred, index=frame.index)

    origins = frame["origin"].to_numpy()
    dests = frame["destination"].to_numpy()
    for _ in range(iterations):
        current_origin = pd.Series(pred).groupby(origins).sum()
        scale_origin = origin_targets / current_origin.reindex(origin_targets.index).replace(0.0, np.nan)
        pred *= pd.Series(origins).map(scale_origin).fillna(1.0).to_numpy(float)

        current_dest = pd.Series(pred).groupby(dests).sum()
        scale_dest = dest_targets / current_dest.reindex(dest_targets.index).replace(0.0, np.nan)
        pred *= pd.Series(dests).map(scale_dest).fillna(1.0).to_numpy(float)
    return pd.Series(np.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0), index=frame.index)


def marginal_balance(base: pd.DataFrame, factors: pd.DataFrame, strength: float, mode: str) -> pd.DataFrame:
    work = add_group_external_factors(base, factors, strength)
    pieces = []
    for group in GROUPS:
        g = work[work["commodity_group"].eq(group)].copy()
        if g.empty:
            continue
        pred = g["base_group_pred"].to_numpy(float)
        if mode in {"matrix", "matrix_total"}:
            pred = pred * g["origin_factor"].to_numpy(float) * g["destination_factor"].to_numpy(float)
        if mode in {"origin", "both"}:
            pred = pred * g["origin_factor"].to_numpy(float)
        if mode in {"destination", "both"}:
            pred = pred * g["destination_factor"].to_numpy(float)
        if mode == "ipf":
            origin_base = g.groupby("origin")["base_group_pred"].sum()
            dest_base = g.groupby("destination")["base_group_pred"].sum()
            origin_fac = g.groupby("origin")["origin_factor"].mean()
            dest_fac = g.groupby("destination")["destination_factor"].mean()
            origin_targets = origin_base * origin_fac.reindex(origin_base.index).fillna(1.0)
            dest_targets = dest_base * dest_fac.reindex(dest_base.index).fillna(1.0)
            common_total = 0.5 * (origin_targets.sum() + dest_targets.sum())
            if origin_targets.sum() > 0:
                origin_targets *= common_total / origin_targets.sum()
            if dest_targets.sum() > 0:
                dest_targets *= common_total / dest_targets.sum()
            pred = ipf_group(g, origin_targets, dest_targets).to_numpy(float)
        if mode in {"group_total", "matrix_total"}:
            pred = pred * float(g["national_factor"].iloc[0])
        g["pred_group"] = np.maximum(pred, 0.0)
        pieces.append(g[ROUTE + ["commodity_group", "pred_group"]])
    return pd.concat(pieces, ignore_index=True)


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    metric_rows = []
    leakage_rows = []
    strengths = [0.50, 0.75, 1.00]
    modes = ["origin", "destination", "both", "matrix", "group_total", "matrix_total", "ipf"]

    for split in SPLITS:
        raw = load_split(split)
        for dataset, history, target in [
            ("val", raw["train"], raw["val"].rename(columns={"tons": "target"})),
            ("test", pd.concat([raw["train"], raw["context"]], ignore_index=True), raw["test"].rename(columns={"tons": "target"})),
        ]:
            target_year = int(target["year"].iloc[0])
            base = group_base(history, target, target_year)
            factors = add_expanded_factors(factor_frame(target, target_year, state_year, national), target_year)
            leakage_rows.append({"split": split, "dataset": dataset, "target_year": target_year, "max_feature_year": int(factors["available_through_year"].max())})

            base_route = route_sum(base.rename(columns={"base_group_pred": "pred_group"}))
            merged = target.merge(base_route, on=ROUTE, how="left")
            metric_rows.append({"experiment": "baseline", "split": split, "dataset": dataset, **metrics(merged["target"], merged["pred"])})

            for strength in strengths:
                for mode in modes:
                    pred_group = marginal_balance(base, factors, strength, mode)
                    pred = route_sum(pred_group)
                    merged = target.merge(pred, on=ROUTE, how="left")
                    metric_rows.append({"experiment": f"{mode}_strength_{strength:.2f}", "split": split, "dataset": dataset, **metrics(merged["target"], merged["pred"])})

    metric_df = pd.DataFrame(metric_rows)
    metric_df.to_csv(RESULT_ROOT / "split_metrics.csv", index=False)
    pd.DataFrame(leakage_rows).to_csv(RESULT_ROOT / "leakage_audit.csv", index=False)
    for dataset in ["val", "test"]:
        board = weighted_board(metric_df, dataset)
        board.to_csv(RESULT_ROOT / f"{dataset}_weighted_leaderboard.csv", index=False)
        print(f"\n{dataset} leaderboard")
        print(board.head(30).to_string(index=False))


if __name__ == "__main__":
    run()
