from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_log_error, r2_score

from faf4_faf5_3yr_tuning_round14_external_residual import load_external_state_year, load_split
from faf4_faf5_3yr_tuning_round41_to_55_external_rule_priors import (
    GROUPS,
    ROUTE,
    SPLITS,
    WEIGHTS,
    Rule,
    apply_rule_combo,
    combo_rules,
    factor_frame,
    group_base,
    route_sum,
)
from faf4_faf5_3yr_tuning_round56_to_65_external_prior_cleaning import clean_combo


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "processed_data"
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round66_to_75_external_expanded_factors"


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


def pce_change_ratios(feature_year: int) -> pd.DataFrame:
    pce = pd.read_csv(DATA_ROOT / "pce_by_state_real_2017_changes.csv")
    keep = {
        "Motor vehicles and parts": "motor_vehicles",
        "Furnishings and durable household equipment": "furnishings",
        "Clothing and footwear": "clothing",
        "Transportation services": "transport_services",
        "Gasoline and other energy goods": "energy_goods",
        "Goods": "goods",
        "Durable goods": "durable",
        "Nondurable goods": "nondurable",
        "Food and beverages purchased for off-premises consumption": "food_home",
    }
    pce = pce[pce["category"].isin(keep) & pce["current_year"].eq(feature_year)].copy()
    pce["category"] = pce["category"].map(keep)
    pce["growth_ratio"] = (1.0 + pce["pce_growth_rate"]).clip(0.80, 1.25)
    wide = pce.pivot_table(index="state_name", columns="category", values="growth_ratio", aggfunc="mean").reset_index()
    wide.columns = ["state_name"] + [f"pcechg_ratio_{c}" for c in wide.columns[1:]]
    return wide


def add_expanded_factors(factors: pd.DataFrame, target_year: int) -> pd.DataFrame:
    feature_year = target_year - 3
    out = factors.copy()

    pcechg = pce_change_ratios(feature_year)
    for side in ROUTE:
        side_df = pcechg.rename(columns={"state_name": side}).add_prefix(f"{side}_")
        side_df = side_df.rename(columns={f"{side}_{side}": side})
        out = out.merge(side_df, on=side, how="left")
    for col in [c for c in pcechg.columns if c != "state_name"]:
        o = f"origin_{col}"
        d = f"destination_{col}"
        if o in out and d in out:
            out[f"od_avg_{col}"] = out[[o, d]].mean(axis=1)

    # Per-capita/intensity ratios are ratios of ratios, still cutoff-safe because both inputs are in factor_frame.
    derived = {}
    for side in ROUTE + ["od_avg"]:
        for num, den, name in [
            ("ratio_gdp", "ratio_pop", "gdp_per_capita"),
            ("ratio_pce_goods", "ratio_pop", "pce_goods_per_capita"),
            ("ratio_pce_durable", "ratio_pop", "pce_durable_per_capita"),
            ("ratio_pce_energy", "ratio_pop", "pce_energy_per_capita"),
            ("ratio_income", "ratio_pop", "income_per_capita_proxy"),
        ]:
            ncol = f"{side}_{num}"
            dcol = f"{side}_{den}"
            if ncol in out and dcol in out:
                derived[f"{side}_ratio_{name}"] = (out[ncol] / out[dcol].replace(0.0, np.nan)).clip(0.75, 1.35).fillna(1.0)
    if derived:
        out = pd.concat([out, pd.DataFrame(derived, index=out.index)], axis=1)

    out = out.fillna(1.0)
    if not out["available_through_year"].le(target_year - 3).all():
        raise AssertionError(f"Leakage failed for target_year={target_year}")
    return out


def expanded_combos() -> dict[str, list[Rule]]:
    base = combo_rules()
    fuel = Rule("round66", "fuel_energy_pce_beta_-0.25", ("fuel",), "destination_ratio_pce_energy", "route", -0.25)
    ag = Rule("round66", "ag_wheat_origin_beta_+0.25", ("ag_food",), "origin_ratio_crop_wheat", "route", 0.25)
    manufactured = Rule("round66", "manufactured_beta_-0.50", ("manufactured",), "destination_ratio_pce_goods", "route", -0.50)
    pop = Rule("round66", "all_population_beta_+0.25", tuple(GROUPS), "od_avg_ratio_pop", "route", 0.25)
    fert = Rule("round66", "chem_fert_dap_inverse_beta_-1.00", ("chemicals",), "national_ratio_dap_price_usd_mt", "route", 1.00)

    motor = Rule("round67", "manufactured_motor_pcechg_beta_+0.25", ("manufactured",), "destination_pcechg_ratio_motor_vehicles", "route", 0.25)
    furnishings = Rule("round67", "manufactured_furnishings_pcechg_beta_+0.25", ("manufactured",), "destination_pcechg_ratio_furnishings", "route", 0.25)
    clothing = Rule("round67", "manufactured_clothing_pcechg_beta_+0.25", ("manufactured",), "destination_pcechg_ratio_clothing", "route", 0.25)
    energy_chg = Rule("round68", "fuel_energy_pcechg_beta_-0.25", ("fuel",), "destination_pcechg_ratio_energy_goods", "route", -0.25)
    transport_chg = Rule("round68", "all_transport_services_pcechg_beta_+0.25", tuple(GROUPS), "od_avg_pcechg_ratio_transport_services", "route", 0.25)
    durable_pc = Rule("round69", "manufactured_durable_pc_beta_+0.25", ("manufactured",), "destination_ratio_pce_durable_per_capita", "route", 0.25)
    goods_pc = Rule("round69", "manufactured_goods_pc_beta_+0.25", ("manufactured",), "destination_ratio_pce_goods_per_capita", "route", 0.25)
    gdp_pc = Rule("round70", "all_gdp_pc_beta_+0.25", tuple(GROUPS), "od_avg_ratio_gdp_per_capita", "route", 0.25)
    income_pc = Rule("round70", "all_income_pc_beta_+0.25", tuple(GROUPS), "od_avg_ratio_income_per_capita_proxy", "route", 0.25)

    combos = {
        "base_combo_all_top5": base["combo_all_top5"],
        "combo_top5_plus_motor": [fuel, ag, manufactured, pop, fert, motor],
        "combo_top5_plus_furnishings": [fuel, ag, manufactured, pop, fert, furnishings],
        "combo_top5_plus_energychg": [fuel, ag, manufactured, pop, fert, energy_chg],
        "combo_top5_plus_transportchg": [fuel, ag, manufactured, pop, fert, transport_chg],
        "combo_top5_plus_gdp_pc": [fuel, ag, manufactured, pop, fert, gdp_pc],
        "combo_top5_plus_income_pc": [fuel, ag, manufactured, pop, fert, income_pc],
        "combo_manufacturing_detail": [fuel, ag, pop, fert, motor, furnishings, clothing, durable_pc, goods_pc],
        "combo_demand_plus_pcechg": [fuel, manufactured, pop, motor, furnishings, transport_chg, gdp_pc],
        "combo_no_population_pcechg": [fuel, ag, manufactured, fert, motor, energy_chg, transport_chg],
    }
    return combos


def weighted_board(metric_df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    rows = []
    for exp, group in metric_df[metric_df["dataset"].eq(dataset)].groupby("experiment"):
        if set(group["split"]) != set(SPLITS):
            continue
        row = {"experiment": exp, "dataset": dataset}
        for metric in ["rmse", "mae", "wmape", "rmsle", "r2"]:
            row[f"weighted_{metric}"] = float(sum(WEIGHTS[s] * group.loc[group["split"].eq(s), metric].iloc[0] for s in SPLITS))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("weighted_rmse").reset_index(drop=True)


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    combos = expanded_combos()
    cleaning_policies = {
        "none": ["none"],
        "uv_commodity_drop_x50": ["uv_commodity_drop_median_x50"],
        "logical_uv_commodity_drop_x50": ["logical_drop", "uv_commodity_drop_median_x50"],
    }
    metric_rows = []
    leakage_rows = []

    for split in SPLITS:
        raw = load_split(split)
        for dataset, history, target in [
            ("val", raw["train"], raw["val"].rename(columns={"tons": "target"})),
            ("test", pd.concat([raw["train"], raw["context"]], ignore_index=True), raw["test"].rename(columns={"tons": "target"})),
        ]:
            target_year = int(target["year"].iloc[0])
            factors = add_expanded_factors(factor_frame(target, target_year, state_year, national), target_year)
            leakage_rows.append({"split": split, "dataset": dataset, "target_year": target_year, "max_feature_year": int(factors["available_through_year"].max())})
            for cleaning_name, cleaning_parts in cleaning_policies.items():
                cleaned = clean_combo(history, target_year, cleaning_parts)
                base = group_base(cleaned, target, target_year)
                base_route = route_sum(base.rename(columns={"base_group_pred": "pred_group"}))
                merged = target.merge(base_route, on=ROUTE, how="left")
                metric_rows.append({"experiment": f"{cleaning_name}__baseline", "split": split, "dataset": dataset, **metrics(merged["target"], merged["pred"])})
                for combo_name, rules in combos.items():
                    pred_group = apply_rule_combo(base, factors, rules)
                    pred = route_sum(pred_group)
                    merged = target.merge(pred, on=ROUTE, how="left")
                    metric_rows.append({"experiment": f"{cleaning_name}__{combo_name}", "split": split, "dataset": dataset, **metrics(merged["target"], merged["pred"])})

    metric_df = pd.DataFrame(metric_rows)
    metric_df.to_csv(RESULT_ROOT / "split_metrics.csv", index=False)
    pd.DataFrame(leakage_rows).to_csv(RESULT_ROOT / "leakage_audit.csv", index=False)
    for dataset in ["val", "test"]:
        board = weighted_board(metric_df, dataset)
        board.to_csv(RESULT_ROOT / f"{dataset}_weighted_leaderboard.csv", index=False)
        print(f"\n{dataset} leaderboard")
        print(board.head(50).to_string(index=False))


if __name__ == "__main__":
    run()
