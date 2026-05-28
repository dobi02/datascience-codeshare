from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_log_error, r2_score

from faf4_faf5_3yr_tuning_round14_external_residual import load_external_state_year, load_split


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "processed_data"
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round41_to_55_external_rule_priors"
SPLITS = ["split_1", "split_2", "split_3"]
WEIGHTS = {"split_1": 0.2, "split_2": 0.3, "split_3": 0.5}
ROUTE = ["origin", "destination"]
BETAS = [-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0]


CLUSTERS = {
    "bulk": {"Gravel", "Nonmetal min. prods.", "Building stone", "Metallic ores", "Coal", "Waste/scrap", "Natural sands"},
    "fuel": {"Gasoline", "Fuel oils", "Natural gas/fossil", "Crude petroleum"},
    "ag_food": {
        "Cereal grains",
        "Other ag prods.",
        "Animal feed",
        "Meat/seafood",
        "Milled grain prods.",
        "Other foodstuffs",
        "Alcoholic beverages",
        "Tobacco prods.",
        "Live animals/fish",
    },
    "chemicals": {"Basic chemicals", "Chemical prods.", "Fertilizers", "Pharmaceuticals", "Plastics/rubber"},
    "manufactured": {
        "Articles base metal",
        "Base metals",
        "Machinery",
        "Electronics",
        "Motorized vehicles",
        "Transport equip.",
        "Precision instruments",
        "Furniture",
        "Textiles/leather",
        "Wood prods.",
        "Paper articles",
        "Printed prods.",
        "Misc. mfg. prods.",
    },
}
COMMODITY_TO_GROUP = {commodity: group for group, commodities in CLUSTERS.items() for commodity in commodities}
GROUPS = ["ag_food", "bulk", "chemicals", "fuel", "manufactured", "other"]


@dataclass(frozen=True)
class Rule:
    round_id: str
    name: str
    groups: tuple[str, ...]
    ratio: str
    side: str
    beta: float


def commodity_group(commodity: str) -> str:
    return COMMODITY_TO_GROUP.get(commodity, "other")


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


def add_group(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["commodity_group"] = out["commodity"].map(commodity_group)
    return out


def group_base(history: pd.DataFrame, target_routes: pd.DataFrame, target_year: int) -> pd.DataFrame:
    years = [target_year - 5, target_year - 4, target_year - 3]
    hist = add_group(history[history["year"].isin(years)])
    table = (
        hist.groupby(ROUTE + ["commodity_group", "commodity", "year"], as_index=False)["tons"]
        .sum()
        .pivot_table(index=ROUTE + ["commodity_group", "commodity"], columns="year", values="tons", aggfunc="sum")
        .reindex(columns=years)
    )
    if table.empty:
        pred = pd.DataFrame()
    else:
        pred = (
            table.median(axis=1, skipna=True)
            .fillna(0.0)
            .groupby(level=ROUTE + ["commodity_group"])
            .sum()
            .reset_index(name="base_group_pred")
        )
    grid = target_routes[ROUTE].merge(pd.DataFrame({"commodity_group": GROUPS}), how="cross")
    out = grid.merge(pred, on=ROUTE + ["commodity_group"], how="left")
    out["base_group_pred"] = out["base_group_pred"].fillna(0.0)
    return out


def route_sum(group_pred: pd.DataFrame, col: str = "pred_group") -> pd.DataFrame:
    return group_pred.groupby(ROUTE, as_index=False)[col].sum().rename(columns={col: "pred"})


def safe_ratio(now: pd.Series, past: pd.Series, lo: float = 0.80, hi: float = 1.25) -> pd.Series:
    ratio = (now.fillna(past) + 1.0) / (past + 1.0)
    return ratio.replace([np.inf, -np.inf], np.nan).fillna(1.0).clip(lo, hi)


def state_ratio_table(state_year: pd.DataFrame, feature_year: int, col: str, lag: int = 3) -> pd.DataFrame:
    now = state_year[state_year["year"].eq(feature_year)][["state_name", col]]
    past = state_year[state_year["year"].eq(feature_year - lag)][["state_name", col]]
    joined = now.merge(past, on="state_name", how="outer", suffixes=("_now", "_past"))
    joined[f"ratio_{col}"] = safe_ratio(joined[f"{col}_now"], joined[f"{col}_past"])
    return joined[["state_name", f"ratio_{col}"]]


def national_ratio(national: pd.DataFrame, feature_year: int, col: str, lag: int = 3) -> float:
    now = national.loc[national["year"].eq(feature_year), col]
    past = national.loc[national["year"].eq(feature_year - lag), col]
    if now.empty or past.empty:
        return 1.0
    return float(safe_ratio(pd.Series([now.iloc[0]]), pd.Series([past.iloc[0]])).iloc[0])


def crop_ratio_table(feature_year: int, commodity: str) -> pd.DataFrame:
    crops = pd.read_csv(DATA_ROOT / "usda_crop_production_by_state.csv")
    crops = crops[crops["commodity"].eq(commodity)]
    now = crops[crops["year"].eq(feature_year)][["state_name", "production_bu"]]
    past = crops[crops["year"].eq(feature_year - 3)][["state_name", "production_bu"]]
    joined = now.merge(past, on="state_name", how="outer", suffixes=("_now", "_past"))
    joined[f"ratio_crop_{commodity.lower()}"] = safe_ratio(joined["production_bu_now"], joined["production_bu_past"], 0.75, 1.35)
    return joined[["state_name", f"ratio_crop_{commodity.lower()}"]]


def od_migration_ratio(feature_year: int) -> pd.DataFrame:
    mig = pd.read_csv(DATA_ROOT / "migration_od_annual.csv")
    now = mig[mig["year"].eq(feature_year)][ROUTE + ["migrants"]]
    past = mig[mig["year"].eq(feature_year - 3)][ROUTE + ["migrants"]]
    joined = now.merge(past, on=ROUTE, how="outer", suffixes=("_now", "_past"))
    joined["ratio_od_migration"] = safe_ratio(joined["migrants_now"], joined["migrants_past"], 0.75, 1.35)
    return joined[ROUTE + ["ratio_od_migration"]]


def factor_frame(routes: pd.DataFrame, target_year: int, state_year: pd.DataFrame, national: pd.DataFrame) -> pd.DataFrame:
    feature_year = target_year - 3
    out = routes[ROUTE].copy()
    out["available_through_year"] = feature_year

    state_cols = {
        "gdp": "real_GDP",
        "ue": "unemployment_rate",
        "pop": "population",
        "income": "median_income",
        "coal_prod": "coal_production_ktons",
        "coal_elec": "coal_elec_gen_gwh",
        "hdd": "hdd_annual",
        "pdsi": "pdsi_annual_avg",
        "pce_goods": "pce_goods",
        "pce_energy": "pce_energy_goods",
        "pce_food": "pce_food_home",
        "pce_durable": "pce_durable",
    }
    for name, col in state_cols.items():
        if col not in state_year.columns:
            continue
        ratio = state_ratio_table(state_year, feature_year, col)
        for side in ROUTE:
            side_ratio = ratio.rename(columns={"state_name": side, f"ratio_{col}": f"{side}_ratio_{name}"})
            out = out.merge(side_ratio, on=side, how="left")
        out[f"od_avg_ratio_{name}"] = out[[f"origin_ratio_{name}", f"destination_ratio_{name}"]].mean(axis=1).fillna(1.0)

    for commodity in ["CORN", "WHEAT", "SOYBEANS"]:
        ratio = crop_ratio_table(feature_year, commodity)
        side_ratio = ratio.rename(columns={"state_name": "origin", f"ratio_crop_{commodity.lower()}": f"origin_ratio_crop_{commodity.lower()}"})
        out = out.merge(side_ratio, on="origin", how="left")

    mig_ratio = od_migration_ratio(feature_year)
    out = out.merge(mig_ratio, on=ROUTE, how="left")

    for col in ["natgas_elec_gen_gwh", "dap_price_usd_mt", "urea_price_usd_mt"]:
        if col in national.columns:
            out[f"national_ratio_{col}"] = national_ratio(national, feature_year, col)

    out = out.fillna(1.0)
    if not out["available_through_year"].le(target_year - 3).all():
        raise AssertionError(f"Leakage failed for target_year={target_year}")
    return out


def make_rules() -> list[Rule]:
    rules = []
    specs = [
        ("round41_macro_gdp", "all", ("ag_food", "bulk", "chemicals", "fuel", "manufactured", "other"), "od_avg_ratio_gdp"),
        ("round42_pce_goods", "manufactured", ("manufactured",), "destination_ratio_pce_goods"),
        ("round43_pce_food_ag", "agfood", ("ag_food",), "destination_ratio_pce_food"),
        ("round44_energy_fuel", "fuel_energy_pce", ("fuel",), "destination_ratio_pce_energy"),
        ("round44_energy_fuel", "fuel_hdd", ("fuel",), "destination_ratio_hdd"),
        ("round45_coal_bulk", "bulk_coal_origin", ("bulk",), "origin_ratio_coal_prod"),
        ("round45_coal_bulk", "bulk_coal_dest", ("bulk",), "destination_ratio_coal_elec"),
        ("round46_ag_crop", "ag_corn_origin", ("ag_food",), "origin_ratio_crop_corn"),
        ("round46_ag_crop", "ag_wheat_origin", ("ag_food",), "origin_ratio_crop_wheat"),
        ("round46_ag_crop", "ag_soy_origin", ("ag_food",), "origin_ratio_crop_soybeans"),
        ("round47_migration", "all_od_migration", ("ag_food", "bulk", "chemicals", "fuel", "manufactured", "other"), "ratio_od_migration"),
        ("round48_income_pop", "all_population", ("ag_food", "bulk", "chemicals", "fuel", "manufactured", "other"), "od_avg_ratio_pop"),
        ("round48_income_pop", "all_income", ("ag_food", "bulk", "chemicals", "fuel", "manufactured", "other"), "od_avg_ratio_income"),
        ("round49_unemployment_inverse", "all_unemployment_inverse", ("ag_food", "bulk", "chemicals", "fuel", "manufactured", "other"), "od_avg_ratio_ue"),
        ("round50_natgas_displacement", "bulk_natgas_inverse", ("bulk",), "national_ratio_natgas_elec_gen_gwh"),
        ("round51_fertilizer_price", "chem_fert_dap_inverse", ("chemicals",), "national_ratio_dap_price_usd_mt"),
        ("round51_fertilizer_price", "chem_fert_urea_inverse", ("chemicals",), "national_ratio_urea_price_usd_mt"),
        ("round52_durable_goods", "manufactured_durable", ("manufactured",), "destination_ratio_pce_durable"),
    ]
    inverse_names = {"all_unemployment_inverse", "bulk_natgas_inverse", "chem_fert_dap_inverse", "chem_fert_urea_inverse"}
    for round_id, name, groups, ratio in specs:
        for beta in BETAS:
            actual_beta = -beta if name in inverse_names else beta
            rules.append(Rule(round_id, f"{name}_beta_{beta:+.2f}", groups, ratio, "route", actual_beta))
    return rules


def apply_rule(base: pd.DataFrame, factors: pd.DataFrame, rule: Rule) -> pd.DataFrame:
    out = base.merge(factors[ROUTE + [rule.ratio]], on=ROUTE, how="left")
    ratio = out[rule.ratio].fillna(1.0).clip(0.70, 1.40)
    mask = out["commodity_group"].isin(rule.groups)
    out["pred_group"] = out["base_group_pred"]
    out.loc[mask, "pred_group"] = out.loc[mask, "base_group_pred"] * np.power(ratio.loc[mask], rule.beta)
    return out


def apply_rule_combo(base: pd.DataFrame, factors: pd.DataFrame, rules: list[Rule]) -> pd.DataFrame:
    out = base.copy()
    out["pred_group"] = out["base_group_pred"]
    for rule in rules:
        joined = out[ROUTE].merge(factors[ROUTE + [rule.ratio]], on=ROUTE, how="left")
        ratio = joined[rule.ratio].fillna(1.0).clip(0.70, 1.40)
        mask = out["commodity_group"].isin(rule.groups)
        out.loc[mask, "pred_group"] = out.loc[mask, "pred_group"] * np.power(ratio.loc[mask].to_numpy(float), rule.beta)
    return out


def combo_rules() -> dict[str, list[Rule]]:
    fuel = Rule("round53_combo", "fuel_energy_pce_beta_-0.25", ("fuel",), "destination_ratio_pce_energy", "route", -0.25)
    ag = Rule("round53_combo", "ag_wheat_origin_beta_+0.25", ("ag_food",), "origin_ratio_crop_wheat", "route", 0.25)
    manufactured = Rule("round53_combo", "manufactured_beta_-0.50", ("manufactured",), "destination_ratio_pce_goods", "route", -0.50)
    pop = Rule("round54_combo", "all_population_beta_+0.25", tuple(GROUPS), "od_avg_ratio_pop", "route", 0.25)
    fert = Rule("round54_combo", "chem_fert_dap_inverse_beta_-1.00", ("chemicals",), "national_ratio_dap_price_usd_mt", "route", 1.00)
    durable = Rule("round54_combo", "manufactured_durable_beta_-0.50", ("manufactured",), "destination_ratio_pce_durable", "route", -0.50)
    return {
        "combo_fuel_ag": [fuel, ag],
        "combo_fuel_ag_mfg": [fuel, ag, manufactured],
        "combo_fuel_ag_pop": [fuel, ag, pop],
        "combo_fuel_mfg_fert": [fuel, manufactured, fert],
        "combo_all_top5": [fuel, ag, manufactured, pop, fert],
        "combo_demand_side": [fuel, manufactured, durable, pop],
    }


def weighted_board(metric_df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    rows = []
    for (round_id, experiment), group in metric_df[metric_df["dataset"].eq(dataset)].groupby(["round", "experiment"]):
        if set(group["split"]) != set(SPLITS):
            continue
        row = {"round": round_id, "experiment": experiment, "dataset": dataset}
        for metric in ["rmse", "mae", "wmape", "rmsle", "r2"]:
            row[f"weighted_{metric}"] = float(sum(WEIGHTS[s] * group.loc[group["split"].eq(s), metric].iloc[0] for s in SPLITS))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("weighted_rmse").reset_index(drop=True)


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    rules = make_rules()
    metric_rows = []
    leakage_rows = []

    for split in SPLITS:
        raw = load_split(split)
        for dataset, history, target in [
            ("val", raw["train"], raw["val"].rename(columns={"tons": "target"})),
            ("test", pd.concat([raw["train"], raw["context"]], ignore_index=True), raw["test"].rename(columns={"tons": "target"})),
        ]:
            target_year = int(target["year"].iloc[0])
            base = group_base(history, target, target_year)
            factors = factor_frame(target, target_year, state_year, national)
            leakage_rows.append({"split": split, "dataset": dataset, "target_year": target_year, "max_feature_year": int(factors["available_through_year"].max())})
            base_route = route_sum(base.rename(columns={"base_group_pred": "pred_group"}))
            merged = target.merge(base_route, on=ROUTE, how="left")
            metric_rows.append({"round": "baseline", "experiment": "commodity_group_median_baseline", "split": split, "dataset": dataset, **metrics(merged["target"], merged["pred"])})

            for rule in rules:
                pred_group = apply_rule(base, factors, rule)
                pred = route_sum(pred_group)
                merged = target.merge(pred, on=ROUTE, how="left")
                metric_rows.append({"round": rule.round_id, "experiment": rule.name, "split": split, "dataset": dataset, **metrics(merged["target"], merged["pred"])})

            for name, combo in combo_rules().items():
                pred_group = apply_rule_combo(base, factors, combo)
                pred = route_sum(pred_group)
                merged = target.merge(pred, on=ROUTE, how="left")
                round_id = "round53_combo" if "fuel_ag" in name else "round54_55_combo"
                metric_rows.append({"round": round_id, "experiment": name, "split": split, "dataset": dataset, **metrics(merged["target"], merged["pred"])})

    metric_df = pd.DataFrame(metric_rows)
    metric_df.to_csv(RESULT_ROOT / "split_metrics.csv", index=False)
    pd.DataFrame(leakage_rows).to_csv(RESULT_ROOT / "leakage_audit.csv", index=False)

    for dataset in ["val", "test"]:
        board = weighted_board(metric_df, dataset)
        board.to_csv(RESULT_ROOT / f"{dataset}_weighted_leaderboard.csv", index=False)
        print(f"\n{dataset} leaderboard")
        print(board.head(40).to_string(index=False))

    val = weighted_board(metric_df, "val")
    base_rmse = float(val.loc[val["experiment"].eq("commodity_group_median_baseline"), "weighted_rmse"].iloc[0])
    review = []
    for round_id, group in val.groupby("round"):
        best = group.iloc[0]
        review.append(
            {
                "round": round_id,
                "best_experiment": best["experiment"],
                "best_val_weighted_rmse": best["weighted_rmse"],
                "delta_vs_baseline": best["weighted_rmse"] - base_rmse,
                "decision": "keep_for_review" if best["weighted_rmse"] < base_rmse else "reject",
            }
        )
    review_df = pd.DataFrame(review).sort_values("best_val_weighted_rmse")
    review_df.to_csv(RESULT_ROOT / "round_review.csv", index=False)
    print("\nround review")
    print(review_df.to_string(index=False))


if __name__ == "__main__":
    run()
