from __future__ import annotations

from itertools import product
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
    factor_frame,
    group_base,
    route_sum,
)
from faf4_faf5_3yr_tuning_round56_to_65_external_prior_cleaning import clean_combo
from faf4_faf5_3yr_tuning_round66_to_75_external_expanded_factors import add_expanded_factors


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round76_to_95_external_prior_refinement"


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


def top5_motor_rules(scale: float = 1.0, motor_beta: float = 0.25, pop_beta: float = 0.25) -> list[Rule]:
    return [
        Rule("round76", "fuel_energy_pce", ("fuel",), "destination_ratio_pce_energy", "route", -0.25 * scale),
        Rule("round76", "ag_wheat_origin", ("ag_food",), "origin_ratio_crop_wheat", "route", 0.25 * scale),
        Rule("round76", "manufactured_goods", ("manufactured",), "destination_ratio_pce_goods", "route", -0.50 * scale),
        Rule("round76", "all_population", tuple(GROUPS), "od_avg_ratio_pop", "route", pop_beta),
        Rule("round76", "chem_fert_dap", ("chemicals",), "national_ratio_dap_price_usd_mt", "route", 1.00 * scale),
        Rule("round76", "manufactured_motor_pcechg", ("manufactured",), "destination_pcechg_ratio_motor_vehicles", "route", motor_beta),
    ]


def candidate_rule_sets() -> dict[str, list[Rule]]:
    candidates: dict[str, list[Rule]] = {
        "r76_current_top5_plus_motor": top5_motor_rules(1.0, 0.25, 0.25),
    }
    for scale in [0.50, 0.75, 1.00, 1.25, 1.50]:
        candidates[f"r77_global_scale_{scale:.2f}"] = top5_motor_rules(scale, 0.25 * scale, 0.25 * scale)
    for motor_beta in [0.00, 0.125, 0.25, 0.375, 0.50]:
        candidates[f"r78_motor_beta_{motor_beta:.3f}"] = top5_motor_rules(1.0, motor_beta, 0.25)
    for pop_beta in [0.00, 0.125, 0.25, 0.375, 0.50]:
        candidates[f"r79_pop_beta_{pop_beta:.3f}"] = top5_motor_rules(1.0, 0.25, pop_beta)

    # Low-dimensional grid around the current winner. Kept small enough to avoid selecting an overfit rule.
    for scale, motor_beta, pop_beta in product([0.75, 1.00, 1.25], [0.125, 0.25, 0.375], [0.125, 0.25, 0.375]):
        candidates[f"r80_grid_s{scale:.2f}_m{motor_beta:.3f}_p{pop_beta:.3f}"] = top5_motor_rules(scale, motor_beta, pop_beta)

    # External priors that looked plausible but were too strong in earlier rounds; retry with small betas.
    for beta in [0.125, 0.25]:
        candidates[f"r81_mfg_furnishings_{beta:.3f}"] = top5_motor_rules(1.0, 0.25, 0.25) + [
            Rule("round81", "manufactured_furnishings_pcechg", ("manufactured",), "destination_pcechg_ratio_furnishings", "route", beta)
        ]
        candidates[f"r82_bulk_coal_origin_{beta:.3f}"] = top5_motor_rules(1.0, 0.25, 0.25) + [
            Rule("round82", "bulk_coal_origin", ("bulk",), "origin_ratio_coal_prod", "route", beta)
        ]
        candidates[f"r83_ag_corn_soy_{beta:.3f}"] = top5_motor_rules(1.0, 0.25, 0.25) + [
            Rule("round83", "ag_corn_origin", ("ag_food",), "origin_ratio_crop_corn", "route", beta),
            Rule("round83", "ag_soy_origin", ("ag_food",), "origin_ratio_crop_soybeans", "route", beta),
        ]
    return candidates


def clean_unit_value_routecommodity_rule(history: pd.DataFrame, multiplier: float = 50.0, min_local_n: int = 3) -> pd.DataFrame:
    out = history.copy()
    out["_unit_value"] = out["value"] / out["tons"].replace(0.0, np.nan)
    valid = out["tons"].gt(0) & out["value"].gt(0) & np.isfinite(out["_unit_value"])

    commodity = out[valid].groupby("commodity")["_unit_value"].agg(
        c_median="median",
        c_q25=lambda s: s.quantile(0.25),
        c_q75=lambda s: s.quantile(0.75),
        c_q99=lambda s: s.quantile(0.99),
    )
    commodity["c_iqr"] = commodity["c_q75"] - commodity["c_q25"]
    commodity["commodity_cap"] = np.maximum.reduce(
        [
            (commodity["c_median"] * multiplier).to_numpy(float),
            (commodity["c_q75"] + 6.0 * commodity["c_iqr"]).to_numpy(float),
            commodity["c_q99"].to_numpy(float),
            np.full(len(commodity), 1000.0),
        ]
    )

    local = out[valid].groupby(ROUTE + ["commodity"])["_unit_value"].agg(
        local_n="size",
        local_median="median",
        local_q25=lambda s: s.quantile(0.25),
        local_q75=lambda s: s.quantile(0.75),
        local_q99=lambda s: s.quantile(0.99),
    )
    local["local_iqr"] = local["local_q75"] - local["local_q25"]
    local["local_cap"] = np.maximum.reduce(
        [
            (local["local_median"] * multiplier).to_numpy(float),
            (local["local_q75"] + 6.0 * local["local_iqr"]).to_numpy(float),
            local["local_q99"].to_numpy(float),
            np.full(len(local), 1000.0),
        ]
    )

    out = out.merge(commodity[["commodity_cap"]].reset_index(), on="commodity", how="left")
    out = out.merge(local[["local_n", "local_cap"]].reset_index(), on=ROUTE + ["commodity"], how="left")
    cap = out["commodity_cap"].copy()
    use_local = out["local_n"].fillna(0).ge(min_local_n)
    cap.loc[use_local] = np.maximum(out.loc[use_local, "local_cap"], out.loc[use_local, "commodity_cap"])
    mask = valid & out["_unit_value"].gt(cap)
    return out.loc[~mask].drop(columns=["_unit_value", "commodity_cap", "local_n", "local_cap"])


def apply_route_gate(base_route: pd.DataFrame, prior_route: pd.DataFrame, gate_name: str, factors: pd.DataFrame) -> pd.DataFrame:
    out = base_route.merge(prior_route.rename(columns={"pred": "prior_pred"}), on=ROUTE, how="left")
    out = out.merge(factors, on=ROUTE, how="left")
    base = out["pred"].to_numpy(float)
    if gate_name == "nogate":
        gate = np.ones(len(out), dtype=float)
    elif gate_name == "top10_base":
        gate = (out["pred"] >= out["pred"].quantile(0.90)).astype(float).to_numpy()
    elif gate_name == "top20_base":
        gate = (out["pred"] >= out["pred"].quantile(0.80)).astype(float).to_numpy()
    elif gate_name == "soft_base_size":
        q50 = out["pred"].quantile(0.50)
        q90 = out["pred"].quantile(0.90)
        gate = ((out["pred"] - q50) / max(q90 - q50, 1.0)).clip(0.0, 1.0).to_numpy(float)
    elif gate_name == "external_move":
        ratio_cols = [
            "destination_ratio_pce_energy",
            "origin_ratio_crop_wheat",
            "destination_ratio_pce_goods",
            "od_avg_ratio_pop",
            "national_ratio_dap_price_usd_mt",
            "destination_pcechg_ratio_motor_vehicles",
        ]
        available = [c for c in ratio_cols if c in out]
        movement = np.max(np.abs(np.log(out[available].fillna(1.0).clip(0.70, 1.40).to_numpy(float))), axis=1)
        gate = (movement / np.log(1.40)).clip(0.0, 1.0)
    else:
        raise ValueError(gate_name)
    out["pred"] = base + gate * (out["prior_pred"].fillna(out["pred"]).to_numpy(float) - base)
    return out[ROUTE + ["pred"]]


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    rule_sets = candidate_rule_sets()
    cleaning_policies = {
        "none": "none",
        "uv_commodity_x50": "uv_commodity_x50",
        "uv_routecommodity_x50": "uv_routecommodity_x50",
        "logical_uv_routecommodity_x50": "logical_uv_routecommodity_x50",
    }
    gate_names = ["nogate", "top10_base", "top20_base", "soft_base_size", "external_move"]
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

            for cleaning_name, cleaning_policy in cleaning_policies.items():
                if cleaning_policy == "none":
                    cleaned = history
                elif cleaning_policy == "uv_commodity_x50":
                    cleaned = clean_combo(history, target_year, ["uv_commodity_drop_median_x50"])
                elif cleaning_policy == "uv_routecommodity_x50":
                    cleaned = clean_unit_value_routecommodity_rule(history, 50.0)
                elif cleaning_policy == "logical_uv_routecommodity_x50":
                    cleaned = clean_combo(history, target_year, ["logical_drop"])
                    cleaned = clean_unit_value_routecommodity_rule(cleaned, 50.0)
                else:
                    raise ValueError(cleaning_policy)

                base_group = group_base(cleaned, target, target_year)
                base_route = route_sum(base_group.rename(columns={"base_group_pred": "pred_group"}))
                merged = target.merge(base_route, on=ROUTE, how="left")
                metric_rows.append({"experiment": f"{cleaning_name}__baseline", "split": split, "dataset": dataset, **metrics(merged["target"], merged["pred"])})

                for rule_name, rules in rule_sets.items():
                    prior_group = apply_rule_combo(base_group, factors, rules)
                    prior_route = route_sum(prior_group)
                    for gate_name in gate_names:
                        pred = apply_route_gate(base_route, prior_route, gate_name, factors)
                        merged = target.merge(pred, on=ROUTE, how="left")
                        metric_rows.append(
                            {
                                "experiment": f"{cleaning_name}__{rule_name}__{gate_name}",
                                "split": split,
                                "dataset": dataset,
                                **metrics(merged["target"], merged["pred"]),
                            }
                        )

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
