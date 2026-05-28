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
    Rule,
    apply_rule_combo,
    factor_frame,
    group_base,
    metrics,
    route_sum,
)
from faf4_faf5_3yr_tuning_round56_to_65_external_prior_cleaning import clean_combo
from faf4_faf5_3yr_tuning_round66_to_75_external_expanded_factors import add_expanded_factors
from faf4_faf5_3yr_tuning_round76_to_95_external_prior_refinement import (
    apply_route_gate,
    clean_unit_value_routecommodity_rule,
    top5_motor_rules,
    weighted_board,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round76_to_85_external_prior_refinement_fast"


def fast_rule_sets() -> dict[str, list[Rule]]:
    base = {
        "r76_current_top5_plus_motor": top5_motor_rules(1.0, 0.25, 0.25),
        "r77_shrink_075": top5_motor_rules(0.75, 0.1875, 0.1875),
        "r77_expand_125": top5_motor_rules(1.25, 0.3125, 0.3125),
        "r78_motor_light": top5_motor_rules(1.0, 0.125, 0.25),
        "r78_motor_strong": top5_motor_rules(1.0, 0.375, 0.25),
        "r79_no_pop": top5_motor_rules(1.0, 0.25, 0.0),
        "r79_pop_light": top5_motor_rules(1.0, 0.25, 0.125),
        "r80_grid_s075_m025_p025": top5_motor_rules(0.75, 0.25, 0.25),
        "r80_grid_s100_m025_p0125": top5_motor_rules(1.0, 0.25, 0.125),
        "r80_grid_s125_m0125_p0125": top5_motor_rules(1.25, 0.125, 0.125),
    }
    base["r81_add_furnishings_light"] = base["r76_current_top5_plus_motor"] + [
        Rule("round81", "manufactured_furnishings_pcechg", ("manufactured",), "destination_pcechg_ratio_furnishings", "route", 0.125)
    ]
    base["r82_add_bulk_coal_light"] = base["r76_current_top5_plus_motor"] + [
        Rule("round82", "bulk_coal_origin", ("bulk",), "origin_ratio_coal_prod", "route", 0.125)
    ]
    return base


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    rule_sets = fast_rule_sets()
    cleaning_policies = {
        "none": None,
        "uv_commodity_x50": "commodity",
        "uv_routecommodity_x50": "routecommodity",
    }
    gate_names = ["nogate", "top20_base", "soft_base_size"]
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

            cleaned_cache: dict[str, pd.DataFrame] = {}
            for cleaning_name, cleaning_policy in cleaning_policies.items():
                if cleaning_policy is None:
                    cleaned = history
                elif cleaning_policy == "commodity":
                    cleaned = clean_combo(history, target_year, ["uv_commodity_drop_median_x50"])
                elif cleaning_policy == "routecommodity":
                    cleaned = clean_unit_value_routecommodity_rule(history, 50.0)
                else:
                    raise ValueError(cleaning_policy)
                cleaned_cache[cleaning_name] = cleaned

            for cleaning_name, cleaned in cleaned_cache.items():
                base_group = group_base(cleaned, target, target_year)
                base_route = route_sum(base_group.rename(columns={"base_group_pred": "pred_group"}))
                merged = target.merge(base_route, on=ROUTE, how="left")
                metric_rows.append({"experiment": f"{cleaning_name}__baseline", "split": split, "dataset": dataset, **metrics(merged["target"], merged["pred"])})

                prior_cache = {}
                for rule_name, rules in rule_sets.items():
                    prior_group = apply_rule_combo(base_group, factors, rules)
                    prior_cache[rule_name] = route_sum(prior_group)

                for rule_name, prior_route in prior_cache.items():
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
        print(board.head(35).to_string(index=False))


if __name__ == "__main__":
    run()
