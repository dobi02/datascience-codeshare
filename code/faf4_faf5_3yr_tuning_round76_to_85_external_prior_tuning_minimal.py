from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from faf4_faf5_3yr_tuning_round14_external_residual import load_external_state_year, load_split
from faf4_faf5_3yr_tuning_round41_to_55_external_rule_priors import (
    ROUTE,
    SPLITS,
    WEIGHTS,
    apply_rule_combo,
    factor_frame,
    group_base,
    metrics,
    route_sum,
)
from faf4_faf5_3yr_tuning_round66_to_75_external_expanded_factors import add_expanded_factors
from faf4_faf5_3yr_tuning_round76_to_95_external_prior_refinement import apply_route_gate, top5_motor_rules, weighted_board


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round76_to_85_external_prior_tuning_minimal"


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    rule_sets = {
        "current_top5_plus_motor": top5_motor_rules(1.0, 0.25, 0.25),
        "shrink_075": top5_motor_rules(0.75, 0.1875, 0.1875),
        "expand_125": top5_motor_rules(1.25, 0.3125, 0.3125),
        "motor_light": top5_motor_rules(1.0, 0.125, 0.25),
        "pop_light": top5_motor_rules(1.0, 0.25, 0.125),
        "no_pop": top5_motor_rules(1.0, 0.25, 0.0),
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
            base_group = group_base(history, target, target_year)
            base_route = route_sum(base_group.rename(columns={"base_group_pred": "pred_group"}))
            merged = target.merge(base_route, on=ROUTE, how="left")
            metric_rows.append({"experiment": "baseline", "split": split, "dataset": dataset, **metrics(merged["target"], merged["pred"])})

            for rule_name, rules in rule_sets.items():
                prior_route = route_sum(apply_rule_combo(base_group, factors, rules))
                for gate_name in ["nogate", "top20_base", "soft_base_size"]:
                    pred = apply_route_gate(base_route, prior_route, gate_name, factors)
                    merged = target.merge(pred, on=ROUTE, how="left")
                    metric_rows.append({"experiment": f"{rule_name}__{gate_name}", "split": split, "dataset": dataset, **metrics(merged["target"], merged["pred"])})

    metric_df = pd.DataFrame(metric_rows)
    metric_df.to_csv(RESULT_ROOT / "split_metrics.csv", index=False)
    pd.DataFrame(leakage_rows).to_csv(RESULT_ROOT / "leakage_audit.csv", index=False)
    for dataset in ["val", "test"]:
        board = weighted_board(metric_df, dataset)
        board.to_csv(RESULT_ROOT / f"{dataset}_weighted_leaderboard.csv", index=False)
        print(f"\n{dataset} leaderboard")
        print(board.head(25).to_string(index=False))


if __name__ == "__main__":
    run()
