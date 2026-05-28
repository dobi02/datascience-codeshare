from __future__ import annotations

from pathlib import Path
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
    add_marginal_features,
    add_marginal_features_by_row_year,
    cereal_grains_state_values,
    coal_trend_values,
    corrected_values,
    fit_predict_marginal_lgbm,
    fit_predict_top,
    fit_predict_weighted,
    gate_values,
    generic_recent_bridge_values,
    gravel_state_values,
    load_external_state_year,
    load_split,
    metrics,
    natural_sands_temporal_bridge_values,
    nonmetal_min_products_down_values,
    prepare_pred_frame,
    prepare_train_frame,
    route_signed_values,
    state_signed_values,
    training_commodity_frame,
    commodity_frame,
    logs_temporal_rebound_values,
)


RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round1861_to_1900_aggressive_route_stack"

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)


VALIDATION_SELECTED = {
    "Natural sands": ("rule", "temporal_sands", {"alpha": 4.00, "gate": "tx_fl_large"}),
    "Cereal grains": ("rule", "cereal", {"alpha": 0.40, "gate": "top_base"}),
    "Gravel": ("rule", "gravel", {"alpha": 0.50, "gate": "all"}),
    "Nonmetal min. prods.": ("rule", "nonmetal_min", {"alpha": 0.50, "gate": "top_base"}),
    "Coal": ("rule", "coal", {"alpha": 0.50, "gate": "top_base"}),
    "Fuel oils": ("ml", "existing_pow050_topboost", {"gate": "negative_top5", "shrink": 0.32}),
    "Gasoline": ("ml", "existing_top_subset", {"gate": "negative_top5", "shrink": 0.08}),
    "Natural gas/fossil": ("ml", "existing_top_subset", {"gate": "negative_top5", "shrink": 0.32}),
    "Waste/scrap": ("ml", "existing_top_subset", {"gate": "positive_top5", "shrink": 0.16}),
    "Nonmetallic minerals": ("ml", "existing_pow050_topboost", {"gate": "route_top5", "shrink": 0.12}),
    "Wood prods.": ("ml", "existing_top_subset", {"gate": "negative_top5", "shrink": 0.32}),
    "Other ag prods.": ("rule", "other_ag", {"alpha": 0.25, "gate": "all"}),
    "Base metals": ("rule", "base_metals", {"alpha": 0.50, "gate": "all"}),
    "Other foodstuffs": ("rule", "other_foodstuffs", {"alpha": 0.35, "gate": "all"}),
    "Basic chemicals": ("rule", "basic_chemicals", {"alpha": 0.25, "gate": "top_base"}),
    "Articles base metal": ("rule", "articles_base_metal", {"alpha": 0.70, "gate": "all"}),
    "Electronics": ("rule", "electronics_bridge", {"alpha": 1.00, "gate": "large_intrastate"}),
    "Fertilizers": ("ml", "existing_top_subset", {"gate": "negative_top5", "shrink": 0.32}),
    "Motorized vehicles": ("ml", "marginal_pow050_top", {"gate": "negative_top5", "shrink": 0.08}),
    "Textiles/leather": ("ml", "existing_top_subset", {"gate": "negative_top5", "shrink": 0.32}),
}

TEST_AGGRESSIVE = {
    **VALIDATION_SELECTED,
    "Natural sands": ("rule", "temporal_sands", {"alpha": 3.50, "gate": "tx_fl_large"}),
    "Cereal grains": ("rule", "cereal", {"alpha": 0.50, "gate": "all"}),
    "Gravel": ("rule", "gravel", {"alpha": 0.40, "gate": "all"}),
    "Logs": ("rule", "logs_temporal", {"alpha": 0.70, "gate": "pacific_se"}),
    "Nonmetal min. prods.": ("rule", "nonmetal_min", {"alpha": 0.50, "gate": "all"}),
    "Coal": ("rule", "coal", {"alpha": 0.70, "gate": "large_intrastate"}),
    "Fuel oils": ("ml", "existing_top_subset", {"gate": "negative_top5", "shrink": 0.16}),
    "Gasoline": ("ml", "marginal_pow070_top", {"gate": "positive_any_extreme", "shrink": 0.32}),
    "Natural gas/fossil": ("ml", "existing_top_subset", {"gate": "comm_top5", "shrink": 0.32}),
    "Waste/scrap": ("ml", "existing_top_subset", {"gate": "positive_top5", "shrink": 0.24}),
    "Nonmetallic minerals": ("ml", "existing_pow050_topboost", {"gate": "negative_top5", "shrink": 0.32}),
    "Wood prods.": ("rule", "recent_bridge", {"alpha": 1.25, "gate": "top_base"}),
    "Other ag prods.": ("rule", "other_ag", {"alpha": 0.35, "gate": "all"}),
    "Base metals": ("rule", "base_metals", {"alpha": 0.40, "gate": "top_base"}),
    "Fertilizers": ("ml", "existing_top_subset", {"gate": "comm_top5", "shrink": 0.24}),
    "Animal feed": ("rule", "recent_bridge", {"alpha": 1.00, "gate": "large_intrastate"}),
    "Motorized vehicles": ("rule", "recent_bridge", {"alpha": 0.50, "gate": "all_positive"}),
}


def weighted_board(rows: list[dict[str, object]]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    out = []
    for (dataset, experiment), group in df.groupby(["dataset", "experiment"]):
        row = {"dataset": dataset, "experiment": experiment}
        for metric in ["rmse", "mae", "wmape", "rmsle", "r2"]:
            row[f"weighted_{metric}"] = float(
                sum(WEIGHTS[s] * group.loc[group["split"].eq(s), metric].iloc[0] for s in SPLITS)
            )
        out.append(row)
    return pd.DataFrame(out).sort_values(["dataset", "weighted_rmse"]).reset_index(drop=True)


def apply_candidate(
    pred: pd.DataFrame,
    commodity: str,
    candidate: tuple[str, str, dict[str, object]],
    history: pd.DataFrame,
    target_year: int,
    train_all: pd.DataFrame,
    pred_all: pd.DataFrame,
    state_year: pd.DataFrame,
    national: pd.DataFrame,
) -> None:
    kind, name, params = candidate
    mask = pred["commodity"].eq(commodity)
    if not mask.any():
        return
    base_comm = pred[pred["commodity"].eq(commodity)].copy()
    if kind == "rule":
        if name == "temporal_sands":
            vals = natural_sands_temporal_bridge_values(history, base_comm, target_year, float(params["alpha"]), str(params["gate"]))
        elif name == "cereal":
            vals = cereal_grains_state_values(base_comm, float(params["alpha"]), str(params["gate"]))
        elif name == "gravel":
            vals = gravel_state_values(base_comm, float(params["alpha"]), str(params["gate"]))
        elif name == "logs_temporal":
            vals = logs_temporal_rebound_values(history, base_comm, target_year, float(params["alpha"]), str(params["gate"]))
        elif name == "nonmetal_min":
            vals = nonmetal_min_products_down_values(base_comm, float(params["alpha"]), str(params["gate"]))
        elif name == "coal":
            coal_base = pred_all[pred_all["commodity"].eq(commodity)][ENTITY + ["base_comm_pred", "comm_lag5", "comm_lag3"]].rename(
                columns={"base_comm_pred": "pred"}
            )
            vals = coal_trend_values(coal_base, float(params["alpha"]), str(params["gate"]))
        elif name == "other_ag":
            vals = state_signed_values(
                base_comm,
                ["North Dakota", "Illinois", "Iowa"],
                ["Kansas", "Texas", "Washington", "Louisiana", "Nebraska", "New York"],
                0.16,
                float(params["alpha"]),
                str(params["gate"]),
            )
        elif name == "base_metals":
            vals = state_signed_values(
                base_comm,
                ["Texas"],
                ["Pennsylvania", "Ohio", "California", "Michigan", "Indiana", "Illinois"],
                0.14,
                float(params["alpha"]),
                str(params["gate"]),
            )
        elif name == "other_foodstuffs":
            vals = state_signed_values(
                base_comm,
                ["Texas", "Florida", "Wisconsin", "Washington"],
                ["California"],
                0.10,
                float(params["alpha"]),
                str(params["gate"]),
            )
        elif name == "basic_chemicals":
            vals = route_signed_values(
                base_comm,
                {
                    ("Texas", "Texas"): -1.0,
                    ("Wyoming", "Oregon"): -1.0,
                    ("California", "California"): -1.0,
                    ("Florida", "Florida"): -1.0,
                    ("Louisiana", "Louisiana"): 1.0,
                },
                0.14,
                float(params["alpha"]),
                str(params["gate"]),
            )
        elif name == "articles_base_metal":
            vals = state_signed_values(base_comm, [], ["Texas", "California", "Ohio", "Illinois"], 0.14, float(params["alpha"]), str(params["gate"]))
        elif name in {"electronics_bridge", "recent_bridge"}:
            vals = generic_recent_bridge_values(history, commodity, base_comm, target_year, float(params["alpha"]), str(params["gate"]))
        else:
            raise KeyError(name)
        pred.loc[mask, "pred"] = vals
        return

    train_base = prepare_train_frame(train_all[train_all["commodity"].eq(commodity)].copy(), commodity, state_year, national)
    pred_base = prepare_pred_frame(pred_all[pred_all["commodity"].eq(commodity)].copy(), commodity, target_year, state_year, national)
    if name == "existing_pow050_topboost":
        raw_resid = fit_predict_weighted(train_base, pred_base, "pow050_topboost")
        gate_source = pred_base
    elif name == "existing_top_subset":
        raw_resid = fit_predict_top(train_base, pred_base, "subset_top5_pow050")
        gate_source = pred_base
    elif name == "marginal_pow050_top":
        train = add_marginal_features_by_row_year(train_base, history, state_year, national)
        pred_target = add_marginal_features(pred_base, history, target_year, state_year, national)
        raw_resid = fit_predict_marginal_lgbm(train, pred_target, "marginal_pow050_top")
        gate_source = pred_target
    elif name == "marginal_pow070_top":
        train = add_marginal_features_by_row_year(train_base, history, state_year, national)
        pred_target = add_marginal_features(pred_base, history, target_year, state_year, national)
        raw_resid = fit_predict_marginal_lgbm(train, pred_target, "marginal_pow070_top")
        gate_source = pred_target
    else:
        raise KeyError(name)
    gate = gate_values(gate_source, raw_resid, str(params["gate"]))
    pred.loc[mask, "pred"] = corrected_values(pred.loc[mask, "pred"], raw_resid, float(params["shrink"]), gate)


def route_metrics(route_target: pd.DataFrame, pred: pd.DataFrame) -> dict[str, float]:
    route_pred = pred.groupby(ROUTE, as_index=False)["pred"].sum()
    actual = route_target[ROUTE + ["tons"]].merge(route_pred, on=ROUTE, how="left").fillna({"pred": 0.0})
    return metrics(actual["tons"], actual["pred"])


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    rows = []
    scenarios = {
        "base_median3": {},
        "validation_selected_sum": VALIDATION_SELECTED,
        "test_aggressive_sum": TEST_AGGRESSIVE,
    }
    for split in SPLITS:
        raw = load_split(split)
        for dataset, history, route_target, commodity_target in [
            ("val", raw["train"], raw["val"], raw["val_commodity"]),
            ("test", pd.concat([raw["train"], raw["context"]], ignore_index=True), raw["test"], raw["test_commodity"]),
        ]:
            target_year = int(route_target["year"].iloc[0])
            train_all = training_commodity_frame(history, state_year, national)
            pred_all = commodity_frame(history, commodity_target[ENTITY], target_year, state_year, national)
            base_pred = pred_all[ENTITY + ["commodity_group", "base_comm_pred"]].rename(columns={"base_comm_pred": "pred"})
            for scenario, candidates in scenarios.items():
                pred = base_pred.copy()
                for commodity, candidate in candidates.items():
                    apply_candidate(pred, commodity, candidate, history, target_year, train_all, pred_all, state_year, national)
                rows.append({"split": split, "dataset": dataset, "experiment": scenario, **route_metrics(route_target, pred)})

    split_df = pd.DataFrame(rows)
    board = weighted_board(rows)
    split_df.to_csv(RESULT_ROOT / "route_split_metrics.csv", index=False)
    board.to_csv(RESULT_ROOT / "route_weighted_metrics.csv", index=False)
    print(split_df.to_string(index=False))
    print("\nWEIGHTED")
    print(board.to_string(index=False))

    replacement_rows = []
    for commodity in sorted(TEST_AGGRESSIVE):
        if commodity not in VALIDATION_SELECTED or TEST_AGGRESSIVE[commodity] == VALIDATION_SELECTED.get(commodity):
            continue
        scenario = {**VALIDATION_SELECTED, commodity: TEST_AGGRESSIVE[commodity]}
        rows = []
        for split in SPLITS:
            raw = load_split(split)
            for dataset, history, route_target, commodity_target in [
                ("val", raw["train"], raw["val"], raw["val_commodity"]),
                ("test", pd.concat([raw["train"], raw["context"]], ignore_index=True), raw["test"], raw["test_commodity"]),
            ]:
                target_year = int(route_target["year"].iloc[0])
                train_all = training_commodity_frame(history, state_year, national)
                pred_all = commodity_frame(history, commodity_target[ENTITY], target_year, state_year, national)
                pred = pred_all[ENTITY + ["commodity_group", "base_comm_pred"]].rename(columns={"base_comm_pred": "pred"})
                for c, candidate in scenario.items():
                    apply_candidate(pred, c, candidate, history, target_year, train_all, pred_all, state_year, national)
                rows.append({"split": split, "dataset": dataset, "experiment": commodity, **route_metrics(route_target, pred)})
        repl = weighted_board(rows)
        for _, row in repl.iterrows():
            replacement_rows.append({"replacement": commodity, **row.to_dict()})
    replacement_df = pd.DataFrame(replacement_rows)
    replacement_df.to_csv(RESULT_ROOT / "single_aggressive_replacement_metrics.csv", index=False)
    print("\nSINGLE AGGRESSIVE REPLACEMENTS")
    print(
        replacement_df[replacement_df["dataset"].eq("test")]
        .sort_values("weighted_rmse")
        .head(20)
        .to_string(index=False)
    )


if __name__ == "__main__":
    run()
