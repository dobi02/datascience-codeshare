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
    ENTITY,
    ROUTE,
    SPLITS,
    WEIGHTS,
    commodity_frame,
    load_external_state_year,
    load_split,
    metrics,
    training_commodity_frame,
)
from faf4_faf5_3yr_tuning_round1969_per_commodity_boosting_residual import (
    add_large_route_features,
    apply_residual,
    fit_per_commodity_residuals,
    prediction_gate,
    route_metric_row,
)


RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round1970_per_commodity_selector"
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)


def weighted_board(rows: list[dict[str, object]]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    out = []
    for (dataset, experiment), group in df.groupby(["dataset", "experiment"]):
        if set(group["split"]) != set(SPLITS):
            continue
        row = {"dataset": dataset, "experiment": experiment}
        for metric in ["rmse", "mae", "wmape", "rmsle", "r2", "top5_sse"]:
            row[f"weighted_{metric}"] = float(sum(WEIGHTS[s] * group.loc[group["split"].eq(s), metric].iloc[0] for s in SPLITS))
        out.append(row)
    return pd.DataFrame(out).sort_values(["dataset", "weighted_rmse"]).reset_index(drop=True)


def candidate_predictions(train: pd.DataFrame, pred: pd.DataFrame) -> dict[str, pd.DataFrame]:
    variants = ["percomm_lgbm_balanced", "percomm_lgbm_routeheavy_wide"]
    gates = ["all", "large_route_share05", "intrastate_large"]
    shrinks = [0.0, 0.05, 0.10, 0.16]
    out: dict[str, pd.DataFrame] = {"base_median3": pred[ENTITY + ["commodity_group", "base_comm_pred"]].rename(columns={"base_comm_pred": "pred"})}
    for variant in variants:
        raw = fit_per_commodity_residuals(train, pred, variant)
        for gate_name in gates:
            gate = prediction_gate(pred, gate_name)
            for shrink in shrinks:
                name = f"{variant}__{gate_name}__shrink{shrink:.2f}"
                out[name] = apply_residual(pred, raw, shrink, gate)
    return out


def commodity_sse(commodity_target: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    actual = commodity_target.merge(pred[ENTITY + ["pred"]], on=ENTITY, how="left").fillna({"pred": 0.0})
    actual["sse"] = np.square(actual["pred"] - actual["tons"])
    return actual.groupby("commodity", as_index=False)["sse"].sum()


def select_by_commodity(val_target: pd.DataFrame, val_preds: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, pred in val_preds.items():
        sse = commodity_sse(val_target, pred)
        sse["candidate"] = name
        rows.append(sse)
    score = pd.concat(rows, ignore_index=True)
    idx = score.groupby("commodity")["sse"].idxmin()
    return score.loc[idx].sort_values("commodity").reset_index(drop=True)


def stack_selected(preds: dict[str, pd.DataFrame], selection: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for candidate, group in selection.groupby("candidate"):
        commodities = set(group["commodity"])
        part = preds[candidate]
        parts.append(part[part["commodity"].isin(commodities)])
    return pd.concat(parts, ignore_index=True)


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    rows = []
    selections = []
    for split in SPLITS:
        raw = load_split(split)
        val_year = int(raw["val"]["year"].iloc[0])
        test_year = int(raw["test"]["year"].iloc[0])

        val_train = add_large_route_features(training_commodity_frame(raw["train"], state_year, national))
        val_pred_frame = add_large_route_features(commodity_frame(raw["train"], raw["val_commodity"][ENTITY], val_year, state_year, national))
        val_base = val_pred_frame[ENTITY + ["commodity_group", "base_comm_pred"]].copy()
        val_preds = candidate_predictions(val_train, val_pred_frame)
        selection = select_by_commodity(raw["val_commodity"], val_preds)
        selection["split"] = split
        selections.append(selection)
        val_selected = stack_selected(val_preds, selection)
        rows.append({"split": split, "dataset": "val", "experiment": "per_commodity_val_selected", **route_metric_row(raw["val"], val_selected, val_base)})
        rows.append({"split": split, "dataset": "val", "experiment": "base_median3", **route_metric_row(raw["val"], val_preds["base_median3"], val_base)})

        test_history = pd.concat([raw["train"], raw["context"]], ignore_index=True)
        test_train = add_large_route_features(training_commodity_frame(test_history, state_year, national))
        test_pred_frame = add_large_route_features(commodity_frame(test_history, raw["test_commodity"][ENTITY], test_year, state_year, national))
        test_base = test_pred_frame[ENTITY + ["commodity_group", "base_comm_pred"]].copy()
        test_preds = candidate_predictions(test_train, test_pred_frame)
        test_selected = stack_selected(test_preds, selection)
        rows.append({"split": split, "dataset": "test", "experiment": "per_commodity_val_selected", **route_metric_row(raw["test"], test_selected, test_base)})
        rows.append({"split": split, "dataset": "test", "experiment": "base_median3", **route_metric_row(raw["test"], test_preds["base_median3"], test_base)})

    split_df = pd.DataFrame(rows)
    board = weighted_board(rows)
    split_df.to_csv(RESULT_ROOT / "route_split_metrics.csv", index=False)
    board.to_csv(RESULT_ROOT / "route_weighted_metrics.csv", index=False)
    pd.concat(selections, ignore_index=True).to_csv(RESULT_ROOT / "per_split_commodity_selection.csv", index=False)
    print(board.to_string(index=False))


if __name__ == "__main__":
    run()
