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
from faf4_faf5_3yr_tuning_round1950_top_contributor_refine import route_commodity_log_adjust
from faf4_faf5_3yr_tuning_round1952_low_priority_combo_search import base_current_best, make_adjustments


RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round1962_base_residual_diagnostics"
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

Adjustment = tuple[str, list[tuple[str, str]], float, float]


def current_stack_adjustments() -> list[Adjustment]:
    return make_adjustments(metallic=1.0, live=0.16, crude=0.16, pharma=0.12) + [
        ("Cereal grains", [("Kansas", "Kansas")], -1.0, 0.30),
        ("Logs", [("Oregon", "Oregon"), ("Washington", "Washington"), ("Michigan", "Michigan")], -1.0, 0.20),
        ("Natural gas/fossil", [("Texas", "Texas")], 1.0, 0.04),
        ("Coal", [("Maryland", "Maryland")], 1.0, 1.05),
        ("Gravel", [("Texas", "Texas"), ("Wisconsin", "Wisconsin"), ("Iowa", "Iowa")], -1.0, 0.04),
        ("Gravel", [("California", "California")], 1.0, 0.04),
        ("Gasoline", [("Texas", "Texas")], 1.0, 0.022),
        ("Animal feed", [("Iowa", "Iowa"), ("Louisiana", "Louisiana")], 1.0, 0.06),
        ("Textiles/leather", [("California", "California")], -1.0, 0.04),
        ("Basic chemicals", [("Wyoming", "Oregon")], -1.0, 0.12),
        ("Alcoholic beverages", [("California", "California"), ("Texas", "Texas")], -1.0, 0.10),
        ("Alcoholic beverages", [("New York", "New York")], 1.0, 0.10),
        ("Articles base metal", [("California", "California"), ("Ohio", "Ohio"), ("Michigan", "Michigan"), ("Pennsylvania", "Pennsylvania")], -1.0, 0.08),
        ("Newsprint/paper", [("California", "California"), ("Virginia", "Virginia")], -1.0, 0.08),
        ("Electronics", [("California", "California")], 1.0, 0.08),
    ]


def add_current_stack(
    base_pred: pd.DataFrame,
    history: pd.DataFrame,
    target_year: int,
    train_all: pd.DataFrame,
    pred_all: pd.DataFrame,
    state_year: pd.DataFrame,
    national: pd.DataFrame,
) -> pd.DataFrame:
    pred = base_current_best(base_pred.copy(), history, target_year, train_all, pred_all, state_year, national)
    for commodity, routes, sign, alpha in current_stack_adjustments():
        route_commodity_log_adjust(pred, commodity, routes, sign, alpha)
    return pred


def weighted_metric_board(rows: list[dict[str, object]]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    out = []
    for dataset, group in df.groupby("dataset"):
        row = {"dataset": dataset}
        for name in ["base", "current"]:
            for metric in ["rmse", "mae", "wmape", "r2"]:
                row[f"{name}_{metric}"] = float(
                    sum(WEIGHTS[s] * group.loc[group["split"].eq(s), f"{name}_{metric}"].iloc[0] for s in SPLITS)
                )
        out.append(row)
    return pd.DataFrame(out)


def route_compare(route_target: pd.DataFrame, base_pred: pd.DataFrame, current_pred: pd.DataFrame) -> pd.DataFrame:
    base_route = base_pred.groupby(ROUTE, as_index=False)["pred"].sum().rename(columns={"pred": "base_pred"})
    current_route = current_pred.groupby(ROUTE, as_index=False)["pred"].sum().rename(columns={"pred": "current_pred"})
    out = route_target[ROUTE + ["tons"]].merge(base_route, on=ROUTE, how="left").merge(current_route, on=ROUTE, how="left").fillna(0.0)
    out["base_err"] = out["base_pred"] - out["tons"]
    out["current_err"] = out["current_pred"] - out["tons"]
    out["base_sse"] = np.square(out["base_err"])
    out["current_sse"] = np.square(out["current_err"])
    out["sse_delta"] = out["current_sse"] - out["base_sse"]
    out["abs_err_ratio"] = out["current_err"].abs() / out["base_err"].abs().replace(0.0, np.nan)
    return out


def commodity_compare(commodity_target: pd.DataFrame, base_pred: pd.DataFrame, current_pred: pd.DataFrame) -> pd.DataFrame:
    out = commodity_target[ENTITY + ["tons"]].merge(
        base_pred[ENTITY + ["commodity_group", "pred"]].rename(columns={"pred": "base_pred"}), on=ENTITY, how="left"
    )
    out = out.merge(current_pred[ENTITY + ["pred"]].rename(columns={"pred": "current_pred"}), on=ENTITY, how="left").fillna(0.0)
    out["base_err"] = out["base_pred"] - out["tons"]
    out["current_err"] = out["current_pred"] - out["tons"]
    out["base_sse"] = np.square(out["base_err"])
    out["current_sse"] = np.square(out["current_err"])
    out["sse_delta"] = out["current_sse"] - out["base_sse"]
    return out


def sign_flip_summary(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    tmp = frame.copy()
    tmp["base_sign"] = np.sign(tmp["base_err"])
    tmp["current_sign"] = np.sign(tmp["current_err"])
    grouped = tmp.groupby(keys, as_index=False).agg(
        rows=("tons", "size"),
        base_sse=("base_sse", "sum"),
        current_sse=("current_sse", "sum"),
        base_mean_err=("base_err", "mean"),
        current_mean_err=("current_err", "mean"),
        base_positive_share=("base_sign", lambda x: float((x > 0).mean())),
        current_positive_share=("current_sign", lambda x: float((x > 0).mean())),
        max_abs_current_err=("current_err", lambda x: float(x.abs().max())),
    )
    grouped["sse_delta"] = grouped["current_sse"] - grouped["base_sse"]
    grouped["current_to_base_sse"] = grouped["current_sse"] / grouped["base_sse"].replace(0.0, np.nan)
    return grouped


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    metric_rows = []
    route_rows = []
    commodity_rows = []

    for split in SPLITS:
        raw = load_split(split)
        for dataset, history, route_target, commodity_target in [
            ("val", raw["train"], raw["val"], raw["val_commodity"]),
            ("test", pd.concat([raw["train"], raw["context"]], ignore_index=True), raw["test"], raw["test_commodity"]),
        ]:
            target_year = int(route_target["year"].iloc[0])
            train_all = training_commodity_frame(history, state_year, national)
            pred_all = commodity_frame(history, commodity_target[ENTITY], target_year, state_year, national)
            base_pred = pred_all[ENTITY + ["commodity_group", "base_comm_pred", "comm_lag5", "comm_lag4", "comm_lag3"]].rename(
                columns={"base_comm_pred": "pred"}
            )
            current_pred = add_current_stack(base_pred, history, target_year, train_all, pred_all, state_year, national)

            rc = route_compare(route_target, base_pred, current_pred)
            cc = commodity_compare(commodity_target, base_pred, current_pred)
            base_m = metrics(rc["tons"], rc["base_pred"])
            current_m = metrics(rc["tons"], rc["current_pred"])
            metric_rows.append({"split": split, "dataset": dataset, **{f"base_{k}": v for k, v in base_m.items()}, **{f"current_{k}": v for k, v in current_m.items()}})
            route_rows.append(rc.assign(split=split, dataset=dataset))
            commodity_rows.append(cc.assign(split=split, dataset=dataset))

    route_all = pd.concat(route_rows, ignore_index=True)
    commodity_all = pd.concat(commodity_rows, ignore_index=True)

    weighted_metric_board(metric_rows).to_csv(RESULT_ROOT / "base_vs_current_weighted_metrics.csv", index=False)
    route_all.to_csv(RESULT_ROOT / "base_vs_current_route_rows.csv", index=False)
    commodity_all.to_csv(RESULT_ROOT / "base_vs_current_commodity_rows.csv", index=False)
    sign_flip_summary(route_all, ["dataset", "origin", "destination"]).sort_values(
        ["dataset", "current_sse"], ascending=[True, False]
    ).to_csv(RESULT_ROOT / "route_sign_and_sse_summary.csv", index=False)
    sign_flip_summary(commodity_all, ["dataset", "commodity_group"]).sort_values(
        ["dataset", "current_sse"], ascending=[True, False]
    ).to_csv(RESULT_ROOT / "commodity_sign_and_sse_summary.csv", index=False)

    print((RESULT_ROOT / "base_vs_current_weighted_metrics.csv").read_text())


if __name__ == "__main__":
    run()
