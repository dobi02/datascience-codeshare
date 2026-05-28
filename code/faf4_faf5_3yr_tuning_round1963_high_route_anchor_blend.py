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


RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round1963_high_route_anchor_blend"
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


def route_metrics(route_target: pd.DataFrame, pred: pd.DataFrame, base_pred: pd.DataFrame) -> dict[str, float]:
    route_pred = pred.groupby(ROUTE, as_index=False)["pred"].sum()
    base_route_pred = base_pred.groupby(ROUTE, as_index=False)["pred"].sum().rename(columns={"pred": "base_pred"})
    actual = route_target[ROUTE + ["tons"]].merge(route_pred, on=ROUTE, how="left").merge(base_route_pred, on=ROUTE, how="left").fillna(0.0)
    out = metrics(actual["tons"], actual["pred"])
    actual["base_sse"] = np.square(actual["tons"] - actual["base_pred"])
    actual["sse"] = np.square(actual["tons"] - actual["pred"])
    out["top5_sse"] = float(actual.sort_values("base_sse", ascending=False).head(5)["sse"].sum())
    return out


def anchor_values(frame: pd.DataFrame, anchor: str) -> pd.Series:
    if anchor == "lag3":
        return frame["comm_lag3"]
    if anchor == "wmean3":
        return frame["comm_wmean3"]
    if anchor == "avg3":
        return frame["comm_avg3"]
    if anchor == "max3":
        return frame[["comm_lag5", "comm_lag4", "comm_lag3"]].max(axis=1)
    if anchor == "min3":
        return frame[["comm_lag5", "comm_lag4", "comm_lag3"]].min(axis=1)
    raise KeyError(anchor)


def blend_high_route_anchor(base_pred: pd.DataFrame, route_q: float, share_min: float, lam: float, anchor: str, intrastate_only: bool) -> pd.DataFrame:
    out = base_pred.copy()
    route_total = out.groupby(ROUTE)["pred"].transform("sum")
    route_rank = route_total.rank(pct=True)
    share = out["pred"] / route_total.replace(0.0, np.nan)
    mask = route_rank.ge(route_q) & share.fillna(0.0).ge(share_min)
    if intrastate_only:
        mask &= out["origin"].eq(out["destination"])
    out.loc[mask, "pred"] = ((1.0 - lam) * out.loc[mask, "pred"] + lam * anchor_values(out.loc[mask], anchor)).clip(lower=0.0)
    return out


def apply_current_stack(
    base_pred: pd.DataFrame,
    history: pd.DataFrame,
    target_year: int,
    train_all: pd.DataFrame,
    pred_all: pd.DataFrame,
    state_year: pd.DataFrame,
    national: pd.DataFrame,
) -> pd.DataFrame:
    pred = base_current_best(base_pred, history, target_year, train_all, pred_all, state_year, national)
    for commodity, routes, sign, alpha in current_stack_adjustments():
        route_commodity_log_adjust(pred, commodity, routes, sign, alpha)
    return pred


def candidate_specs() -> dict[str, tuple[float, float, float, str, bool] | None]:
    specs: dict[str, tuple[float, float, float, str, bool] | None] = {"current_no_anchor_blend": None}
    # Focused grid after the broad first run timed out: only high-volume intrastate
    # routes, and only anchors most likely to change scale without route labels.
    for anchor in ["lag3", "wmean3", "max3", "min3"]:
        for route_q in [0.990, 0.995]:
            for share_min in [0.05, 0.10]:
                for lam in [0.10, 0.20, 0.35]:
                    specs[f"{anchor}_q{route_q:.3f}_share{share_min:.2f}_lam{lam:.2f}_intra"] = (
                        route_q,
                        share_min,
                        lam,
                        anchor,
                        True,
                    )
    return specs


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    specs = candidate_specs()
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
            base_pred0 = pred_all[
                ENTITY + ["commodity_group", "base_comm_pred", "comm_lag5", "comm_lag4", "comm_lag3", "comm_avg3", "comm_wmean3", "comm_median3"]
            ].rename(columns={"base_comm_pred": "pred"})
            for name, spec in specs.items():
                base_pred = base_pred0.copy() if spec is None else blend_high_route_anchor(base_pred0, *spec)
                pred = apply_current_stack(base_pred, history, target_year, train_all, pred_all, state_year, national)
                rows.append({"split": split, "dataset": dataset, "experiment": name, **route_metrics(route_target, pred, base_pred0)})

    split_df = pd.DataFrame(rows)
    board = weighted_board(rows)
    split_df.to_csv(RESULT_ROOT / "route_split_metrics.csv", index=False)
    board.to_csv(RESULT_ROOT / "route_weighted_metrics.csv", index=False)
    print(board.groupby("dataset").head(12).to_string(index=False))


if __name__ == "__main__":
    run()
