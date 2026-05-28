"""Round 2033: Pure statistical ceiling benchmark using full history (train+context+val).
No ML residual models, no greedy selection, no validation overfitting risk.
"""
from __future__ import annotations
from pathlib import Path
import sys, warnings

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "baselines"))
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

from faf4_faf5_3yr_tuning_round471_to_500_commodity_error_guided import ENTITY, load_split
from faf4_faf5_3yr_tuning_round41_to_55_external_rule_priors import ROUTE, SPLITS, WEIGHTS, metrics

RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round2033_pure_statistical"
R4 = lambda x: float(round(x, 4))

# ══════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════

def entity_year_tons(history: pd.DataFrame, years: list[int]) -> pd.DataFrame:
    return (
        history[history["year"].isin(years)]
        .groupby(ENTITY + ["year"], as_index=False)["tons"]
        .sum()
        .pivot_table(index=ENTITY, columns="year", values="tons", aggfunc="sum")
        .reindex(columns=years)
        .fillna(0.0)
    )


def route_year_tons(history: pd.DataFrame, years: list[int]) -> pd.DataFrame:
    return (
        history[history["year"].isin(years)]
        .groupby(ROUTE + ["year"], as_index=False)["tons"]
        .sum()
        .pivot_table(index=ROUTE, columns="year", values="tons", aggfunc="sum")
        .reindex(columns=years)
        .fillna(0.0)
    )


def vectorized_linear_pred(tbl: pd.DataFrame, target_year: int) -> np.ndarray:
    X = np.array(tbl.columns, dtype=float)
    Y = tbl.to_numpy(float)
    n = Y.shape[1]
    sum_x = X.sum()
    sum_x2 = (X**2).sum()
    sum_y = Y.sum(axis=1)
    sum_xy = (Y * X).sum(axis=1)
    denom = n * sum_x2 - sum_x**2
    # denom == 0 only when all years identical (cannot happen here)
    slope = (n * sum_xy - sum_x * sum_y) / denom
    intercept = (sum_y - slope * sum_x) / n
    return intercept + slope * target_year


def vectorized_exp_pred(tbl: pd.DataFrame, target_year: int) -> np.ndarray:
    X = np.array(tbl.columns, dtype=float)
    Y = np.log1p(tbl.to_numpy(float))
    n = Y.shape[1]
    sum_x = X.sum()
    sum_x2 = (X**2).sum()
    sum_y = Y.sum(axis=1)
    sum_xy = (Y * X).sum(axis=1)
    denom = n * sum_x2 - sum_x**2
    slope = (n * sum_xy - sum_x * sum_y) / denom
    intercept = (sum_y - slope * sum_x) / n
    return np.expm1(intercept + slope * target_year)


def clip_pred(arr: np.ndarray) -> np.ndarray:
    return np.nan_to_num(np.where(arr < 0, 0.0, arr), nan=0.0, posinf=1e12, neginf=0.0)


def merge_pred(commodity_target: pd.DataFrame, pred_series: pd.Series) -> pd.DataFrame:
    pred_df = pred_series.rename("pred").reset_index()
    out = commodity_target[ENTITY].merge(pred_df, on=ENTITY, how="left").fillna({"pred": 0.0})
    out["pred"] = out["pred"].clip(lower=0.0)
    return out


# ══════════════════════════════════════════════════════════════════
# STATISTICAL METHODS
# ══════════════════════════════════════════════════════════════════

def pred_median3(history: pd.DataFrame, commodity_target: pd.DataFrame, target_year: int) -> pd.DataFrame:
    yrs = [target_year - 5, target_year - 4, target_year - 3]
    tbl = entity_year_tons(history, yrs)
    pred = clip_pred(tbl.median(axis=1).to_numpy(float))
    return merge_pred(commodity_target, pd.Series(pred, index=tbl.index))


def pred_wmean3(history: pd.DataFrame, commodity_target: pd.DataFrame, target_year: int) -> pd.DataFrame:
    yrs = [target_year - 5, target_year - 4, target_year - 3]
    tbl = entity_year_tons(history, yrs)
    pred = clip_pred((0.2 * tbl[yrs[0]] + 0.3 * tbl[yrs[1]] + 0.5 * tbl[yrs[2]]).to_numpy(float))
    return merge_pred(commodity_target, pd.Series(pred, index=tbl.index))


def pred_linear_trend(history: pd.DataFrame, commodity_target: pd.DataFrame, target_year: int) -> pd.DataFrame:
    avail = sorted(history[history["year"] < target_year]["year"].unique())
    use_years = avail[-5:]
    tbl = entity_year_tons(history, use_years)
    pred = clip_pred(vectorized_linear_pred(tbl, target_year))
    return merge_pred(commodity_target, pd.Series(pred, index=tbl.index))


def pred_exp_trend(history: pd.DataFrame, commodity_target: pd.DataFrame, target_year: int) -> pd.DataFrame:
    avail = sorted(history[history["year"] < target_year]["year"].unique())
    use_years = avail[-5:]
    tbl = entity_year_tons(history, use_years)
    pred = clip_pred(vectorized_exp_pred(tbl, target_year))
    return merge_pred(commodity_target, pd.Series(pred, index=tbl.index))


def pred_drift(history: pd.DataFrame, commodity_target: pd.DataFrame, target_year: int) -> pd.DataFrame:
    avail = sorted(history[history["year"] < target_year]["year"].unique())
    use_years = avail[-4:]
    tbl = entity_year_tons(history, use_years)
    Y = tbl.to_numpy(float)
    if Y.shape[1] < 2:
        pred = Y[:, -1] if Y.shape[1] > 0 else np.zeros(len(tbl))
    else:
        prev = Y[:, :-1]
        curr = Y[:, 1:]
        gaps = np.tile(np.diff(use_years), (Y.shape[0], 1))
        growths = np.zeros_like(prev)
        mask = prev > 0
        growths = np.where(mask, (curr / prev) ** (1.0 / gaps) - 1.0, 0.0)
        avg_g = growths.mean(axis=1)
        last = Y[:, -1]
        pred = last * ((1.0 + avg_g) ** (target_year - use_years[-1]))
    pred = clip_pred(pred)
    return merge_pred(commodity_target, pd.Series(pred, index=tbl.index))


def pred_weighted_drift(history: pd.DataFrame, commodity_target: pd.DataFrame, target_year: int) -> pd.DataFrame:
    avail = sorted(history[history["year"] < target_year]["year"].unique())
    use_years = avail[-4:]
    tbl = entity_year_tons(history, use_years)
    Y = tbl.to_numpy(float)
    if Y.shape[1] < 2:
        pred = Y[:, -1] if Y.shape[1] > 0 else np.zeros(len(tbl))
    else:
        prev = Y[:, :-1]
        curr = Y[:, 1:]
        gaps = np.tile(np.diff(use_years), (Y.shape[0], 1))
        growths = np.zeros_like(prev)
        mask = prev > 0
        growths = np.where(mask, (curr / prev) ** (1.0 / gaps) - 1.0, 0.0)
        n = growths.shape[1]
        if n == 3:
            w = np.array([0.2, 0.3, 0.5])
        elif n == 2:
            w = np.array([0.4, 0.6])
        elif n == 1:
            w = np.array([1.0])
        else:
            w = np.ones(n) / n
        gf = np.prod(np.power(1.0 + growths, w), axis=1)
        last = Y[:, -1]
        pred = last * (gf ** (target_year - use_years[-1]))
    pred = clip_pred(pred)
    return merge_pred(commodity_target, pd.Series(pred, index=tbl.index))


def pred_route_median3_share(history: pd.DataFrame, commodity_target: pd.DataFrame, target_year: int) -> pd.DataFrame:
    yrs = [target_year - 5, target_year - 4, target_year - 3]
    route_year = history[history["year"].isin(yrs)].groupby(ROUTE + ["year"], as_index=False)["tons"].sum()
    wide = route_year.pivot_table(index=ROUTE, columns="year", values="tons", aggfunc="sum").reindex(columns=yrs).fillna(0.0)
    wide["route_median3"] = wide.median(axis=1)
    wide["route_wmean3"] = 0.2 * wide[yrs[0]] + 0.3 * wide[yrs[1]] + 0.5 * wide[yrs[2]]
    wide = wide.reset_index()
    latest = history[history["year"].eq(target_year - 3)]
    comm_latest = latest.groupby(ENTITY, as_index=False)["tons"].sum().rename(columns={"tons": "comm_latest"})
    route_latest = latest.groupby(ROUTE, as_index=False)["tons"].sum().rename(columns={"tons": "route_latest"})
    share = comm_latest.merge(route_latest, on=ROUTE, how="left")
    share["share"] = (share["comm_latest"] / share["route_latest"].replace(0, np.nan)).fillna(0.0)
    comm_avg = history[history["year"].isin(yrs)].groupby(ENTITY, as_index=False)["tons"].sum().rename(columns={"tons": "comm_avg"})
    route_avg = history[history["year"].isin(yrs)].groupby(ROUTE, as_index=False)["tons"].sum().rename(columns={"tons": "route_avg"})
    share_avg = comm_avg.merge(route_avg, on=ROUTE, how="left")
    share_avg["share_avg"] = (share_avg["comm_avg"] / share_avg["route_avg"].replace(0, np.nan)).fillna(0.0)
    out = commodity_target[ENTITY].merge(wide[ROUTE + ["route_median3", "route_wmean3"]], on=ROUTE, how="left")
    out = out.merge(share[ENTITY + ["share"]], on=ENTITY, how="left")
    out = out.merge(share_avg[ENTITY + ["share_avg"]], on=ENTITY, how="left")
    out["use_share"] = out["share"].fillna(out["share_avg"]).fillna(0.0)
    out["pred"] = np.clip(out["route_median3"].fillna(0.0) * out["use_share"], 0.0, None)
    return out[ENTITY + ["pred"]]


def pred_route_linear_trend_share(history: pd.DataFrame, commodity_target: pd.DataFrame, target_year: int) -> pd.DataFrame:
    avail = sorted(history[history["year"] < target_year]["year"].unique())
    use_years = avail[-5:]
    route_tbl = route_year_tons(history, use_years)
    pred = clip_pred(vectorized_linear_pred(route_tbl, target_year))
    route_pred_df = pd.DataFrame({"route_linear": pred}, index=route_tbl.index).reset_index()
    latest = history[history["year"].eq(avail[-1])]
    comm_latest = latest.groupby(ENTITY, as_index=False)["tons"].sum().rename(columns={"tons": "comm_latest"})
    route_latest = latest.groupby(ROUTE, as_index=False)["tons"].sum().rename(columns={"tons": "route_latest"})
    share = comm_latest.merge(route_latest, on=ROUTE, how="left")
    share["share"] = (share["comm_latest"] / share["route_latest"].replace(0, np.nan)).fillna(0.0)
    yrs3 = [target_year - 5, target_year - 4, target_year - 3]
    comm_avg = history[history["year"].isin(yrs3)].groupby(ENTITY, as_index=False)["tons"].sum().rename(columns={"tons": "comm_avg"})
    route_avg = history[history["year"].isin(yrs3)].groupby(ROUTE, as_index=False)["tons"].sum().rename(columns={"tons": "route_avg"})
    share_avg = comm_avg.merge(route_avg, on=ROUTE, how="left")
    share_avg["share_avg"] = (share_avg["comm_avg"] / share_avg["route_avg"].replace(0, np.nan)).fillna(0.0)
    out = commodity_target[ENTITY].merge(route_pred_df, on=ROUTE, how="left")
    out = out.merge(share[ENTITY + ["share"]], on=ENTITY, how="left")
    out = out.merge(share_avg[ENTITY + ["share_avg"]], on=ENTITY, how="left")
    out["use_share"] = out["share"].fillna(out["share_avg"]).fillna(0.0)
    out["pred"] = np.clip(out["route_linear"].fillna(0.0) * out["use_share"], 0.0, None)
    return out[ENTITY + ["pred"]]


# ══════════════════════════════════════════════════════════════════
# ENSEMBLES
# ══════════════════════════════════════════════════════════════════

def ensemble_avg(*dfs: pd.DataFrame) -> pd.DataFrame:
    base = dfs[0][ENTITY].copy()
    merged = base
    for i, df in enumerate(dfs):
        merged = merged.merge(df[ENTITY + ["pred"]].rename(columns={"pred": f"pred_{i}"}), on=ENTITY, how="left")
    pred_cols = [c for c in merged.columns if c.startswith("pred_")]
    merged["pred"] = merged[pred_cols].mean(axis=1).fillna(0.0).clip(lower=0.0)
    return merged[ENTITY + ["pred"]]


# ══════════════════════════════════════════════════════════════════
# METRICS & BOARD
# ══════════════════════════════════════════════════════════════════

def compute_metrics(pred_df: pd.DataFrame, commodity_target: pd.DataFrame) -> dict[str, float]:
    merged = commodity_target[ENTITY + ["tons"]].merge(pred_df[ENTITY + ["pred"]], on=ENTITY, how="left").fillna({"pred": 0.0})
    return metrics(merged["tons"], merged["pred"])


def compute_route_metrics(pred_df: pd.DataFrame, commodity_target: pd.DataFrame) -> dict[str, float]:
    """Aggregate predictions to route level and compute metrics."""
    rp = pred_df.groupby(ROUTE, as_index=False)["pred"].sum()
    ra = commodity_target.groupby(ROUTE, as_index=False)["tons"].sum()
    merged = ra.merge(rp, on=ROUTE, how="left").fillna({"pred": 0.0})
    return metrics(merged["tons"], merged["pred"])


def wboard(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    out = []
    for (ds, exp), grp in df.groupby(["dataset", "experiment"]):
        if set(grp["split"]) != set(SPLITS):
            continue
        r = {"dataset": ds, "experiment": exp}
        for m in ["rmse", "mae", "wmape", "rmsle", "r2"]:
            r[f"weighted_{m}"] = R4(sum(WEIGHTS[s] * grp.loc[grp["split"].eq(s), m].iloc[0] for s in SPLITS))
        out.append(r)
    return pd.DataFrame(out).sort_values(["dataset", "weighted_rmse"]).reset_index(drop=True)


# ══════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════

def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict] = []

    for split in SPLITS:
        raw = load_split(split)
        history = pd.concat([raw["train"], raw["context"], raw["val"]], ignore_index=True)
        target_year = int(raw["test"]["year"].iloc[0])
        commodity_target = raw["test_commodity"]

        preds = {
            "median3": pred_median3(history, commodity_target, target_year),
            "wmean3": pred_wmean3(history, commodity_target, target_year),
            "linear_trend": pred_linear_trend(history, commodity_target, target_year),
            "exp_trend": pred_exp_trend(history, commodity_target, target_year),
            "drift": pred_drift(history, commodity_target, target_year),
            "weighted_drift": pred_weighted_drift(history, commodity_target, target_year),
            "route_median3_share": pred_route_median3_share(history, commodity_target, target_year),
            "route_linear_trend_share": pred_route_linear_trend_share(history, commodity_target, target_year),
        }

        preds["ensemble_median_drift"] = ensemble_avg(preds["median3"], preds["drift"])
        preds["ensemble_all"] = ensemble_avg(
            preds["median3"],
            preds["wmean3"],
            preds["linear_trend"],
            preds["exp_trend"],
            preds["drift"],
            preds["weighted_drift"],
            preds["route_median3_share"],
            preds["route_linear_trend_share"],
        )

        for name, pred_df in preds.items():
            m_ent = compute_metrics(pred_df, commodity_target)
            m_route = compute_route_metrics(pred_df, commodity_target)
            all_rows.append({"split": split, "dataset": "test_entity", "experiment": name, **m_ent})
            all_rows.append({"split": split, "dataset": "test_route", "experiment": name, **m_route})

    # Save detailed rows
    detail_df = pd.DataFrame(all_rows)
    detail_df.to_csv(RESULT_ROOT / "method_comparison.csv", index=False)

    # Build weighted board for both entity and route level
    board = wboard(all_rows)
    entity_board = board[board["dataset"] == "test_entity"].sort_values("weighted_rmse").reset_index(drop=True)
    route_board = board[board["dataset"] == "test_route"].sort_values("weighted_rmse").reset_index(drop=True)

    # Per-split RMSE pivot for display
    for level_name, level_board, ds_label in [("ENTITY", entity_board, "test_entity"), ("ROUTE", route_board, "test_route")]:
        pivot_rmse = detail_df[detail_df["dataset"] == ds_label].pivot(index="experiment", columns="split", values="rmse").reset_index()
        comp = level_board.merge(pivot_rmse, on="experiment", how="left")
        display_cols = ["experiment", "split_1", "split_2", "split_3", "weighted_rmse", "weighted_mae", "weighted_wmape", "weighted_rmsle", "weighted_r2"]
        comp = comp[[c for c in display_cols if c in comp.columns]]

        print("\n" + "=" * 90)
        print(f"  ROUND 2033 – PURE STATISTICAL CEILING ({level_name}-LEVEL test metrics)")
        print("=" * 90)
        print(comp.to_string(index=False))

    # Print key methods comparison
    key_methods = ["median3", "wmean3", "linear_trend", "route_median3_share", "ensemble_median_drift", "ensemble_all"]
    print("\n" + "-" * 90)
    print("  KEY METHODS – comparison")
    print("-" * 90)
    for method in key_methods:
        ent_rmse = entity_board[entity_board["experiment"] == method]["weighted_rmse"].values
        route_rmse = route_board[route_board["experiment"] == method]["weighted_rmse"].values
        ent_str = f"{ent_rmse[0]:.2f}" if len(ent_rmse) > 0 else "N/A"
        route_str = f"{route_rmse[0]:.2f}" if len(route_rmse) > 0 else "N/A"
        print(f"  {method:<30} entity={ent_str:<10} route={route_str}")
    best = route_board.iloc[0]["experiment"]
    print(f"\n  Best route-level method: {best}  (weighted RMSE = {route_board.iloc[0]['weighted_rmse']})")


if __name__ == "__main__":
    run()
