"""Round 2034: Pure Statistical Forecasting with Train+Context only (NO val leakage).
Goal: Measure the true statistical ceiling using only train+context history.
No val data used. No ML models. Pure time-series extrapolation.
"""
from __future__ import annotations
from pathlib import Path
import sys, warnings
import numpy as np, pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "baselines"))
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

from faf4_faf5_3yr_tuning_round471_to_500_commodity_error_guided import ENTITY, load_split
from faf4_faf5_3yr_tuning_round41_to_55_external_rule_priors import ROUTE, SPLITS, WEIGHTS, metrics

RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round2034_pure_statistical_no_val"
R4 = lambda x: float(round(x, 4))

# ══════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════

def entity_history(history, years):
    return (history[history["year"].isin(years)]
            .groupby(ENTITY + ["year"], as_index=False)["tons"].sum()
            .pivot_table(index=ENTITY, columns="year", values="tons", aggfunc="sum")
            .reindex(columns=years).fillna(0.0))

def route_history(history, years):
    return (history[history["year"].isin(years)]
            .groupby(ROUTE + ["year"], as_index=False)["tons"].sum()
            .pivot_table(index=ROUTE, columns="year", values="tons", aggfunc="sum")
            .reindex(columns=years).fillna(0.0))

def clip_pred(arr):
    return np.nan_to_num(np.where(arr < 0, 0.0, arr), nan=0.0, posinf=1e12, neginf=0.0)

def merge_pred(tgt_e, pred_series):
    pred_df = pred_series.rename("pred").reset_index()
    out = tgt_e[ENTITY].merge(pred_df, on=ENTITY, how="left").fillna({"pred": 0.0})
    out["pred"] = out["pred"].clip(lower=0.0)
    return out

def compute_route_metrics(pred_df, commodity_target):
    rp = pred_df.groupby(ROUTE, as_index=False)["pred"].sum()
    ra = commodity_target.groupby(ROUTE, as_index=False)["tons"].sum()
    merged = ra.merge(rp, on=ROUTE, how="left").fillna({"pred": 0.0})
    return metrics(merged["tons"], merged["pred"])

# ══════════════════════════════════════════════════════════════════
# STATISTICAL FORECAST METHODS (train+context only)
# ══════════════════════════════════════════════════════════════════

# ── Method 1: Median3 (baseline, same as before) ──
def pred_median3(history, tgt_e, tgt_y):
    yrs = [tgt_y - 5, tgt_y - 4, tgt_y - 3]
    tbl = entity_history(history, yrs)
    pred = clip_pred(tbl.median(axis=1).to_numpy(float))
    return merge_pred(tgt_e, pd.Series(pred, index=tbl.index))

# ── Method 2: Wmean3 ──
def pred_wmean3(history, tgt_e, tgt_y):
    yrs = [tgt_y - 5, tgt_y - 4, tgt_y - 3]
    tbl = entity_history(history, yrs)
    w = np.array([0.2, 0.3, 0.5])
    pred = clip_pred((tbl.to_numpy(float) * w).sum(axis=1))
    return merge_pred(tgt_e, pd.Series(pred, index=tbl.index))

# ── Method 3: Median5 (uses context year, 5-year median) ──
def pred_median5(history, tgt_e, tgt_y):
    yrs = [tgt_y - 7, tgt_y - 6, tgt_y - 5, tgt_y - 4, tgt_y - 3]
    tbl = entity_history(history, yrs)
    pred = clip_pred(tbl.median(axis=1).to_numpy(float))
    return merge_pred(tgt_e, pd.Series(pred, index=tbl.index))

# ── Method 4: Wmean5 ──
def pred_wmean5(history, tgt_e, tgt_y):
    yrs = [tgt_y - 7, tgt_y - 6, tgt_y - 5, tgt_y - 4, tgt_y - 3]
    tbl = entity_history(history, yrs)
    w = np.array([0.05, 0.10, 0.20, 0.30, 0.35])
    pred = clip_pred((tbl.to_numpy(float) * w).sum(axis=1))
    return merge_pred(tgt_e, pd.Series(pred, index=tbl.index))

# ── Method 5: Linear trend on all history (train+context) ──
def pred_linear_trend_full(history, tgt_e, tgt_y):
    avail = sorted(history["year"].unique())
    if len(avail) < 3:
        return pred_median3(history, tgt_e, tgt_y)
    tbl = entity_history(history, avail)
    X = np.array(avail, dtype=float)
    Y = tbl.to_numpy(float)
    n = Y.shape[1]
    sum_x = X.sum()
    sum_x2 = (X**2).sum()
    sum_y = Y.sum(axis=1)
    sum_xy = (Y * X).sum(axis=1)
    denom = n * sum_x2 - sum_x**2
    denom = np.where(denom == 0, 1e-9, denom)
    slope = (n * sum_xy - sum_x * sum_y) / denom
    intercept = (sum_y - slope * sum_x) / n
    pred = intercept + slope * tgt_y
    return merge_pred(tgt_e, pd.Series(clip_pred(pred), index=tbl.index))

# ── Method 6: Exp trend on all history ──
def pred_exp_trend_full(history, tgt_e, tgt_y):
    avail = sorted(history["year"].unique())
    if len(avail) < 3:
        return pred_median3(history, tgt_e, tgt_y)
    tbl = entity_history(history, avail)
    X = np.array(avail, dtype=float)
    Y = np.log1p(tbl.to_numpy(float))
    n = Y.shape[1]
    sum_x = X.sum()
    sum_x2 = (X**2).sum()
    sum_y = Y.sum(axis=1)
    sum_xy = (Y * X).sum(axis=1)
    denom = n * sum_x2 - sum_x**2
    denom = np.where(denom == 0, 1e-9, denom)
    slope = (n * sum_xy - sum_x * sum_y) / denom
    intercept = (sum_y - slope * sum_x) / n
    pred = np.expm1(intercept + slope * tgt_y)
    return merge_pred(tgt_e, pd.Series(clip_pred(pred), index=tbl.index))

# ── Method 7: Median 3-year-forward growth ──
def pred_median_3y_growth(history, tgt_e, tgt_y):
    avail = sorted(history["year"].unique())
    if len(avail) < 6:
        return pred_median3(history, tgt_e, tgt_y)
    tbl = entity_history(history, avail)
    vals = tbl.to_numpy(float)
    n_years = vals.shape[1]
    growths = []
    for i in range(n_years - 3):
        prev = vals[:, i]
        curr = vals[:, i + 3]
        g = np.where(prev > 0, curr / prev, 1.0)
        growths.append(g)
    if not growths:
        return pred_median3(history, tgt_e, tgt_y)
    median_growth = np.median(np.stack(growths, axis=1), axis=1)
    last_year = avail[-1]
    last_vals = vals[:, -1]
    pred = last_vals * median_growth
    return merge_pred(tgt_e, pd.Series(clip_pred(pred), index=tbl.index))

# ── Method 8: Route median5 + share ──
def pred_route_median5_share(history, tgt_e, tgt_y):
    yrs = [tgt_y - 7, tgt_y - 6, tgt_y - 5, tgt_y - 4, tgt_y - 3]
    route_tbl = route_history(history, yrs)
    route_median = route_tbl.median(axis=1)
    # Latest year share
    latest = history[history["year"].eq(tgt_y - 3)]
    comm_latest = latest.groupby(ENTITY, as_index=False)["tons"].sum().rename(columns={"tons": "comm_latest"})
    route_latest = latest.groupby(ROUTE, as_index=False)["tons"].sum().rename(columns={"tons": "route_latest"})
    share = comm_latest.merge(route_latest, on=ROUTE, how="left")
    share["share"] = (share["comm_latest"] / share["route_latest"].replace(0, np.nan)).fillna(0.0)
    out = tgt_e[ENTITY].merge(route_median.rename("route_base").reset_index(), on=ROUTE, how="left")
    out = out.merge(share[ENTITY + ["share"]], on=ENTITY, how="left")
    out["share"] = out["share"].fillna(0.0)
    out["pred"] = (out["route_base"].fillna(0.0) * out["share"]).clip(lower=0.0)
    return out[ENTITY + ["pred"]]

# ── Method 9: Route linear trend + share ──
def pred_route_linear_trend_share(history, tgt_e, tgt_y):
    avail = sorted(history["year"].unique())
    route_tbl = route_history(history, avail)
    X = np.array(avail, dtype=float)
    Y = route_tbl.to_numpy(float)
    n = Y.shape[1]
    sum_x = X.sum(); sum_x2 = (X**2).sum(); sum_y = Y.sum(axis=1); sum_xy = (Y * X).sum(axis=1)
    denom = n * sum_x2 - sum_x**2
    denom = np.where(denom == 0, 1e-9, denom)
    slope = (n * sum_xy - sum_x * sum_y) / denom
    intercept = (sum_y - slope * sum_x) / n
    route_pred = intercept + slope * tgt_y
    route_pred = pd.Series(clip_pred(route_pred), index=route_tbl.index).rename("route_base")
    # Share from latest year
    latest = history[history["year"].eq(avail[-1])]
    comm_latest = latest.groupby(ENTITY, as_index=False)["tons"].sum().rename(columns={"tons": "comm_latest"})
    route_latest = latest.groupby(ROUTE, as_index=False)["tons"].sum().rename(columns={"tons": "route_latest"})
    share = comm_latest.merge(route_latest, on=ROUTE, how="left")
    share["share"] = (share["comm_latest"] / share["route_latest"].replace(0, np.nan)).fillna(0.0)
    out = tgt_e[ENTITY].merge(route_pred.reset_index(), on=ROUTE, how="left")
    out = out.merge(share[ENTITY + ["share"]], on=ENTITY, how="left")
    out["share"] = out["share"].fillna(0.0)
    out["pred"] = (out["route_base"].fillna(0.0) * out["share"]).clip(lower=0.0)
    return out[ENTITY + ["pred"]]

# ── Method 10: Mean of all history ──
def pred_mean_all(history, tgt_e, tgt_y):
    avail = sorted(history["year"].unique())
    tbl = entity_history(history, avail)
    pred = clip_pred(tbl.mean(axis=1).to_numpy(float))
    return merge_pred(tgt_e, pd.Series(pred, index=tbl.index))

# ── Method 11: Last year carry forward ──
def pred_last_year(history, tgt_e, tgt_y):
    avail = sorted(history["year"].unique())
    tbl = entity_history(history, avail)
    pred = clip_pred(tbl.iloc[:, -1].to_numpy(float))
    return merge_pred(tgt_e, pd.Series(pred, index=tbl.index))

# ══════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════

def run():
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    all_rows = []

    for split in SPLITS:
        raw = load_split(split)
        # ONLY train + context, NO val
        history = pd.concat([raw["train"], raw["context"]], ignore_index=True)
        target_year = int(raw["test"]["year"].iloc[0])
        commodity_target = raw["test_commodity"]

        preds = {
            "median3": pred_median3(history, commodity_target, target_year),
            "wmean3": pred_wmean3(history, commodity_target, target_year),
            "median5": pred_median5(history, commodity_target, target_year),
            "wmean5": pred_wmean5(history, commodity_target, target_year),
            "linear_trend_full": pred_linear_trend_full(history, commodity_target, target_year),
            "exp_trend_full": pred_exp_trend_full(history, commodity_target, target_year),
            "median_3y_growth": pred_median_3y_growth(history, commodity_target, target_year),
            "route_median5_share": pred_route_median5_share(history, commodity_target, target_year),
            "route_linear_trend_share": pred_route_linear_trend_share(history, commodity_target, target_year),
            "mean_all": pred_mean_all(history, commodity_target, target_year),
            "last_year": pred_last_year(history, commodity_target, target_year),
        }

        for name, pred_df in preds.items():
            m = compute_route_metrics(pred_df, commodity_target)
            all_rows.append({"split": split, "dataset": "test_route", "experiment": name, **m})

    # Save
    detail_df = pd.DataFrame(all_rows)
    detail_df.to_csv(RESULT_ROOT / "method_comparison.csv", index=False)

    # Weighted board
    board = []
    for exp, grp in detail_df.groupby("experiment"):
        if set(grp["split"]) != set(SPLITS):
            continue
        r = {"experiment": exp}
        for m in ["rmse", "mae", "wmape", "rmsle", "r2"]:
            r[f"weighted_{m}"] = R4(sum(WEIGHTS[s] * grp.loc[grp["split"].eq(s), m].iloc[0] for s in SPLITS))
        board.append(r)
    board_df = pd.DataFrame(board).sort_values("weighted_rmse").reset_index(drop=True)
    board_df.to_csv(RESULT_ROOT / "route_weighted_metrics.csv", index=False)

    # Pivot for display
    pivot_rmse = detail_df.pivot(index="experiment", columns="split", values="rmse").reset_index()
    comp = board_df.merge(pivot_rmse, on="experiment", how="left")

    print("\n" + "=" * 90)
    print("  ROUND 2034 – PURE STATISTICAL (train+context only, NO val leakage)")
    print("  Route-Level Test RMSE")
    print("=" * 90)
    print(comp.to_string(index=False))

    print("\n" + "-" * 90)
    print("  Comparison with ML models (test route-level RMSE)")
    print("-" * 90)
    print(f"  base_median3 (from R2023)           ~1901")
    print(f"  R2023 greedy stack                  1631")
    print(f"  R2030 greedy stack                  1629")
    print(f"  Best pure statistical (this round)  {comp.iloc[0]['weighted_rmse']}")
    print(f"  Gap to R2030                        {comp.iloc[0]['weighted_rmse'] - 1629:.1f}")

if __name__ == "__main__":
    run()
