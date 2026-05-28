"""Round 2035_fast: Quick test of median5 base improvement.
Uses train+context+val as full history (as user requested).
Simplified pipeline: median5 base + fixed LGBM residual + route alloc.
"""
from __future__ import annotations
from pathlib import Path
import sys, warnings, time
import numpy as np, pandas as pd
from lightgbm import LGBMRegressor

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "baselines"))
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

from faf4_faf5_3yr_tuning_round471_to_500_commodity_error_guided import ENTITY, load_split
from faf4_faf5_3yr_tuning_round41_to_55_external_rule_priors import ROUTE, SPLITS, WEIGHTS, metrics

RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round2035_fast"
RANDOM_STATE = 20260528
R4 = lambda x: float(round(x, 4))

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

def pred_median3(history, tgt_e, tgt_y):
    yrs = [tgt_y - 5, tgt_y - 4, tgt_y - 3]
    tbl = entity_history(history, yrs)
    pred = tbl.median(axis=1).fillna(0.0).clip(lower=0.0)
    out = tgt_e[ENTITY].merge(pred.rename("pred").reset_index(), on=ENTITY, how="left")
    out["pred"] = out["pred"].fillna(0.0)
    return out[ENTITY + ["pred"]]

def pred_median5(history, tgt_e, tgt_y):
    yrs = [tgt_y - 7, tgt_y - 6, tgt_y - 5, tgt_y - 4, tgt_y - 3]
    tbl = entity_history(history, yrs)
    pred = tbl.median(axis=1).fillna(0.0).clip(lower=0.0)
    out = tgt_e[ENTITY].merge(pred.rename("pred").reset_index(), on=ENTITY, how="left")
    out["pred"] = out["pred"].fillna(0.0)
    return out[ENTITY + ["pred"]]

def pred_route_median5_share(history, tgt_e, tgt_y):
    yrs = [tgt_y - 7, tgt_y - 6, tgt_y - 5, tgt_y - 4, tgt_y - 3]
    rtbl = route_history(history, yrs)
    route_base = rtbl.median(axis=1).fillna(0.0).rename("route_base").reset_index()
    latest = history[history["year"].eq(tgt_y - 3)]
    comm_latest = latest.groupby(ENTITY, as_index=False)["tons"].sum().rename(columns={"tons": "comm_latest"})
    route_latest = latest.groupby(ROUTE, as_index=False)["tons"].sum().rename(columns={"tons": "route_latest"})
    share = comm_latest.merge(route_latest, on=ROUTE, how="left")
    share["share"] = (share["comm_latest"] / share["route_latest"].replace(0, np.nan)).fillna(0.0)
    out = tgt_e[ENTITY].merge(route_base, on=ROUTE, how="left")
    out = out.merge(share[ENTITY + ["share"]], on=ENTITY, how="left")
    out["share"] = out["share"].fillna(0.0)
    out["pred"] = (out["route_base"].fillna(0.0) * out["share"]).clip(lower=0.0)
    return out[ENTITY + ["pred"]]

def compute_route_metrics(pred_df, commodity_target):
    rp = pred_df.groupby(ROUTE, as_index=False)["pred"].sum()
    ra = commodity_target.groupby(ROUTE, as_index=False)["tons"].sum()
    merged = ra.merge(rp, on=ROUTE, how="left").fillna({"pred": 0.0})
    return metrics(merged["tons"], merged["pred"])

def simple_lgb_residual(history, tgt_e, tgt_y):
    yrs = [tgt_y - 5, tgt_y - 4, tgt_y - 3]
    base = entity_history(history, yrs).median(axis=1)
    # Build training data from history
    all_years = sorted(history["year"].unique())
    train_rows = []
    for i, yr in enumerate(all_years):
        if i < 3: continue
        prev_years = all_years[max(0, i-3):i]
        if len(prev_years) < 3: continue
        prev_tbl = entity_history(history[history["year"] < yr], yr)
        prev_base = prev_tbl.median(axis=1)
        actual = history[history["year"].eq(yr)].groupby(ENTITY, as_index=False)["tons"].sum()
        merged = actual.merge(prev_base.rename("base").reset_index(), on=ENTITY, how="left").fillna({"base": 0.0})
        merged["log_residual"] = np.log1p(merged["tons"].clip(lower=0.0)) - np.log1p(merged["base"].clip(lower=0.0))
        merged["target_year"] = yr
        merged["base_rank_pct"] = merged["base"].rank(pct=True)
        train_rows.append(merged)
    if not train_rows:
        return tgt_e[ENTITY + ["pred"]].assign(pred=0.0)
    train_df = pd.concat(train_rows, ignore_index=True)
    
    # Simple features
    train_df["is_intrastate"] = (train_df["origin"] == train_df["destination"]).astype(float)
    pred_df = tgt_e[ENTITY].copy()
    pred_df["base"] = base.reindex(pd.MultiIndex.from_frame(pred_df[ENTITY])).fillna(0.0).to_numpy()
    pred_df["base_rank_pct"] = pred_df["base"].rank(pct=True)
    pred_df["is_intrastate"] = (pred_df["origin"] == pred_df["destination"]).astype(float)
    pred_df["target_year"] = tgt_y
    
    cols = ["base_rank_pct", "is_intrastate"]
    raw_pred = np.zeros(len(pred_df))
    for comm, ct in train_df.groupby("commodity", sort=False):
        pm = pred_df["commodity"].eq(comm).to_numpy()
        if not pm.any() or len(ct) < 50: continue
        y = ct["log_residual"].clip(-0.45, 0.45).to_numpy(float)
        Xt = ct[cols].fillna(0.0)
        Xp = pred_df.loc[pm, cols].fillna(0.0)
        m = LGBMRegressor(objective="regression", n_estimators=80, learning_rate=0.02,
                          num_leaves=5, max_depth=3, min_child_samples=10,
                          subsample=0.8, colsample_bytree=0.8, reg_lambda=20.0,
                          random_state=RANDOM_STATE, n_jobs=1, verbose=-1)
        m.fit(Xt, y)
        raw_pred[pm] = np.clip(m.predict(Xp), -0.45, 0.45)
    
    base_vals = pred_df["base"].to_numpy(float).clip(min=0.0)
    vals = np.expm1(np.log1p(base_vals) + 0.08 * raw_pred)
    pred_df["pred"] = np.clip(vals, 0.0, np.maximum(3.0 * base_vals + 100.0, 1000.0))
    return pred_df[ENTITY + ["pred"]]

def run():
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    all_rows = []

    for split in SPLITS:
        raw = load_split(split)
        # Use train+context+val as FULL history (as user requested)
        history = pd.concat([raw["train"], raw["context"], raw["val"]], ignore_index=True)
        target_year = int(raw["test"]["year"].iloc[0])
        commodity_target = raw["test_commodity"]
        
        print(f"{split}: history years = {sorted(history['year'].unique())}, target = {target_year}")
        
        p3 = pred_median3(history, commodity_target, target_year)
        m3 = compute_route_metrics(p3, commodity_target)
        all_rows.append({"split": split, "experiment": "median3", **m3})
        print(f"  median3: RMSE = {m3['rmse']:.2f}")
        
        p5 = pred_median5(history, commodity_target, target_year)
        m5 = compute_route_metrics(p5, commodity_target)
        all_rows.append({"split": split, "experiment": "median5", **m5})
        print(f"  median5: RMSE = {m5['rmse']:.2f}")
        
        pr5 = pred_route_median5_share(history, commodity_target, target_year)
        mr5 = compute_route_metrics(pr5, commodity_target)
        all_rows.append({"split": split, "experiment": "route_median5_share", **mr5})
        print(f"  route_median5_share: RMSE = {mr5['rmse']:.2f}")
        
        # Simple LGBM residual on median5 base
        t0 = time.time()
        plgb = simple_lgb_residual(history, commodity_target, target_year)
        mlgb = compute_route_metrics(plgb, commodity_target)
        all_rows.append({"split": split, "experiment": "median5_lgb", **mlgb})
        print(f"  median5 + LGBM: RMSE = {mlgb['rmse']:.2f} ({time.time()-t0:.1f}s)")

    detail_df = pd.DataFrame(all_rows)
    detail_df.to_csv(RESULT_ROOT / "method_comparison.csv", index=False)
    
    print("\n" + "=" * 70)
    print("  R2035 FAST – SUMMARY")
    print("=" * 70)
    for exp, grp in detail_df.groupby("experiment"):
        if set(grp["split"]) != set(SPLITS):
            continue
        wrmse = sum(WEIGHTS[s] * grp.loc[grp["split"].eq(s), "rmse"].iloc[0] for s in SPLITS)
        print(f"  {exp:<25} weighted RMSE = {wrmse:.2f}")

if __name__ == "__main__":
    run()
