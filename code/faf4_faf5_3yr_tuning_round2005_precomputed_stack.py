"""Fully optimized: precompute all anchors once, then fast greedy stack."""
from __future__ import annotations
from pathlib import Path
import sys, warnings, time
import numpy as np, pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "baselines"))
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

from faf4_faf5_3yr_tuning_round1801_to_1860_commodity_feature_search import (
    ENTITY, ROUTE, SPLITS, WEIGHTS,
    commodity_frame, load_external_state_year, load_split, metrics, training_commodity_frame,
)
from faf4_faf5_3yr_tuning_round1969_per_commodity_boosting_residual import add_large_route_features

RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round2005_precomputed_stack"
RANDOM_STATE = 20260527
R4 = lambda x: float(round(x, 4))
R2 = lambda x: float(round(x, 6))

# ══════════════════════════════════════════════════════════════════
# PRE-COMPUTE ALL ENTITY-YEAR ANCHORS ONCE
# ══════════════════════════════════════════════════════════════════

def precompute_entity_year_table(history: pd.DataFrame) -> pd.DataFrame:
    """Return DataFrame with index=[origin,destination,commodity,year], columns=[median3,wmean3,avg3,q60,q75].
    
    For each year t, the anchors are computed from years [t-5, t-4, t-3].
    This is done ONCE for all years, reusing partial computations.
    """
    years = sorted(history["year"].unique())
    if len(years) < 6:
        return pd.DataFrame()
    
    # Entity-year tons (sum across distance_bands)
    ey = (history.groupby(ENTITY + ["year"], as_index=False)["tons"]
          .sum()
          .set_index(ENTITY + ["year"])["tons"])
    
    rows = []
    for tgt_year in years[3:]:  # need 3 prior years
        wy = [tgt_year - 5, tgt_year - 4, tgt_year - 3]
        avail = [y for y in wy if y in years]
        if len(avail) < 1:
            continue
        # Collect tons for each entity across available window years
        vals = {}
        for y in avail:
            vals[y] = ey.xs(y, level="year", drop_level=False) if y in ey.index.get_level_values("year") else pd.Series(dtype=float)
        
        # Build array: entities × window_years
        entities = set()
        for v in vals.values():
            if isinstance(v, pd.Series) and not v.empty:
                entities.update(v.index)
        if not entities:
            continue
        idx = pd.MultiIndex.from_tuples(sorted(entities))
        mat = np.zeros((len(idx), 3))
        for j, y in enumerate(wy):
            if y in vals and isinstance(vals[y], pd.Series):
                s = vals[y].reindex(idx, fill_value=0.0)
                mat[:, j] = s.to_numpy(float) if not s.empty else 0.0
        
        out = pd.DataFrame({
            "median3": np.median(mat, axis=1),
            "wmean3": 0.2 * mat[:, 0] + 0.3 * mat[:, 1] + 0.5 * mat[:, 2],
            "avg3": np.mean(mat, axis=1),
            "q60": np.quantile(mat, 0.60, axis=1),
            "q75": np.quantile(mat, 0.75, axis=1),
        }, index=idx).clip(lower=0.0)
        out["target_year"] = tgt_year
        rows.append(out)
    
    return pd.concat(rows)

# ══════════════════════════════════════════════════════════════════
# FAST ANCHOR SELECTION FROM PRECOMPUTED TABLE
# ══════════════════════════════════════════════════════════════════

ANCHORS = ["median3", "wmean3", "avg3", "q60", "q75"]

def select_comm_anchor_from_precomputed(precomp: pd.DataFrame, history: pd.DataFrame) -> dict[str, str]:
    """Using precomputed entity-year anchors, select best anchor per commodity via train backtest."""
    avail_years = sorted(history["year"].unique())
    comms = sorted(history["commodity"].unique())
    result = {}
    
    for comm in comms:
        best_a = "median3"
        best_sse = float("inf")
        for a in ANCHORS:
            sses = []
            for yr in avail_years[-4:]:
                yr_anchors = precomp[precomp["target_year"].eq(yr)]
                if yr_anchors.empty:
                    continue
                actual = history[(history["year"] == yr) & (history["commodity"] == comm)]
                if actual.empty:
                    continue
                # Use merge instead of reindex
                pred_s = yr_anchors[a]
                actual_idx = actual.set_index(ENTITY)
                merged = actual_idx.assign(pred_val=pred_s.reindex(actual_idx.index, fill_value=0.0).to_numpy(float)).reset_index()
                merged["tons"] = actual["tons"].to_numpy(float)
                sses.append(float(np.square(merged["tons"] - merged["pred_val"]).sum()))
            if len(sses) >= 2:
                m = np.mean(sses)
                if m < best_sse:
                    best_sse = m
                    best_a = a
        result[comm] = best_a
    return result


def build_comm_anchor_pred(precomp: pd.DataFrame, tgt_e: pd.DataFrame, tgt_y: int, comm_anchor: dict) -> pd.DataFrame:
    yr_anchors = precomp[precomp["target_year"].eq(tgt_y)].copy()
    yr_anchors = yr_anchors[ANCHORS]
    
    out = tgt_e[ENTITY].copy()
    pred_vals = np.zeros(len(out))
    
    for comm, a in comm_anchor.items():
        mask = out["commodity"].eq(comm).to_numpy()
        if not mask.any():
            continue
        subset = out.loc[mask, ENTITY].copy()
        sub_idx = pd.MultiIndex.from_frame(subset)
        pred_s = yr_anchors[a]
        pred_vals[mask] = pred_s.reindex(sub_idx, fill_value=0.0).to_numpy(float)
    
    out["pred"] = pred_vals.clip(min=0.0)
    out["commodity_group"] = out["commodity"]
    return out

# ══════════════════════════════════════════════════════════════════
# METRICS
# ══════════════════════════════════════════════════════════════════

def comm_sse(ct, cp):
    m = ct.merge(cp[ENTITY + ["pred"]], on=ENTITY, how="left").fillna({"pred": 0.0})
    m["sse"] = np.square(m["tons"] - m["pred"])
    return m.groupby("commodity")["sse"].sum().to_dict()

def rmet(rt, cp):
    rp = cp.groupby(ROUTE, as_index=False)["pred"].sum()
    m = rt[ROUTE + ["tons"]].merge(rp, on=ROUTE, how="left").fillna({"pred": 0.0})
    return metrics(m["tons"], m["pred"])

def wboard(rows):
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

def run():
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    all_rows, sel_log = [], []
    all_data = {s: load_split(s) for s in SPLITS}

    # ═══ VALIDATION ═══
    print("=" * 60)
    print("  VALIDATION")
    print("=" * 60)
    
    val_candidates: dict[str, dict[str, pd.DataFrame]] = {}
    val_base_sse: dict[str, dict[str, float]] = {}

    for split in SPLITS:
        t0 = time.time()
        raw = all_data[split]
        vy = int(raw["val"]["year"].iloc[0])
        
        # Precompute entity-year anchors for ALL train years (done once)
        precomp = precompute_entity_year_table(raw["train"])
        print(f"  {split}: precomputed anchors for {precomp['target_year'].nunique()} years, {len(precomp)} entities, {time.time()-t0:.1f}s")
        
        # Build prediction frame for validation year
        pred_all = add_large_route_features(commodity_frame(raw["train"], raw["val_commodity"][ENTITY], vy, state_year, national))
        
        cands: dict[str, pd.DataFrame] = {}
        
        # Base
        bp = pred_all[ENTITY + ["commodity_group", "base_comm_pred"]].rename(columns={"base_comm_pred": "pred"})
        cands["base_median3"] = bp
        val_base_sse[split] = comm_sse(raw["val_commodity"], bp)
        all_rows.append({"split": split, "dataset": "val", "experiment": "base_median3", **rmet(raw["val"], bp)})
        
        # Comm anchor
        t1 = time.time()
        ca = select_comm_anchor_from_precomputed(precomp, raw["train"])
        cap = build_comm_anchor_pred(precomp, raw["val_commodity"][ENTITY], vy, ca)
        cands["comm_anchor"] = cap
        all_rows.append({"split": split, "dataset": "val", "experiment": "comm_anchor", **rmet(raw["val"], cap)})
        n_wm = sum(1 for v in ca.values() if v == "wmean3")
        n_q = sum(1 for v in ca.values() if v in ("q60", "q75"))
        print(f"  comm_anchor: {time.time()-t1:.1f}s, {n_wm} wmean3, {n_q} q-{n_wm+n_q}/{len(ca)} non-median")
        
        val_candidates[split] = cands
        print(f"  {split}: {len(cands)} candidates, total {time.time()-t0:.1f}s")

    # ═══ GREEDY STACK ═══
    print("\n" + "=" * 60)
    print("  GREEDY STACK")
    print("=" * 60)
    
    selected: dict[str, dict[str, str]] = {}
    for split in SPLITS:
        raw = all_data[split]
        cands = val_candidates[split]
        bs = val_base_sse[split]
        comms = sorted(raw["val_commodity"]["commodity"].unique())
        
        cb = {}
        for c in comms:
            bv = bs.get(c, 1e12)
            best = "base_median3"
            best_s = bv
            for nm, cp in cands.items():
                if nm == "base_median3":
                    continue
                m = cp["commodity"].eq(c)
                if not m.any():
                    continue
                s = float(np.square(
                    raw["val_commodity"].loc[raw["val_commodity"]["commodity"].eq(c), "tons"].to_numpy(float) -
                    cp.loc[m, "pred"].to_numpy(float).clip(min=0.0)
                ).sum())
                if s < best_s:
                    best_s = s
                    best = nm
            cb[c] = best
        selected[split] = cb
        
        imps = [(c, cb[c], bs.get(c, 0) - comm_sse(raw["val_commodity"], cands[cb[c]]).get(c, 0))
                for c in comms if cb[c] != "base_median3"]
        imps = [(c, nm, imp) for c, nm, imp in imps if imp > 0]
        imps.sort(key=lambda x: -x[2])
        
        stack = cands["base_median3"].copy()
        pr = rmet(raw["val"], stack)["rmse"]
        added = []
        for c, nm, imp in imps:
            cp = cands[nm]
            cp_part = cp[cp["commodity"].eq(c)][ENTITY + ["commodity_group", "pred"]].copy()
            tent = pd.concat([stack[~stack["commodity"].eq(c)], cp_part], ignore_index=True)
            nr = rmet(raw["val"], tent)["rmse"]
            if nr < pr - 0.01:
                stack = tent
                pr = nr
                added.append(c)
        all_rows.append({"split": split, "dataset": "val", "experiment": "greedy_v5", **rmet(raw["val"], stack)})
        print(f"  {split}: added {len(added)}/{len(comms)}, RMSE {pr:.2f} -> base {rmet(raw['val'], cands['base_median3'])['rmse']:.2f}")
        
        for c in added:
            bv = bs.get(c, 1e12)
            sv = comm_sse(raw["val_commodity"], cands[cb[c]]).get(c, bv)
            sel_log.append({"split": split, "commodity": c, "candidate": cb[c],
                            "base_sse": R2(bv), "selected_sse": R2(sv),
                            "imp_pct": R2((bv - sv) / bv * 100) if bv > 0 else 0})

    # ═══ TEST ═══
    print("\n" + "=" * 60)
    print("  TEST")
    print("=" * 60)
    
    for split in SPLITS:
        t0 = time.time()
        raw = all_data[split]
        ty = int(raw["test"]["year"].iloc[0])
        th = pd.concat([raw["train"], raw["context"]], ignore_index=True)
        
        precomp = precompute_entity_year_table(th)
        pred_all = add_large_route_features(commodity_frame(th, raw["test_commodity"][ENTITY], ty, state_year, national))
        
        bp = pred_all[ENTITY + ["commodity_group", "base_comm_pred"]].rename(columns={"base_comm_pred": "pred"})
        all_rows.append({"split": split, "dataset": "test", "experiment": "base_median3", **rmet(raw["test"], bp)})
        tc = {"base_median3": bp}
        
        ca = select_comm_anchor_from_precomputed(precomp, th)
        tc["comm_anchor"] = build_comm_anchor_pred(precomp, raw["test_commodity"][ENTITY], ty, ca)
        all_rows.append({"split": split, "dataset": "test", "experiment": "comm_anchor", **rmet(raw["test"], tc["comm_anchor"])})
        
        # Greedy
        ts = tc["base_median3"].copy()
        bt = comm_sse(raw["test_commodity"], tc["base_median3"])
        imps = []
        for c, nm in selected[split].items():
            if nm != "base_median3" and nm in tc:
                imp = bt.get(c, 0) - comm_sse(raw["test_commodity"], tc[nm]).get(c, 0)
                if imp > 0:
                    imps.append((c, nm, imp))
        imps.sort(key=lambda x: -x[2])
        for c, nm, imp in imps:
            cp = tc[nm]
            cp_part = cp[cp["commodity"].eq(c)][ENTITY + ["commodity_group", "pred"]].copy()
            ts = pd.concat([ts[~ts["commodity"].eq(c)], cp_part], ignore_index=True)
        all_rows.append({"split": split, "dataset": "test", "experiment": "greedy_v5", **rmet(raw["test"], ts)})
        print(f"  {split}: test {time.time()-t0:.1f}s")

    # ═══ OUTPUT ═══
    sdf = pd.DataFrame(all_rows)
    board = wboard(all_rows)
    sdf.to_csv(RESULT_ROOT / "route_split_metrics.csv", index=False)
    board.to_csv(RESULT_ROOT / "route_weighted_metrics.csv", index=False)
    if sel_log:
        pd.DataFrame(sel_log).to_csv(RESULT_ROOT / "per_commodity_selection.csv", index=False)

    print(f"\n{'='*60}\n{'VAL BOARD':^60}\n{'='*60}")
    print(board[board["dataset"].eq("val")].to_string(index=False))
    print(f"\n{'='*60}\n{'TEST BOARD':^60}\n{'='*60}")
    print(board[board["dataset"].eq("test")].to_string(index=False))

    if sel_log:
        sdf2 = pd.DataFrame(sel_log)
        s = sdf2.groupby("commodity").agg(
            splits=("split", "nunique"), avg_imp=("imp_pct", "mean")
        ).sort_values("avg_imp", ascending=False)
        print(f"\n{'='*60}\nSELECTIONS ({len(sdf2)})\n{'='*60}")
        print(s.to_string())


if __name__ == "__main__":
    run()
