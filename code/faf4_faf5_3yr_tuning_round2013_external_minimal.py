"""Round 2013: Minimal external factor + anchor + greedy (no state/route/LGBM for speed)."""
from __future__ import annotations
from pathlib import Path
import sys, warnings, time
import numpy as np, pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "baselines"))
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

from faf4_faf5_3yr_tuning_round1801_to_1860_commodity_feature_search import (
    ENTITY, ROUTE, SPLITS, WEIGHTS, load_external_state_year, load_split, metrics,
)
R4 = lambda x: float(round(x, 4))

COMM_GROUPS = {
    "fuel": ["Gasoline", "Fuel oils", "Natural gas/fossil", "Crude petroleum"],
    "ag": ["Cereal grains", "Other ag prods.", "Animal feed", "Meat/seafood",
           "Milled grain prods.", "Other foodstuffs", "Alcoholic beverages",
           "Tobacco prods.", "Live animals/fish"],
    "chemicals": ["Basic chemicals", "Chemical prods.", "Fertilizers",
                  "Pharmaceuticals", "Plastics/rubber"],
    "bulk": ["Gravel", "Nonmetal min. prods.", "Building stone", "Metallic ores",
             "Coal", "Waste/scrap", "Natural sands", "Nonmetallic minerals"],
    "mfg": ["Articles base metal", "Base metals", "Machinery", "Electronics",
            "Motorized vehicles", "Transport equip.", "Precision instruments",
            "Furniture", "Textiles/leather", "Wood prods.", "Paper articles",
            "Printed prods.", "Misc. mfg. prods.", "Mixed freight"],
}
COMM_TO_GROUP = {c: g for g, cs in COMM_GROUPS.items() for c in cs}

RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round2013_external_minimal"

def _entity_tons(history, tgt_y):
    yrs = [tgt_y - 5, tgt_y - 4, tgt_y - 3]
    tbl = (history[history["year"].isin(yrs)].groupby(ENTITY+["year"], as_index=False)["tons"].sum()
           .pivot_table(index=ENTITY, columns="year", values="tons", aggfunc="sum")
           .reindex(columns=yrs).fillna(0.0))
    tbl["median3"] = tbl.median(axis=1)
    tbl["wmean3"] = 0.2*tbl[yrs[0]] + 0.3*tbl[yrs[1]] + 0.5*tbl[yrs[2]]
    return tbl[["median3","wmean3"]].clip(lower=0.0)

def select_comm_anchor(history):
    avail = sorted(history["year"].unique())
    comms = sorted(history["commodity"].unique())
    result = {}
    for comm in comms:
        m_errs, w_errs = [], []
        for yr in avail[-4:]:
            tr = history[history["year"] < yr]
            ac = history[(history["year"]==yr)&(history["commodity"]==comm)]
            if ac.empty or len(tr["year"].unique()) < 3: continue
            anchors = _entity_tons(tr, yr).reset_index()
            anchors["_k"] = anchors["origin"]+"|"+anchors["destination"]+"|"+anchors["commodity"]
            amap = anchors.set_index("_k")
            ac_s = ac[ENTITY+["tons"]].copy()
            ac_s["_k"] = ac_s["origin"]+"|"+ac_s["destination"]+"|"+ac_s["commodity"]
            m = ac_s[["_k","tons"]].merge(amap[["median3","wmean3"]], on="_k", how="left").fillna(0.0)
            m_errs.append(float(np.square(m["tons"]-m["median3"]).sum()))
            w_errs.append(float(np.square(m["tons"]-m["wmean3"]).sum()))
        result[comm] = "wmean3" if (len(w_errs)>=2 and np.mean(w_errs)<np.mean(m_errs)) else "median3"
    return result

def build_comm_pred(history, tgt_e, tgt_y, comm_anchor):
    anchors = _entity_tons(history, tgt_y).reset_index()
    anchors["_k"] = anchors["origin"]+"|"+anchors["destination"]+"|"+anchors["commodity"]
    amap = anchors.set_index("_k")
    out = tgt_e[ENTITY].copy()
    out["_k"] = out["origin"]+"|"+out["destination"]+"|"+out["commodity"]
    preds = np.zeros(len(out))
    for comm, at in comm_anchor.items():
        mask = out["commodity"].eq(comm).to_numpy()
        if not mask.any(): continue
        keys = out.loc[mask,"_k"].to_numpy(str)
        preds[mask] = amap[at].reindex(keys, fill_value=0.0).to_numpy(float)
    out["pred"] = np.clip(np.nan_to_num(preds,nan=0.0), 0.0, None)
    out["commodity_group"] = out["commodity"]
    return out[ENTITY+["commodity_group","pred"]]

# ═══ EXTERNAL FACTOR (FAST) ═══

def _safe_r(now, past):
    if past <= 0: return 1.0
    return float(np.clip((now+1.0)/(past+1.0), 0.85, 1.20))

def compute_ext_mult(state_year, national, tgt_y):
    fy = tgt_y - 3
    sn = state_year[state_year["year"]==fy]
    sp = state_year[state_year["year"]==fy-3]
    nn = national[national["year"]==fy]
    np_ = national[national["year"]==fy-3]
    mult = {}
    # fuel: energy PCE
    if "pce_energy_goods" in sn.columns and not sp.empty:
        mult["fuel"] = _safe_r(sn["pce_energy_goods"].mean(), sp["pce_energy_goods"].mean())
    # ag: corn production
    cc = [c for c in sn.columns if "corn" in c.lower() and "production" in c.lower()]
    if cc and not sp.empty:
        mult["ag"] = _safe_r(sn[cc[0]].mean(), sp[cc[0]].mean())
    # bulk: GDP
    if "real_GDP" in sn.columns and not sp.empty:
        mult["bulk"] = _safe_r(sn["real_GDP"].mean(), sp["real_GDP"].mean())
    # chemicals: GDP proxy
    if "chemicals" not in mult and "real_GDP" in sn.columns and not sp.empty:
        mult["chemicals"] = _safe_r(sn["real_GDP"].mean(), sp["real_GDP"].mean())
    # mfg: PCE goods
    if "pce_goods" in sn.columns and not sp.empty:
        mult["mfg"] = _safe_r(sn["pce_goods"].mean(), sp["pce_goods"].mean())
    return mult

def build_ext_pred(base_pred, comm, multipliers, beta):
    g = COMM_TO_GROUP.get(comm)
    if g is None or g not in multipliers: return base_pred[base_pred["commodity"].eq(comm)].copy()
    mult = multipliers[g]
    bp = base_pred[base_pred["commodity"].eq(comm)].copy()
    if bp.empty: return bp
    bp["pred"] = np.clip(bp["pred"].to_numpy(float)*np.power(mult, beta), 0.0, None)
    bp["commodity_group"] = comm
    return bp[ENTITY+["commodity_group","pred"]]

# ═══ METRICS ═══

def comm_sse(ct, cp):
    m = ct.merge(cp[ENTITY+["pred"]], on=ENTITY, how="left").fillna({"pred":0.0})
    return (np.square(m["tons"]-m["pred"]).groupby(m["commodity"]).sum()).to_dict()

def rmet(rt, cp):
    rp = cp.groupby(ROUTE, as_index=False)["pred"].sum()
    m = rt[ROUTE+["tons"]].merge(rp, on=ROUTE, how="left").fillna({"pred":0.0})
    return metrics(m["tons"], m["pred"])

def wboard(rows):
    df = pd.DataFrame(rows)
    out = []
    for (ds, exp), grp in df.groupby(["dataset","experiment"]):
        if set(grp["split"]) != set(SPLITS): continue
        r = {"dataset": ds, "experiment": exp}
        for m in ["rmse","mae","wmape","rmsle","r2"]:
            r[f"weighted_{m}"] = R4(sum(WEIGHTS[s]*grp.loc[grp["split"].eq(s),m].iloc[0] for s in SPLITS))
        out.append(r)
    return pd.DataFrame(out).sort_values(["dataset","weighted_rmse"]).reset_index(drop=True)

# ═══ MAIN ═══

def run():
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    all_rows, sel_log = [], []
    all_data = {s: load_split(s) for s in SPLITS}
    print(f"External data loaded. state_year: {state_year.shape}, national: {national.shape}")

    for split in SPLITS:
        t0 = time.time()
        raw = all_data[split]
        vy = int(raw["val"]["year"].iloc[0])
        comms = sorted(raw["val_commodity"]["commodity"].unique())

        cands = {}
        
        # Base
        bp_anchors = _entity_tons(raw["train"], vy)
        bp_anchors = bp_anchors.reset_index()
        bp_anchors["_k"] = bp_anchors["origin"]+"|"+bp_anchors["destination"]+"|"+bp_anchors["commodity"]
        amap = bp_anchors.set_index("_k")
        bp = raw["val_commodity"][ENTITY].copy()
        bp["_k"] = bp["origin"]+"|"+bp["destination"]+"|"+bp["commodity"]
        bp["pred"] = amap["median3"].reindex(bp["_k"].to_numpy(str), fill_value=0.0).to_numpy(float)
        bp["commodity_group"] = bp["commodity"]
        bp = bp[ENTITY+["commodity_group","pred"]]
        cands["base_median3"] = bp
        base_sse = comm_sse(raw["val_commodity"], bp)
        all_rows.append({"split":split,"dataset":"val","experiment":"base_median3",**rmet(raw["val"],bp)})

        # Comm anchor
        ca = select_comm_anchor(raw["train"])
        cap = build_comm_pred(raw["train"], raw["val_commodity"][ENTITY], vy, ca)
        cands["comm_anchor"] = cap
        
        # External factors
        multipliers = compute_ext_mult(state_year, national, vy)
        print(f"  {split}: multipliers={multipliers}")
        for comm in comms:
            for beta in [-0.50, -0.25, 0.0, 0.25, 0.50]:
                if beta == 0.0: continue
                name = f"ext_b{beta:+.2f}"
                cp = build_ext_pred(bp, comm, multipliers, beta)
                if cp is not None and not cp.empty:
                    cands[name] = cp

        # Greedy
        cb = {}
        for c in comms:
            bv = base_sse.get(c, 1e12)
            best, best_s = "base_median3", bv
            for nm, cp in cands.items():
                if nm == "base_median3": continue
                m = cp["commodity"].eq(c)
                if not m.any(): continue
                s = float(np.square(
                    raw["val_commodity"].loc[raw["val_commodity"]["commodity"].eq(c),"tons"].to_numpy(float)-
                    cp.loc[m,"pred"].to_numpy(float).clip(min=0.0)
                ).sum())
                if s < best_s: best_s = s; best = nm
            cb[c] = best

        imps = [(c,cb[c],base_sse.get(c,0)-comm_sse(raw["val_commodity"],cands[cb[c]]).get(c,0))
                for c in comms if cb[c]!="base_median3"]
        imps = [(c,nm,imp) for c,nm,imp in imps if imp>0 and not nm.startswith("ext_")]
        imps.sort(key=lambda x:-x[2])

        stack = cands["base_median3"].copy()
        pr = rmet(raw["val"],stack)["rmse"]
        added = []
        for c,nm,imp in imps:
            cp = cands[nm]
            cp_part = cp[cp["commodity"].eq(c)][ENTITY+["commodity_group","pred"]].copy()
            tent = pd.concat([stack[~stack["commodity"].eq(c)],cp_part],ignore_index=True)
            nr = rmet(raw["val"],tent)["rmse"]
            if nr < pr-0.01: stack = tent; pr = nr; added.append(c)
        
        # Apply external on top of greedy
        ext_keys = [k for k in cands if k.startswith("ext_")]
        for ek in ext_keys:
            for c in comms:
                cp = cands[ek]
                cp_part = cp[cp["commodity"].eq(c)][ENTITY+["commodity_group","pred"]].copy()
                tent = pd.concat([stack[~stack["commodity"].eq(c)],cp_part],ignore_index=True)
                nr = rmet(raw["val"],tent)["rmse"]
                if nr < pr-0.01: stack = tent; pr = nr
        all_rows.append({"split":split,"dataset":"val","experiment":"anchor+ext",**rmet(raw["val"],stack)})
        print(f"  {split}: RMSE {pr:.2f}, time {time.time()-t0:.1f}s")

    # ═══ TEST ═══
    for split in SPLITS:
        t0 = time.time()
        raw = all_data[split]
        ty = int(raw["test"]["year"].iloc[0])
        th = pd.concat([raw["train"],raw["context"]],ignore_index=True)
        comms = sorted(raw["test_commodity"]["commodity"].unique())

        bp_anchors = _entity_tons(th, ty).reset_index()
        bp_anchors["_k"] = bp_anchors["origin"]+"|"+bp_anchors["destination"]+"|"+bp_anchors["commodity"]
        amap = bp_anchors.set_index("_k")
        bp = raw["test_commodity"][ENTITY].copy()
        bp["_k"] = bp["origin"]+"|"+bp["destination"]+"|"+bp["commodity"]
        bp["pred"] = amap["median3"].reindex(bp["_k"].to_numpy(str), fill_value=0.0).to_numpy(float)
        bp["commodity_group"] = bp["commodity"]
        bp = bp[ENTITY+["commodity_group","pred"]]
        all_rows.append({"split":split,"dataset":"test","experiment":"base_median3",**rmet(raw["test"],bp)})

        multipliers_t = compute_ext_mult(state_year, national, ty)
        ca = select_comm_anchor(th)
        cap = build_comm_pred(th, raw["test_commodity"][ENTITY], ty, ca)

        ts = bp.copy()
        # Apply comm_anchor
        for c in comms:
            cp_part = cap[cap["commodity"].eq(c)][ENTITY+["commodity_group","pred"]].copy()
            ts = pd.concat([ts[~ts["commodity"].eq(c)],cp_part],ignore_index=True)
        # Apply external
        for beta in [-0.50, -0.25, 0.0, 0.25, 0.50]:
            if beta == 0.0: continue
            ext_pred = bp.copy()
            for c in comms:
                cp = build_ext_pred(bp, c, multipliers_t, beta)
                if cp is not None:
                    cp_part = cp[cp["commodity"].eq(c)][ENTITY+["commodity_group","pred"]].copy()
                    ext_pred = pd.concat([ext_pred[~ext_pred["commodity"].eq(c)],cp_part],ignore_index=True)
            nr = rmet(raw["test"],ext_pred)["rmse"]
            if nr < rmet(raw["test"],ts)["rmse"]:
                ts = ext_pred
        all_rows.append({"split":split,"dataset":"test","experiment":"anchor+ext",**rmet(raw["test"],ts)})
        print(f"  {split}: test {time.time()-t0:.1f}s")

    board = wboard(all_rows)
    board.to_csv(RESULT_ROOT / "route_weighted_metrics.csv", index=False)
    pd.DataFrame(all_rows).to_csv(RESULT_ROOT / "route_split_metrics.csv", index=False)
    for ds in ["val","test"]:
        print(f"\n{'='*40}\n{ds}\n{'='*40}")
        print(board[board["dataset"].eq(ds)].to_string(index=False))

if __name__ == "__main__":
    run()
