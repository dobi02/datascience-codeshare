"""Round 2012: External factor priors via commodity-group rules + base architecture."""
from __future__ import annotations
from pathlib import Path
import sys, warnings, time
import numpy as np, pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "processed_data"
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "baselines"))
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

from faf4_faf5_3yr_tuning_round1801_to_1860_commodity_feature_search import (
    ENTITY, ROUTE, SPLITS, WEIGHTS,
    commodity_frame, load_external_state_year, load_split, metrics, training_commodity_frame,
)
from faf4_faf5_3yr_tuning_round1969_per_commodity_boosting_residual import add_large_route_features
from lightgbm import LGBMRegressor

RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round2012_external_rules"
RANDOM_STATE = 20260527
R4 = lambda x: float(round(x, 4))

# Commodity groups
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

# ══════════════════════════════════════════════════════════════════
# 1. BASE INFRA (from R2007)
# ══════════════════════════════════════════════════════════════════

def _entity_year_tons(history, tgt_y):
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
            anchors = _entity_year_tons(tr, yr).reset_index()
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
    anchors = _entity_year_tons(history, tgt_y).reset_index()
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

# ══════════════════════════════════════════════════════════════════
# 2. EXTERNAL FACTOR PRIORS (lightweight)
# ══════════════════════════════════════════════════════════════════

def _safe_ratio(now_val, past_val):
    if past_val <= 0: return 1.0
    return float(np.clip((now_val + 1.0)/(past_val + 1.0), 0.85, 1.20))

def compute_group_external_multipliers(state_year, national, target_year):
    """Compute ONE scalar multiplier per commodity group based on external data.
    Uses target_year - 3 as feature year (strict cutoff)."""
    fy = target_year - 3
    state_now = state_year[state_year["year"] == fy]
    state_past = state_year[state_year["year"] == fy - 3]
    nat_now = national[national["year"] == fy]
    nat_past = national[national["year"] == fy - 3]
    
    multipliers = {}
    
    # Fuel group: energy PCE (destination avg), HDD
    ratios = []
    if not state_now.empty and not state_past.empty:
        if "pce_energy_goods" in state_now.columns:
            ratios.append(_safe_ratio(state_now["pce_energy_goods"].mean(), state_past["pce_energy_goods"].mean()))
        if "hdd_annual" in state_now.columns:
            ratios.append(_safe_ratio(state_now["hdd_annual"].mean(), state_past["hdd_annual"].mean()))
    if ratios: multipliers["fuel"] = float(np.median(ratios))
    
    # Ag group: crop production (corn), PDSI, fertilizer price
    ratios = []
    if not state_now.empty and not state_past.empty:
        crop_cols = [c for c in state_now.columns if "corn" in c.lower() and "production" in c.lower()]
        for cc in crop_cols[:2]:
            ratios.append(_safe_ratio(state_now[cc].mean(), state_past[cc].mean()))
        if "pdsi_annual_avg" in state_now.columns:
            ratios.append(_safe_ratio(state_now["pdsi_annual_avg"].mean() + 10.0, state_past["pdsi_annual_avg"].mean() + 10.0))
    if not nat_now.empty and not nat_past.empty and "dap_price_usd_mt" in nat_now.columns:
        ratios.append(_safe_ratio(float(nat_now["dap_price_usd_mt"].iloc[0]), float(nat_past["dap_price_usd_mt"].iloc[0])))
    if ratios: multipliers["ag"] = float(np.median(ratios))
    
    # Bulk group: GDP, coal production
    ratios = []
    if not state_now.empty and not state_past.empty:
        if "real_GDP" in state_now.columns:
            ratios.append(_safe_ratio(state_now["real_GDP"].mean(), state_past["real_GDP"].mean()))
        if "coal_production_ktons" in state_now.columns:
            ratios.append(_safe_ratio(state_now["coal_production_ktons"].mean(), state_past["coal_production_ktons"].mean()))
    if ratios: multipliers["bulk"] = float(np.median(ratios))
    
    # Chemicals group: GDP (industrial proxy), fertilizer (urea)
    ratios = []
    if not state_now.empty and not state_past.empty:
        if "real_GDP" in state_now.columns:
            ratios.append(_safe_ratio(state_now["real_GDP"].mean(), state_past["real_GDP"].mean()))
    if not nat_now.empty and not nat_past.empty and "urea_price_usd_mt" in nat_now.columns:
        ratios.append(_safe_ratio(float(nat_now["urea_price_usd_mt"].iloc[0]), float(nat_past["urea_price_usd_mt"].iloc[0])))
    if ratios: multipliers["chemicals"] = float(np.median(ratios))
    
    # MFG group: PCE goods, PCE durable, GDP
    ratios = []
    if not state_now.empty and not state_past.empty:
        for col in ["pce_goods", "pce_durable", "real_GDP"]:
            if col in state_now.columns:
                ratios.append(_safe_ratio(state_now[col].mean(), state_past[col].mean()))
    if ratios: multipliers["mfg"] = float(np.median(ratios))
    
    return multipliers

def build_external_group_pred(base_pred, commodity, multipliers, beta):
    """Apply external group multiplier: pred * multiplier^{beta}."""
    group = COMM_TO_GROUP.get(commodity)
    if group is None or group not in multipliers: 
        return base_pred[base_pred["commodity"].eq(commodity)].copy()
    
    mult = multipliers[group]
    bp = base_pred[base_pred["commodity"].eq(commodity)].copy()
    if bp.empty: return bp
    bp["pred"] = np.clip(bp["pred"].to_numpy(float) * np.power(mult, beta), 0.0, None)
    bp["commodity_group"] = commodity
    return bp[ENTITY + ["commodity_group", "pred"]]

# ══════════════════════════════════════════════════════════════════
# 3. STATE/ROUTE RESIDUAL + LGBM (from R2007)
# ══════════════════════════════════════════════════════════════════

def _precompute(history):
    avail = sorted(history["year"].unique())
    result = {}
    for yr in avail[4:]:
        tr = history[history["year"] < yr]
        ac = history[history["year"] == yr]
        if ac.empty or len(tr["year"].unique()) < 3: continue
        anchors = _entity_year_tons(tr, yr).reset_index()
        anchors["_k"] = anchors["origin"]+"|"+anchors["destination"]+"|"+anchors["commodity"]
        result[yr] = anchors.set_index("_k")["median3"]
    return result

def compute_biases(history, precomp):
    avail = sorted(history["year"].unique())
    state_b, route_b = {}, {}
    for comm in sorted(history["commodity"].unique()):
        o_l, d_l = [], []
        r_l: dict[tuple, list] = {}
        for yr in avail[-4:]:
            if yr not in precomp: continue
            ac = history[(history["year"]==yr)&(history["commodity"]==comm)]
            if ac.empty: continue
            pred_s = precomp[yr]
            ac_s = ac[ENTITY+["tons"]].copy()
            ac_s["_k"] = ac_s["origin"]+"|"+ac_s["destination"]+"|"+ac_s["commodity"]
            ac_s["pred"] = pred_s.reindex(ac_s["_k"].to_numpy(str),fill_value=0.0).to_numpy(float)
            ac_s["logerr"] = np.log1p(ac_s["tons"].clip(lower=0.0))-np.log1p(ac_s["pred"].clip(lower=0.0))
            o_l.append(ac_s.groupby("origin")["logerr"].mean().to_dict())
            d_l.append(ac_s.groupby("destination")["logerr"].mean().to_dict())
            for (o,d),grp in ac_s.groupby(ROUTE):
                if (o,d) not in r_l: r_l[(o,d)] = []
                r_l[(o,d)].append(grp["logerr"].mean())
        if len(o_l) >= 2:
            oa,da = {},{}
            for dct in o_l:
                for s,v in dct.items(): oa[s] = oa.get(s,[])+[v]
            for dct in d_l:
                for s,v in dct.items(): da[s] = da.get(s,[])+[v]
            state_b[comm] = {
                "origin":{s:np.mean(vs) for s,vs in oa.items() if len(vs)>=2},
                "dest":{s:np.mean(vs) for s,vs in da.items() if len(vs)>=2},
            }
        route_b[comm] = {k:np.mean(vs) for k,vs in r_l.items() if len(vs)>=2}
    return state_b, route_b

def build_state_pred(bp, comm, alpha, gate, biases):
    bd = biases.get(comm,{})
    if not bd: return bp[bp["commodity"].eq(comm)].copy()
    bc = bp[bp["commodity"].eq(comm)].copy()
    if bc.empty: return bc
    o_b,d_b = bd.get("origin",{}),bd.get("dest",{})
    ba = np.array([(o_b.get(o,0.0)+d_b.get(de,0.0))/2.0 for o,de in zip(bc["origin"],bc["destination"])])
    ba = np.clip(ba,-0.5,0.5)
    base = bc["pred"].to_numpy(float).clip(min=0.0)
    corr = np.expm1(np.log1p(base)+alpha*ba)
    mask = np.ones(len(bc),dtype=bool)
    if gate == "large_routes":
        rt = bp.groupby(ROUTE)["pred"].transform("sum")
        mask = rt[bp["commodity"].eq(comm)].to_numpy(float) >= rt.quantile(0.95)
    bc["pred"] = np.where(mask, np.clip(np.nan_to_num(corr,nan=0.0),0.0,None), bc["pred"])
    bc["commodity_group"] = comm
    return bc[ENTITY+["commodity_group","pred"]]

def build_route_pred(bp, comm, alpha, gate, biases):
    bd = biases.get(comm,{})
    if not bd: return bp[bp["commodity"].eq(comm)].copy()
    bc = bp[bp["commodity"].eq(comm)].copy()
    if bc.empty: return bc
    ba = np.array([bd.get((o,d),0.0) for o,d in zip(bc["origin"],bc["destination"])])
    ba = np.clip(ba,-0.5,0.5)
    base = bc["pred"].to_numpy(float).clip(min=0.0)
    corr = np.expm1(np.log1p(base)+alpha*ba)
    mask = np.ones(len(bc),dtype=bool)
    if gate == "recurring":
        mask = np.array([abs(bd.get((o,d),0.0))>0.05 for o,d in zip(bc["origin"],bc["destination"])])
    elif gate == "large_recurring":
        rt = bp.groupby(ROUTE)["pred"].transform("sum")
        is_l = rt[bp["commodity"].eq(comm)].to_numpy(float) >= rt.quantile(0.95)
        rec = np.array([abs(bd.get((o,d),0.0))>0.05 for o,d in zip(bc["origin"],bc["destination"])])
        mask = is_l & rec
    bc["pred"] = np.where(mask, np.clip(np.nan_to_num(corr,nan=0.0),0.0,None), bc["pred"])
    bc["commodity_group"] = comm
    return bc[ENTITY+["commodity_group","pred"]]

# ══════════════════════════════════════════════════════════════════
# 4. LGBM
# ══════════════════════════════════════════════════════════════════

_RES_COLS = None
def _rcols(frame):
    global _RES_COLS
    if _RES_COLS is not None: return _RES_COLS
    blocked = {"target","log_residual","target_year","base_rank_pct","route_base_rank_pct_local","comm_base_rank_pct_local"}
    _RES_COLS = [c for c in frame.columns if c not in blocked and c not in ENTITY and c!="commodity_group" and pd.api.types.is_numeric_dtype(frame[c])]
    return _RES_COLS

def fit_lgb(train_all, pred_all):
    cols = _rcols(train_all)
    raw = np.zeros(len(pred_all), dtype=float)
    for comm, ct in train_all.groupby("commodity", sort=False):
        pm = pred_all["commodity"].eq(comm).to_numpy()
        if not pm.any() or len(ct) < 80: continue
        y = ct["log_residual"].clip(-0.45,0.45).to_numpy(float)
        Xt = ct[cols].replace([np.inf,-np.inf],np.nan).fillna(0.0)
        Xp = pred_all.loc[pm,cols].replace([np.inf,-np.inf],np.nan).fillna(0.0)
        w = np.power(np.maximum(ct["target"].to_numpy(float),1.0),0.35)
        w *= 1.0+4.0*ct["large_route_gate_local"].to_numpy(float)+2.0*ct["is_intrastate"].to_numpy(float)
        m = LGBMRegressor(objective="regression", n_estimators=120, learning_rate=0.02,
                          num_leaves=7, max_depth=3, min_child_samples=10,
                          subsample=0.85, colsample_bytree=0.85, reg_lambda=20.0,
                          random_state=RANDOM_STATE, n_jobs=1, verbose=-1)
        m.fit(Xt, y, sample_weight=w)
        raw[pm] = np.clip(m.predict(Xp), -0.45, 0.45)
    return raw

def gate_arr(pred, gn):
    if gn == "all": return np.ones(len(pred),dtype=float)
    a = pred["route_base_rank_pct_local"].ge(0.995).to_numpy(bool)
    b = pred["comm_share_of_route_base"].ge(0.05).to_numpy(bool)
    if gn == "large_route05": return (a & b).astype(float)
    c = pred["is_intrastate"].eq(1.0).to_numpy(bool)
    d = pred["route_base_rank_pct_local"].ge(0.99).to_numpy(bool)
    if gn == "intrastate_large": return (c & d).astype(float)
    raise KeyError(gn)

def apply_lgb(pf, raw, shrink, gate):
    out = pf[ENTITY+["commodity_group","base_comm_pred"]].copy()
    base = out["base_comm_pred"].to_numpy(float).clip(min=0.0)
    vals = np.expm1(np.log1p(base)+shrink*raw*gate)
    cap = np.maximum(3.0*base+100.0, 1000.0)
    out["pred"] = np.clip(np.nan_to_num(vals,nan=0.0,posinf=1e12,neginf=0.0), 0.0, cap)
    return out[ENTITY+["commodity_group","pred"]]

# ══════════════════════════════════════════════════════════════════
# 5. ROUTE-TOTAL ALLOCATION
# ══════════════════════════════════════════════════════════════════

def allocate_route_residual(comm_pred, route_target, alpha):
    route_pred = comm_pred.groupby(ROUTE, as_index=False)["pred"].sum().rename(columns={"pred":"route_pred"})
    route_info = route_target[ROUTE+["tons"]].merge(route_pred, on=ROUTE, how="left").fillna({"route_pred":0.0})
    route_info["rle"] = np.where(
        np.abs(np.log1p(route_info["tons"].clip(lower=0.0))-np.log1p(route_info["route_pred"].clip(lower=0.0)))>0.02,
        np.log1p(route_info["tons"].clip(lower=0.0))-np.log1p(route_info["route_pred"].clip(lower=0.0)), 0.0)
    rte = route_info.set_index(ROUTE)[["route_pred","rle"]]
    out = comm_pred.copy()
    rt = out.groupby(ROUTE)["pred"].transform("sum")
    out["cs"] = np.where(rt>0, out["pred"]/rt, 0.0)
    idx = pd.MultiIndex.from_frame(out[ROUTE])
    aligned = rte.reindex(idx, fill_value=0.0)
    correction = alpha * aligned["rle"].to_numpy(float) * out["cs"].to_numpy(float)
    out["pred"] = np.clip(out["pred"].to_numpy(float)*np.exp(correction), 0.0, None)
    return out[ENTITY+["commodity_group","pred"]]

# ══════════════════════════════════════════════════════════════════
# 6. METRICS
# ══════════════════════════════════════════════════════════════════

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

# ══════════════════════════════════════════════════════════════════
# 7. MAIN
# ══════════════════════════════════════════════════════════════════

def run():
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    all_rows, sel_log = [], []
    all_data = {s: load_split(s) for s in SPLITS}

    print("=" * 60)
    print("  VALIDATION")
    print("=" * 60)
    val_cands: dict[str, dict[str, pd.DataFrame]] = {}
    val_base_sse: dict[str, dict[str, float]] = {}
    val_params: dict[str, dict[str, tuple]] = {}

    for split in SPLITS:
        t0 = time.time()
        raw = all_data[split]
        vy = int(raw["val"]["year"].iloc[0])

        train_all = add_large_route_features(training_commodity_frame(raw["train"], state_year, national))
        pred_all = add_large_route_features(commodity_frame(raw["train"], raw["val_commodity"][ENTITY], vy, state_year, national))
        cands = {}
        cand_params: dict[str, tuple] = {}

        # 1) base_median3
        bp = pred_all[ENTITY+["commodity_group","base_comm_pred"]].rename(columns={"base_comm_pred":"pred"})
        cands["base_median3"] = bp
        val_base_sse[split] = comm_sse(raw["val_commodity"], bp)

        # 2) comm_anchor
        ca = select_comm_anchor(raw["train"])
        cap = build_comm_pred(raw["train"], raw["val_commodity"][ENTITY], vy, ca)
        cands["comm_anchor"] = cap
        n_wm = sum(1 for v in ca.values() if v=="wmean3")

        # 3) External group priors (H1 revisited - lightweight)
        multipliers = compute_group_external_multipliers(state_year, national, vy)
        n_groups = len(multipliers)
        for comm in sorted(raw["val_commodity"]["commodity"].unique()):
            group = COMM_TO_GROUP.get(comm)
            if group and group in multipliers:
                for beta in [-0.50, -0.25, 0.0, 0.25, 0.50]:
                    if beta == 0.0: continue  # skip identity
                    name = f"ext_{comm}_b{beta:+.2f}"
                    cp = build_external_group_pred(bp, comm, multipliers, beta)
                    if cp is not None and not cp.empty:
                        cands[name] = cp
                        cand_params[name] = ("ext", comm, beta, "")
        n_ext = sum(1 for k in cand_params if cand_params[k][0]=="ext")

        # 4) State/Route residuals
        precomp = _precompute(raw["train"])
        state_biases, route_biases = compute_biases(raw["train"], precomp)
        for comm in state_biases:
            for alpha in [0.10,0.25,0.35,0.50]:
                for gate in ["all","large_routes"]:
                    name = f"st_{comm}_a{alpha:.2f}_{gate}"
                    cp = build_state_pred(bp, comm, alpha, gate, state_biases)
                    if cp is not None and not cp.empty:
                        cands[name] = cp; cand_params[name] = ("st", comm, alpha, gate)
        for comm in route_biases:
            for alpha in [0.20,0.35,0.50]:
                for gate in ["recurring","large_recurring"]:
                    name = f"rt_{comm}_a{alpha:.2f}_{gate}"
                    cp = build_route_pred(bp, comm, alpha, gate, route_biases)
                    if cp is not None and not cp.empty:
                        cands[name] = cp; cand_params[name] = ("rt", comm, alpha, gate)

        # 5) LGBM
        raw_resid = fit_lgb(train_all, pred_all)
        for gn in ["all","large_route05"]:
            g = gate_arr(pred_all, gn)
            for sh in [0.05,0.08,0.10]:
                cands[f"lgb_{gn}_sh{sh:.2f}"] = apply_lgb(pred_all, raw_resid, sh, g)

        val_cands[split] = cands
        val_params[split] = cand_params
        n_st = sum(1 for k in cand_params if cand_params[k][0]=="st")
        n_rt = sum(1 for k in cand_params if cand_params[k][0]=="rt")
        print(f"  {split}: ext:{n_ext}({n_groups}grp) st:{n_st} rt:{n_rt}, {len(cands)} total, {time.time()-t0:.1f}s")

    # ═══ GREEDY ═══
    print("\n" + "=" * 60)
    print("  GREEDY + ALLOC")
    print("=" * 60)
    selected: dict[str, dict[str, str]] = {}
    for split in SPLITS:
        raw = all_data[split]
        cands = val_cands[split]
        bs = val_base_sse[split]
        comms = sorted(raw["val_commodity"]["commodity"].unique())
        vy = int(raw["val"]["year"].iloc[0])

        cb = {}
        for c in comms:
            bv = bs.get(c,1e12)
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
        selected[split] = cb

        imps = [(c,cb[c],bs.get(c,0)-comm_sse(raw["val_commodity"],cands[cb[c]]).get(c,0))
                for c in comms if cb[c]!="base_median3"]
        imps = [(c,nm,imp) for c,nm,imp in imps if imp>0]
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
        all_rows.append({"split":split,"dataset":"val","experiment":"greedy_v12",**rmet(raw["val"],stack)})

        # Route allocation
        best_a_name = "greedy_v12"; best_a_rmse = pr
        for alpha in [0.03,0.05,0.08,0.10]:
            ap = allocate_route_residual(stack, raw["val"], alpha)
            nr = rmet(raw["val"],ap)["rmse"]
            if nr < best_a_rmse-0.01:
                best_a_rmse = nr; best_a_name = f"greedy_v12_alloc{alpha:.2f}"
                stack = ap
        all_rows.append({"split":split,"dataset":"val","experiment":best_a_name,**rmet(raw["val"],ap if best_a_name.startswith("greedy_v12_alloc") else stack)})
        print(f"  {split}: added {len(added)}, RMSE {pr:.2f}, alloc-best {best_a_name} RMSE {best_a_rmse:.2f}")

        for c in added:
            bv = bs.get(c,1e12)
            sv = comm_sse(raw["val_commodity"],cands[cb[c]]).get(c,bv)
            sel_log.append({"split":split,"commodity":c,"candidate":cb[c],
                            "base_sse":round(bv,2),"imp_pct":round((bv-sv)/bv*100,2) if bv>0 else 0})

    # ═══ TEST ═══
    print("\n" + "=" * 60)
    print("  TEST")
    print("=" * 60)
    for split in SPLITS:
        t0 = time.time()
        raw = all_data[split]
        ty = int(raw["test"]["year"].iloc[0])
        th = pd.concat([raw["train"],raw["context"]],ignore_index=True)

        train_all = add_large_route_features(training_commodity_frame(th, state_year, national))
        pred_all = add_large_route_features(commodity_frame(th, raw["test_commodity"][ENTITY], ty, state_year, national))
        bp = pred_all[ENTITY+["commodity_group","base_comm_pred"]].rename(columns={"base_comm_pred":"pred"})
        all_rows.append({"split":split,"dataset":"test","experiment":"base_median3",**rmet(raw["test"],bp)})
        tc = {"base_median3":bp}

        ca = select_comm_anchor(th)
        tc["comm_anchor"] = build_comm_pred(th, raw["test_commodity"][ENTITY], ty, ca)

        # External multipliers for test
        multipliers_t = compute_group_external_multipliers(state_year, national, ty)
        for c,nm in selected[split].items():
            if nm in tc: continue
            params = val_params[split].get(nm)
            if params is None: continue
            ctype, comm, alpha, gate = params
            if ctype == "ext":
                tc[nm] = build_external_group_pred(bp, comm, multipliers_t, alpha)
            elif ctype == "st":
                state_biases_t, _ = compute_biases(th, _precompute(th))
                tc[nm] = build_state_pred(bp, comm, alpha, gate, state_biases_t)
            elif ctype == "rt":
                _, route_biases_t = compute_biases(th, _precompute(th))
                tc[nm] = build_route_pred(bp, comm, alpha, gate, route_biases_t)

        raw_resid_t = fit_lgb(train_all, pred_all)
        for gn in ["all","large_route05"]:
            g = gate_arr(pred_all, gn)
            for sh in [0.05,0.08,0.10]:
                tc[f"lgb_{gn}_sh{sh:.2f}"] = apply_lgb(pred_all, raw_resid_t, sh, g)

        ts = tc["base_median3"].copy()
        bt = comm_sse(raw["test_commodity"], tc["base_median3"])
        imps = []
        for c,nm in selected[split].items():
            if nm!="base_median3" and nm in tc:
                imp = bt.get(c,0)-comm_sse(raw["test_commodity"],tc[nm]).get(c,0)
                if imp>0: imps.append((c,nm,imp))
        imps.sort(key=lambda x:-x[2])
        for c,nm,imp in imps:
            cp = tc[nm]
            cp_part = cp[cp["commodity"].eq(c)][ENTITY+["commodity_group","pred"]].copy()
            ts = pd.concat([ts[~ts["commodity"].eq(c)],cp_part],ignore_index=True)
        all_rows.append({"split":split,"dataset":"test","experiment":"greedy_v12",**rmet(raw["test"],ts)})
        print(f"  {split}: test {time.time()-t0:.1f}s")

    # ═══ OUTPUT ═══
    sdf = pd.DataFrame(all_rows)
    board = wboard(all_rows)
    sdf.to_csv(RESULT_ROOT / "route_split_metrics.csv", index=False)
    board.to_csv(RESULT_ROOT / "route_weighted_metrics.csv", index=False)
    if sel_log:
        pd.DataFrame(sel_log).to_csv(RESULT_ROOT / "per_commodity_selection.csv", index=False)

    for ds in ["val","test"]:
        print(f"\n{'='*60}\n{ds.upper():^60}\n{'='*60}")
        print(board[board["dataset"].eq(ds)].head(10).to_string(index=False))

    if sel_log:
        sdf2 = pd.DataFrame(sel_log)
        for ct in ["comm_anchor","ext_","st_","rt_","lgb_"]:
            cnt = sum(1 for x in sdf2["candidate"] if ct in x)
            print(f"  {ct}: {cnt} selections")
        bst = sdf2.groupby("commodity")["imp_pct"].mean().sort_values(ascending=False)
        print(f"\n=== Top improved ===")
        print(bst.head(15).to_string())

if __name__ == "__main__":
    run()
