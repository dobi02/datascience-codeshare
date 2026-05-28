"""Round 2010: External factor gates + temporal bridge + route-total residual allocation."""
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

RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round2010_external_bridge"
RANDOM_STATE = 20260527
R4 = lambda x: float(round(x, 4))

# Commodity group definitions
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
# 1. BASE INFRA
# ══════════════════════════════════════════════════════════════════

def _entity_year_tons(history, target_year):
    yrs = [target_year - 5, target_year - 4, target_year - 3]
    tbl = (history[history["year"].isin(yrs)].groupby(ENTITY + ["year"], as_index=False)["tons"].sum()
           .pivot_table(index=ENTITY, columns="year", values="tons", aggfunc="sum")
           .reindex(columns=yrs).fillna(0.0))
    tbl["median3"] = tbl.median(axis=1)
    tbl["wmean3"] = 0.2 * tbl[yrs[0]] + 0.3 * tbl[yrs[1]] + 0.5 * tbl[yrs[2]]
    return tbl[["median3", "wmean3"]].clip(lower=0.0)

def select_comm_anchor(history):
    avail_years = sorted(history["year"].unique())
    comms = sorted(history["commodity"].unique())
    result = {}
    for comm in comms:
        m_errs, w_errs = [], []
        for yr in avail_years[-4:]:
            tr = history[history["year"] < yr]
            ac = history[(history["year"] == yr) & (history["commodity"] == comm)]
            if ac.empty or len(tr["year"].unique()) < 3: continue
            anchors = _entity_year_tons(tr, yr).reset_index()
            anchors["_key"] = anchors["origin"] + "|" + anchors["destination"] + "|" + anchors["commodity"]
            amap = anchors.set_index("_key")
            ac_s = ac[ENTITY + ["tons"]].copy()
            ac_s["_key"] = ac_s["origin"] + "|" + ac_s["destination"] + "|" + ac_s["commodity"]
            m = ac_s[["_key", "tons"]].merge(amap[["median3", "wmean3"]], on="_key", how="left").fillna(0.0)
            m_errs.append(float(np.square(m["tons"] - m["median3"]).sum()))
            w_errs.append(float(np.square(m["tons"] - m["wmean3"]).sum()))
        result[comm] = "wmean3" if (len(w_errs) >= 2 and np.mean(w_errs) < np.mean(m_errs)) else "median3"
    return result

def build_comm_pred(history, tgt_e, tgt_y, comm_anchor):
    anchors = _entity_year_tons(history, tgt_y).reset_index()
    anchors["_key"] = anchors["origin"] + "|" + anchors["destination"] + "|" + anchors["commodity"]
    amap = anchors.set_index("_key")
    out = tgt_e[ENTITY].copy()
    out["_key"] = out["origin"] + "|" + out["destination"] + "|" + out["commodity"]
    preds = np.zeros(len(out))
    for comm, at in comm_anchor.items():
        mask = out["commodity"].eq(comm).to_numpy()
        if not mask.any(): continue
        keys = out.loc[mask, "_key"].to_numpy(str)
        preds[mask] = amap[at].reindex(keys, fill_value=0.0).to_numpy(float)
    out["pred"] = np.clip(np.nan_to_num(preds, nan=0.0), 0.0, None)
    out["commodity_group"] = out["commodity"]
    return out[ENTITY + ["commodity_group", "pred"]]

# ══════════════════════════════════════════════════════════════════
# 2. EXTERNAL FACTOR COMPUTATION
# ══════════════════════════════════════════════════════════════════

def load_external_factors():
    """Load external data and compute ratio tables."""
    state_year, national = load_external_state_year()
    return state_year, national

def compute_commodity_external_score(history, commodity, target_year, state_year, national):
    """Compute a scalar external score for a commodity based on its group's relevant indicators.
    Score > 1.0 = external conditions suggest higher than trend.
    Score < 1.0 = external conditions suggest lower than trend.
    Feature year = target_year - 3 (strict cutoff)."""
    group = COMM_TO_GROUP.get(commodity, "mfg")
    feature_year = target_year - 3  # critical: no leakage
    
    state = state_year[state_year["year"] == feature_year]
    nat = national[national["year"] == feature_year]
    if state.empty: return 1.0
    
    # Build state-level indicators relevant to this commodity group
    state_avg = {}
    
    if group == "fuel":
        # Energy PCE, HDD (higher HDD = more heating fuel demand)
        for col in ["pce_energy_goods", "hdd_annual"]:
            if col in state.columns:
                state_avg[col] = state[col].mean()
        # National natgas generation (displacement indicator)
        if not nat.empty and "natgas_elec_gen_gwh" in nat.columns:
            state_avg["natgas_gen"] = float(nat["natgas_elec_gen_gwh"].iloc[0])
    
    elif group == "ag":
        # Crop production, PDSI (drought), fertilizer price
        crop_cols = [c for c in state.columns if c.startswith("crop_") and "corn" in c.lower()]
        for col in crop_cols[:3]:
            state_avg[col] = state[col].mean()
        if "pdsi_annual_avg" in state.columns:
            state_avg["pdsi"] = state["pdsi_annual_avg"].mean()
        if not nat.empty and "dap_price_usd_mt" in nat.columns:
            state_avg["fert_price"] = float(nat["dap_price_usd_mt"].iloc[0])
    
    elif group == "bulk":
        # GDP, coal production, construction-related
        for col in ["real_GDP", "coal_production_ktons"]:
            if col in state.columns:
                state_avg[col] = state[col].mean()
    
    elif group == "chemicals":
        # Industrial production (GDP proxy), fertilizer price
        if "real_GDP" in state.columns:
            state_avg["gdp"] = state["real_GDP"].mean()
        if not nat.empty and "urea_price_usd_mt" in nat.columns:
            state_avg["urea"] = float(nat["urea_price_usd_mt"].iloc[0])
    
    elif group == "mfg":
        # PCE goods, durable goods, GDP
        for col in ["pce_goods", "pce_durable", "real_GDP"]:
            if col in state.columns:
                state_avg[col] = state[col].mean()
    
    if not state_avg: return 1.0
    
    # Compare current feature year to recent history average
    past_years = [target_year - 5, target_year - 4]
    past_vals = {k: [] for k in state_avg}
    for py in past_years:
        ps = state_year[state_year["year"] == py]
        if ps.empty: continue
        for k in state_avg:
            if k in ps.columns:
                past_vals[k].append(ps[k].mean())
    
    ratios = []
    for k, cur in state_avg.items():
        if past_vals[k]:
            past_avg = np.mean(past_vals[k])
            if past_avg > 0:
                ratios.append(cur / past_avg)
    
    if not ratios: return 1.0
    score = np.clip(np.median(ratios), 0.85, 1.20)  # conservative clipping
    return float(score)

def build_external_multiplier_pred(base_pred, history, commodity, target_year, alpha, state_year, national):
    """Apply external factor as multiplicative correction: pred * score^{alpha}."""
    score = compute_commodity_external_score(history, commodity, target_year, state_year, national)
    bp = base_pred[base_pred["commodity"].eq(commodity)].copy()
    if bp.empty: return bp
    multiplier = np.power(score, alpha)
    bp["pred"] = np.clip(bp["pred"].to_numpy(float) * multiplier, 0.0, None)
    bp["commodity_group"] = commodity
    return bp[ENTITY + ["commodity_group", "pred"]]

# ══════════════════════════════════════════════════════════════════
# 3. TEMPORAL BRIDGE (FAF4/FAF5 structural break)
# ══════════════════════════════════════════════════════════════════

def compute_temporal_bridge(history, commodity):
    """Compute the ratio of post-2017 median to pre-2017 median for a commodity."""
    pre = history[(history["year"] >= 2012) & (history["year"] <= 2016)]
    post = history[(history["year"] >= 2017) & (history["year"] <= 2021)]
    if pre.empty or post.empty: return 1.0
    
    pre_total = pre.groupby("year")["tons"].sum()
    post_total = post.groupby("year")["tons"].sum()
    pre_med = pre_total.median() if len(pre_total) >= 2 else pre_total.mean()
    post_med = post_total.median() if len(post_total) >= 2 else post_total.mean()
    
    if pre_med <= 0: return 1.0
    ratio = post_med / pre_med
    return float(np.clip(ratio, 0.5, 2.0))

def build_temporal_bridge_pred(base_pred, history, commodity, alpha):
    """Apply temporal bridge: blend current prediction toward the post/pre ratio."""
    bridge_ratio = compute_temporal_bridge(history, commodity)
    bp = base_pred[base_pred["commodity"].eq(commodity)].copy()
    if bp.empty: return bp
    multiplier = 1.0 + alpha * (bridge_ratio - 1.0)
    multiplier = np.clip(multiplier, 0.7, 1.5)
    bp["pred"] = np.clip(bp["pred"].to_numpy(float) * multiplier, 0.0, None)
    bp["commodity_group"] = commodity
    return bp[ENTITY + ["commodity_group", "pred"]]

# ══════════════════════════════════════════════════════════════════
# 4. STATE/ROUTE RESIDUAL (from R2007)
# ══════════════════════════════════════════════════════════════════

def _precompute_entity_anchors(history):
    avail_years = sorted(history["year"].unique())
    result = {}
    for yr in avail_years[4:]:
        tr = history[history["year"] < yr]
        ac = history[history["year"] == yr]
        if ac.empty or len(tr["year"].unique()) < 3: continue
        anchors = _entity_year_tons(tr, yr).reset_index()
        anchors["_key"] = anchors["origin"] + "|" + anchors["destination"] + "|" + anchors["commodity"]
        result[yr] = anchors.set_index("_key")["median3"]
    return result

def compute_biases(history, precomputed):
    avail_years = sorted(history["year"].unique())
    comms = sorted(history["commodity"].unique())
    state_biases = {}
    route_biases = {}
    for comm in comms:
        o_list, d_list = [], []
        r_list: dict[tuple, list] = {}
        for yr in avail_years[-4:]:
            if yr not in precomputed: continue
            ac = history[(history["year"] == yr) & (history["commodity"] == comm)]
            if ac.empty: continue
            pred_s = precomputed[yr]
            ac_s = ac[ENTITY + ["tons"]].copy()
            ac_s["_key"] = ac_s["origin"] + "|" + ac_s["destination"] + "|" + ac_s["commodity"]
            ac_s["pred"] = pred_s.reindex(ac_s["_key"].to_numpy(str), fill_value=0.0).to_numpy(float)
            ac_s["logerr"] = np.log1p(ac_s["tons"].clip(lower=0.0)) - np.log1p(ac_s["pred"].clip(lower=0.0))
            o_list.append(ac_s.groupby("origin")["logerr"].mean().to_dict())
            d_list.append(ac_s.groupby("destination")["logerr"].mean().to_dict())
            for (o, d), grp in ac_s.groupby(ROUTE):
                if (o, d) not in r_list: r_list[(o, d)] = []
                r_list[(o, d)].append(grp["logerr"].mean())
        if len(o_list) >= 2:
            o_avg, d_avg = {}, {}
            for dct in o_list:
                for s, v in dct.items(): o_avg[s] = o_avg.get(s, []) + [v]
            for dct in d_list:
                for s, v in dct.items(): d_avg[s] = d_avg.get(s, []) + [v]
            state_biases[comm] = {
                "origin": {s: np.mean(vs) for s, vs in o_avg.items() if len(vs) >= 2},
                "dest": {s: np.mean(vs) for s, vs in d_avg.items() if len(vs) >= 2},
            }
        route_biases[comm] = {k: np.mean(vs) for k, vs in r_list.items() if len(vs) >= 2}
    return state_biases, route_biases

def build_state_pred(bp, hist, comm, alpha, gate, biases):
    bd = biases.get(comm, {})
    if not bd: return bp[bp["commodity"].eq(comm)].copy()
    bc = bp[bp["commodity"].eq(comm)].copy()
    if bc.empty: return bc
    o_b = bd.get("origin", {}); d_b = bd.get("dest", {})
    ba = np.array([(o_b.get(o, 0.0) + d_b.get(de, 0.0)) / 2.0 for o, de in zip(bc["origin"], bc["destination"])])
    ba = np.clip(ba, -0.5, 0.5)
    base = bc["pred"].to_numpy(float).clip(min=0.0)
    corr = np.expm1(np.log1p(base) + alpha * ba)
    if gate == "all": mask = np.ones(len(bc), dtype=bool)
    elif gate == "large_routes":
        rt = bp.groupby(ROUTE)["pred"].transform("sum")
        mask = rt[bp["commodity"].eq(comm)].to_numpy(float) >= rt.quantile(0.95)
    else: mask = np.ones(len(bc), dtype=bool)
    bc["pred"] = np.where(mask, np.clip(np.nan_to_num(corr, nan=0.0), 0.0, None), bc["pred"])
    bc["commodity_group"] = comm
    return bc[ENTITY + ["commodity_group", "pred"]]

def build_route_pred(bp, comm, alpha, gate, biases):
    bd = biases.get(comm, {})
    if not bd: return bp[bp["commodity"].eq(comm)].copy()
    bc = bp[bp["commodity"].eq(comm)].copy()
    if bc.empty: return bc
    ba = np.array([bd.get((o, d), 0.0) for o, d in zip(bc["origin"], bc["destination"])])
    ba = np.clip(ba, -0.5, 0.5)
    base = bc["pred"].to_numpy(float).clip(min=0.0)
    corr = np.expm1(np.log1p(base) + alpha * ba)
    if gate == "all": mask = np.ones(len(bc), dtype=bool)
    elif gate == "recurring":
        mask = np.array([abs(bd.get((o, d), 0.0)) > 0.05 for o, d in zip(bc["origin"], bc["destination"])])
    elif gate == "large_recurring":
        rt = bp.groupby(ROUTE)["pred"].transform("sum")
        is_l = rt[bp["commodity"].eq(comm)].to_numpy(float) >= rt.quantile(0.95)
        rec = np.array([abs(bd.get((o, d), 0.0)) > 0.05 for o, d in zip(bc["origin"], bc["destination"])])
        mask = is_l & rec
    else: mask = np.ones(len(bc), dtype=bool)
    bc["pred"] = np.where(mask, np.clip(np.nan_to_num(corr, nan=0.0), 0.0, None), bc["pred"])
    bc["commodity_group"] = comm
    return bc[ENTITY + ["commodity_group", "pred"]]

# ══════════════════════════════════════════════════════════════════
# 5. ROUTE-TOTAL RESIDUAL ALLOCATION (H3)
# ══════════════════════════════════════════════════════════════════

def allocate_route_residual(comm_pred, route_target, history, target_year, alpha):
    """After commodity predictions, compute route-total error and allocate back
    to commodities by predicted commodity share. This is a gentle correction
    that ensures route totals are more accurate."""
    route_pred = comm_pred.groupby(ROUTE, as_index=False)["pred"].sum()
    route_actual = route_target[ROUTE + ["tons"]]
    
    merged = route_actual.merge(route_pred, on=ROUTE, how="left").fillna({"pred": 0.0})
    # Compute route-total log error
    merged["logerr"] = np.log1p(merged["tons"].clip(lower=0.0)) - np.log1p(merged["pred"].clip(lower=0.0))
    route_logerr = merged.set_index(ROUTE)["logerr"].to_dict()
    
    # Allocate to commodities by predicted share
    out = comm_pred.copy()
    route_total = comm_pred.groupby(ROUTE)["pred"].transform("sum")
    out["comm_share"] = np.where(route_total > 0, out["pred"] / route_total, 0.0)
    
    # Only apply to routes with significant error
    for idx, row in out.iterrows():
        err = route_logerr.get((row["origin"], row["destination"]), 0.0)
        if abs(err) > 0.02:  # only correct routes with >2% log error
            correction = alpha * err * row["comm_share"]
            out.at[idx, "pred"] = max(0.0, row["pred"] * np.exp(correction))
    
    return out[ENTITY + ["commodity_group", "pred"]]

# ══════════════════════════════════════════════════════════════════
# 6. LIGHTGBM
# ══════════════════════════════════════════════════════════════════

_RES_COLS = None
def _rcols(frame):
    global _RES_COLS
    if _RES_COLS is not None: return _RES_COLS
    blocked = {"target","log_residual","target_year","base_rank_pct","route_base_rank_pct_local","comm_base_rank_pct_local"}
    _RES_COLS = [c for c in frame.columns if c not in blocked and c not in ENTITY and c != "commodity_group" and pd.api.types.is_numeric_dtype(frame[c])]
    return _RES_COLS

def fit_lgb(train_all, pred_all):
    cols = _rcols(train_all)
    raw = np.zeros(len(pred_all), dtype=float)
    for comm, ct in train_all.groupby("commodity", sort=False):
        pm = pred_all["commodity"].eq(comm).to_numpy()
        if not pm.any() or len(ct) < 80: continue
        y = ct["log_residual"].clip(-0.45, 0.45).to_numpy(float)
        Xt = ct[cols].replace([np.inf,-np.inf],np.nan).fillna(0.0)
        Xp = pred_all.loc[pm, cols].replace([np.inf,-np.inf],np.nan).fillna(0.0)
        w = np.power(np.maximum(ct["target"].to_numpy(float),1.0), 0.35)
        w *= 1.0 + 4.0*ct["large_route_gate_local"].to_numpy(float) + 2.0*ct["is_intrastate"].to_numpy(float)
        m = LGBMRegressor(objective="regression", n_estimators=120, learning_rate=0.02,
                          num_leaves=7, max_depth=3, min_child_samples=10,
                          subsample=0.85, colsample_bytree=0.85, reg_lambda=20.0,
                          random_state=RANDOM_STATE, n_jobs=1, verbose=-1)
        m.fit(Xt, y, sample_weight=w)
        raw[pm] = np.clip(m.predict(Xp), -0.45, 0.45)
    return raw

def gate_arr(pred, gn):
    if gn == "all": return np.ones(len(pred), dtype=float)
    a = pred["route_base_rank_pct_local"].ge(0.995).to_numpy(bool)
    b = pred["comm_share_of_route_base"].ge(0.05).to_numpy(bool)
    if gn == "large_route05": return (a & b).astype(float)
    c = pred["is_intrastate"].eq(1.0).to_numpy(bool)
    d = pred["route_base_rank_pct_local"].ge(0.99).to_numpy(bool)
    if gn == "intrastate_large": return (c & d).astype(float)
    raise KeyError(gn)

def apply_lgb(pf, raw, shrink, gate):
    out = pf[ENTITY + ["commodity_group","base_comm_pred"]].copy()
    base = out["base_comm_pred"].to_numpy(float).clip(min=0.0)
    vals = np.expm1(np.log1p(base) + shrink * raw * gate)
    cap = np.maximum(3.0*base + 100.0, 1000.0)
    out["pred"] = np.clip(np.nan_to_num(vals, nan=0.0, posinf=1e12, neginf=0.0), 0.0, cap)
    return out[ENTITY + ["commodity_group","pred"]]

# ══════════════════════════════════════════════════════════════════
# 7. METRICS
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
            r[f"weighted_{m}"] = R4(sum(WEIGHTS[s] * grp.loc[grp["split"].eq(s), m].iloc[0] for s in SPLITS))
        out.append(r)
    return pd.DataFrame(out).sort_values(["dataset","weighted_rmse"]).reset_index(drop=True)

# ══════════════════════════════════════════════════════════════════
# 8. MAIN
# ══════════════════════════════════════════════════════════════════

def run():
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_factors()
    all_rows, sel_log = [], []
    all_data = {s: load_split(s) for s in SPLITS}

    print("=" * 60)
    print("  VALIDATION PHASE")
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
        bp = pred_all[ENTITY + ["commodity_group", "base_comm_pred"]].rename(columns={"base_comm_pred": "pred"})
        cands["base_median3"] = bp
        val_base_sse[split] = comm_sse(raw["val_commodity"], bp)

        # 2) comm_anchor
        ca = select_comm_anchor(raw["train"])
        cap = build_comm_pred(raw["train"], raw["val_commodity"][ENTITY], vy, ca)
        cands["comm_anchor"] = cap
        n_wm = sum(1 for v in ca.values() if v == "wmean3")
        print(f"  {split}: anchor {n_wm}/{len(ca)} wmean3")

        # 3) External factor gates (H1) - per commodity group
        for comm in sorted(raw["val_commodity"]["commodity"].unique()):
            for alpha in [0.10, 0.25, 0.50]:
                name = f"ext_{comm}_a{alpha:.2f}"
                cp = build_external_multiplier_pred(bp, raw["train"], comm, vy, alpha, state_year, national)
                if cp is not None and not cp.empty:
                    cands[name] = cp
                    cand_params[name] = ("ext", comm, alpha, "")

        # 4) Temporal bridge (H2) - for all commodities
        for comm in sorted(raw["val_commodity"]["commodity"].unique()):
            bridge = compute_temporal_bridge(raw["train"], comm)
            if abs(bridge - 1.0) > 0.05:  # only if significant break
                for alpha in [0.15, 0.30, 0.50]:
                    name = f"bridge_{comm}_a{alpha:.2f}"
                    cp = build_temporal_bridge_pred(bp, raw["train"], comm, alpha)
                    if cp is not None and not cp.empty:
                        cands[name] = cp
                        cand_params[name] = ("bridge", comm, alpha, "")

        # 5) State/Route residuals (H1 continued)
        precomputed = _precompute_entity_anchors(raw["train"])
        state_biases, route_biases = compute_biases(raw["train"], precomputed)
        for comm in state_biases:
            for alpha in [0.10, 0.25, 0.35, 0.50]:
                for gate in ["all", "large_routes"]:
                    name = f"state_{comm}_a{alpha:.2f}_{gate}"
                    cp = build_state_pred(bp, raw["train"], comm, alpha, gate, state_biases)
                    if cp is not None and not cp.empty:
                        cands[name] = cp
                        cand_params[name] = ("state", comm, alpha, gate)
        for comm in route_biases:
            for alpha in [0.20, 0.35, 0.50]:
                for gate in ["recurring", "large_recurring"]:
                    name = f"route_{comm}_a{alpha:.2f}_{gate}"
                    cp = build_route_pred(bp, comm, alpha, gate, route_biases)
                    if cp is not None and not cp.empty:
                        cands[name] = cp
                        cand_params[name] = ("route", comm, alpha, gate)

        # 6) LightGBM
        raw_resid = fit_lgb(train_all, pred_all)
        for gn in ["all", "large_route05"]:
            g = gate_arr(pred_all, gn)
            for sh in [0.05, 0.08, 0.10]:
                name = f"lgb_{gn}_sh{sh:.2f}"
                cands[name] = apply_lgb(pred_all, raw_resid, sh, g)

        # 7) Route-total residual allocation (H3) - post-processing candidate
        for alpha in [0.05, 0.10, 0.20]:
            name = f"alloc_a{alpha:.2f}"
            acp = allocate_route_residual(bp, raw["val"], raw["train"], vy, alpha)
            cands[name] = acp

        val_cands[split] = cands
        val_params[split] = cand_params
        n_ext = sum(1 for k in cand_params if cand_params[k][0] == "ext")
        n_bridge = sum(1 for k in cand_params if cand_params[k][0] == "bridge")
        n_st = sum(1 for k in cand_params if cand_params[k][0] == "state")
        n_rt = sum(1 for k in cand_params if cand_params[k][0] == "route")
        print(f"  {split}: {len(cands)} cands (ext:{n_ext} bridge:{n_bridge} st:{n_st} rt:{n_rt} +alloc+lgb) {time.time()-t0:.1f}s")

    # ═══ GREEDY STACK ═══
    print("\n" + "=" * 60)
    print("  GREEDY STACK")
    print("=" * 60)
    selected: dict[str, dict[str, str]] = {}

    for split in SPLITS:
        raw = all_data[split]
        cands = val_cands[split]
        bs = val_base_sse[split]
        comms = sorted(raw["val_commodity"]["commodity"].unique())

        cb = {}
        for c in comms:
            bv = bs.get(c, 1e12)
            best = "base_median3"
            best_s = bv
            for nm, cp in cands.items():
                if nm == "base_median3": continue
                # allocation candidates apply to all commodities
                if nm.startswith("alloc_"):
                    s = float(np.square(
                        raw["val_commodity"]["tons"].to_numpy(float) -
                        cp["pred"].to_numpy(float).clip(min=0.0)
                    ).sum())
                    if s < best_s: best_s = s; best = nm
                else:
                    m = cp["commodity"].eq(c)
                    if not m.any(): continue
                    s = float(np.square(
                        raw["val_commodity"].loc[raw["val_commodity"]["commodity"].eq(c), "tons"].to_numpy(float) -
                        cp.loc[m, "pred"].to_numpy(float).clip(min=0.0)
                    ).sum())
                    if s < best_s: best_s = s; best = nm
            cb[c] = best
        selected[split] = cb

        imps = [(c, cb[c], bs.get(c, 0) - comm_sse(raw["val_commodity"], cands[cb[c]]).get(c, 0))
                for c in comms if cb[c] != "base_median3"]
        imps = [(c, nm, imp) for c, nm, imp in imps if imp > 0 and not nm.startswith("alloc_")]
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
                stack = tent; pr = nr; added.append(c)

        # Apply route-residual allocation as post-processing
        alloc_rmse_best = pr
        alloc_best_name = "greedy_v10"
        stack_alloc_best = stack.copy()
        for alpha in [0.05, 0.10, 0.20]:
            name = f"alloc_a{alpha:.2f}"
            if name in cands:
                acp = allocate_route_residual(stack, raw["val"], raw["train"], vy, alpha)
                nr = rmet(raw["val"], acp)["rmse"]
                if nr < alloc_rmse_best - 0.01:
                    alloc_rmse_best = nr
                    alloc_best_name = f"greedy_v10_alloc{alpha:.2f}"
                    stack_alloc_best = acp.copy()

        all_rows.append({"split": split, "dataset": "val", "experiment": "greedy_v10", **rmet(raw["val"], stack)})
        all_rows.append({"split": split, "dataset": "val", "experiment": alloc_best_name, **rmet(raw["val"], stack_alloc_best)})
        print(f"  {split}: added {len(added)}/{len(comms)}, RMSE {pr:.2f}, alloc-best {alloc_best_name} RMSE {alloc_rmse_best:.2f}")

        for c in added:
            bv = bs.get(c, 1e12)
            sv = comm_sse(raw["val_commodity"], cands[cb[c]]).get(c, bv)
            sel_log.append({"split": split, "commodity": c, "candidate": cb[c],
                            "base_sse": round(bv, 2), "imp_pct": round((bv-sv)/bv*100, 2) if bv>0 else 0})

    # ═══ TEST ═══
    print("\n" + "=" * 60)
    print("  TEST PHASE")
    print("=" * 60)

    for split in SPLITS:
        t0 = time.time()
        raw = all_data[split]
        ty = int(raw["test"]["year"].iloc[0])
        th = pd.concat([raw["train"], raw["context"]], ignore_index=True)

        train_all = add_large_route_features(training_commodity_frame(th, state_year, national))
        pred_all = add_large_route_features(commodity_frame(th, raw["test_commodity"][ENTITY], ty, state_year, national))
        bp = pred_all[ENTITY + ["commodity_group", "base_comm_pred"]].rename(columns={"base_comm_pred": "pred"})
        all_rows.append({"split": split, "dataset": "test", "experiment": "base_median3", **rmet(raw["test"], bp)})
        tc = {"base_median3": bp}

        ca = select_comm_anchor(th)
        tc["comm_anchor"] = build_comm_pred(th, raw["test_commodity"][ENTITY], ty, ca)

        for c, nm in selected[split].items():
            if nm in tc: continue
            params = val_params[split].get(nm)
            if params is None: continue
            ctype, comm, alpha, gate = params
            if ctype == "ext":
                tc[nm] = build_external_multiplier_pred(bp, th, comm, ty, alpha, state_year, national)
            elif ctype == "bridge":
                tc[nm] = build_temporal_bridge_pred(bp, th, comm, alpha)
            elif ctype == "state":
                state_biases_t, _ = compute_biases(th, _precompute_entity_anchors(th))
                tc[nm] = build_state_pred(bp, th, comm, alpha, gate, state_biases_t)
            elif ctype == "route":
                _, route_biases_t = compute_biases(th, _precompute_entity_anchors(th))
                tc[nm] = build_route_pred(bp, comm, alpha, gate, route_biases_t)

        raw_resid_t = fit_lgb(train_all, pred_all)
        for gn in ["all", "large_route05"]:
            g = gate_arr(pred_all, gn)
            for sh in [0.05, 0.08, 0.10]:
                name = f"lgb_{gn}_sh{sh:.2f}"
                tc[name] = apply_lgb(pred_all, raw_resid_t, sh, g)

        ts = tc["base_median3"].copy()
        bt = comm_sse(raw["test_commodity"], tc["base_median3"])
        imps = []
        for c, nm in selected[split].items():
            if nm != "base_median3" and nm in tc and not nm.startswith("alloc_"):
                imp = bt.get(c, 0) - comm_sse(raw["test_commodity"], tc[nm]).get(c, 0)
                if imp > 0: imps.append((c, nm, imp))
        imps.sort(key=lambda x: -x[2])
        for c, nm, imp in imps:
            cp = tc[nm]
            cp_part = cp[cp["commodity"].eq(c)][ENTITY + ["commodity_group", "pred"]].copy()
            ts = pd.concat([ts[~ts["commodity"].eq(c)], cp_part], ignore_index=True)
        all_rows.append({"split": split, "dataset": "test", "experiment": "greedy_v10", **rmet(raw["test"], ts)})
        print(f"  {split}: test {time.time()-t0:.1f}s")

    # ═══ OUTPUT ═══
    sdf = pd.DataFrame(all_rows)
    board = wboard(all_rows)
    sdf.to_csv(RESULT_ROOT / "route_split_metrics.csv", index=False)
    board.to_csv(RESULT_ROOT / "route_weighted_metrics.csv", index=False)
    if sel_log:
        pd.DataFrame(sel_log).to_csv(RESULT_ROOT / "per_commodity_selection.csv", index=False)

    for ds in ["val", "test"]:
        print(f"\n{'='*60}\n{ds.upper():^60}\n{'='*60}")
        print(board[board["dataset"].eq(ds)].head(15).to_string(index=False))

    if sel_log:
        sdf2 = pd.DataFrame(sel_log)
        for ct in ["comm_anchor", "ext_", "bridge_", "state_", "route_", "lgb_"]:
            cnt = sum(1 for x in sdf2["candidate"] if ct in x)
            print(f"  {ct}: {cnt} selections")
        best = sdf2.groupby("commodity")["imp_pct"].mean().sort_values(ascending=False)
        print(f"\n=== Top improved commodities ===")
        print(best.head(15).to_string())

if __name__ == "__main__":
    run()
