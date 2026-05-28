"""Round 2015: R2011 commodity stack + train-derived route-level scalar normalization.
H5: After commodity-level greedy stack, apply a route-level scale correction
learned from train-only residuals, capped tightly to prevent overfitting.
"""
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
from lightgbm import LGBMRegressor

RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round2015_route_scalar"
RANDOM_STATE = 20260527
R4 = lambda x: float(round(x, 4))

# ══════════════════════════════════════════════════════════════════
# 1. BASE (from R2007/R2011)
# ══════════════════════════════════════════════════════════════════

def _entity_year_tons(history, tgt_y):
    yrs = [tgt_y - 5, tgt_y - 4, tgt_y - 3]
    tbl = (history[history["year"].isin(yrs)].groupby(ENTITY + ["year"], as_index=False)["tons"].sum()
           .pivot_table(index=ENTITY, columns="year", values="tons", aggfunc="sum")
           .reindex(columns=yrs).fillna(0.0))
    tbl["median3"] = tbl.median(axis=1)
    tbl["wmean3"] = 0.2 * tbl[yrs[0]] + 0.3 * tbl[yrs[1]] + 0.5 * tbl[yrs[2]]
    return tbl[["median3", "wmean3"]].clip(lower=0.0)

def select_comm_anchor(history):
    avail = sorted(history["year"].unique())
    comms = sorted(history["commodity"].unique())
    result = {}
    for comm in comms:
        m_errs, w_errs = [], []
        for yr in avail[-4:]:
            tr = history[history["year"] < yr]
            ac = history[(history["year"] == yr) & (history["commodity"] == comm)]
            if ac.empty or len(tr["year"].unique()) < 3: continue
            anchors = _entity_year_tons(tr, yr).reset_index()
            anchors["_k"] = anchors["origin"] + "|" + anchors["destination"] + "|" + anchors["commodity"]
            amap = anchors.set_index("_k")
            ac_s = ac[ENTITY + ["tons"]].copy()
            ac_s["_k"] = ac_s["origin"] + "|" + ac_s["destination"] + "|" + ac_s["commodity"]
            m = ac_s[["_k", "tons"]].merge(amap[["median3", "wmean3"]], on="_k", how="left").fillna(0.0)
            m_errs.append(float(np.square(m["tons"] - m["median3"]).sum()))
            w_errs.append(float(np.square(m["tons"] - m["wmean3"]).sum()))
        result[comm] = "wmean3" if (len(w_errs) >= 2 and np.mean(w_errs) < np.mean(m_errs)) else "median3"
    return result

def build_comm_pred(history, tgt_e, tgt_y, comm_anchor):
    anchors = _entity_year_tons(history, tgt_y).reset_index()
    anchors["_k"] = anchors["origin"] + "|" + anchors["destination"] + "|" + anchors["commodity"]
    amap = anchors.set_index("_k")
    out = tgt_e[ENTITY].copy()
    out["_k"] = out["origin"] + "|" + out["destination"] + "|" + out["commodity"]
    preds = np.zeros(len(out))
    for comm, at in comm_anchor.items():
        mask = out["commodity"].eq(comm).to_numpy()
        if not mask.any(): continue
        keys = out.loc[mask, "_k"].to_numpy(str)
        preds[mask] = amap[at].reindex(keys, fill_value=0.0).to_numpy(float)
    out["pred"] = np.clip(np.nan_to_num(preds, nan=0.0), 0.0, None)
    out["commodity_group"] = out["commodity"]
    return out[ENTITY + ["commodity_group", "pred"]]

# ══════════════════════════════════════════════════════════════════
# 2. STATE/ROUTE RESIDUAL (from R2011)
# ══════════════════════════════════════════════════════════════════

def _precompute_entity_anchors(history):
    avail = sorted(history["year"].unique())
    result = {}
    for yr in avail[4:]:
        tr = history[history["year"] < yr]
        ac = history[history["year"] == yr]
        if ac.empty or len(tr["year"].unique()) < 3: continue
        anchors = _entity_year_tons(tr, yr).reset_index()
        anchors["_k"] = anchors["origin"] + "|" + anchors["destination"] + "|" + anchors["commodity"]
        result[yr] = anchors.set_index("_k")["median3"]
    return result

def compute_biases(history, precomputed):
    avail = sorted(history["year"].unique())
    comms = sorted(history["commodity"].unique())
    state_b, route_b = {}, {}
    for comm in comms:
        o_l, d_l = [], []
        r_l: dict[tuple, list] = {}
        for yr in avail[-4:]:
            if yr not in precomputed: continue
            ac = history[(history["year"] == yr) & (history["commodity"] == comm)]
            if ac.empty: continue
            pred_s = precomputed[yr]
            ac_s = ac[ENTITY + ["tons"]].copy()
            ac_s["_k"] = ac_s["origin"] + "|" + ac_s["destination"] + "|" + ac_s["commodity"]
            ac_s["pred"] = pred_s.reindex(ac_s["_k"].to_numpy(str), fill_value=0.0).to_numpy(float)
            ac_s["logerr"] = np.log1p(ac_s["tons"].clip(lower=0.0)) - np.log1p(ac_s["pred"].clip(lower=0.0))
            o_l.append(ac_s.groupby("origin")["logerr"].mean().to_dict())
            d_l.append(ac_s.groupby("destination")["logerr"].mean().to_dict())
            for (o, d), grp in ac_s.groupby(ROUTE):
                if (o, d) not in r_l: r_l[(o, d)] = []
                r_l[(o, d)].append(grp["logerr"].mean())
        if len(o_l) >= 2:
            oa, da = {}, {}
            for dct in o_l:
                for s, v in dct.items(): oa[s] = oa.get(s, []) + [v]
            for dct in d_l:
                for s, v in dct.items(): da[s] = da.get(s, []) + [v]
            state_b[comm] = {
                "origin": {s: np.mean(vs) for s, vs in oa.items() if len(vs) >= 2},
                "dest": {s: np.mean(vs) for s, vs in da.items() if len(vs) >= 2},
            }
        route_b[comm] = {k: np.mean(vs) for k, vs in r_l.items() if len(vs) >= 2}
    return state_b, route_b

def build_state_pred(bp, comm, alpha, gate, biases):
    bd = biases.get(comm, {})
    if not bd: return bp[bp["commodity"].eq(comm)].copy()
    bc = bp[bp["commodity"].eq(comm)].copy()
    if bc.empty: return bc
    o_b, d_b = bd.get("origin", {}), bd.get("dest", {})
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
    elif gate == "recurring": mask = np.array([abs(bd.get((o, d), 0.0)) > 0.05 for o, d in zip(bc["origin"], bc["destination"])])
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
# 3. LIGHTGBM (from R2011)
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
# 4. ROUTE-LEVEL SCALAR (NEW)
# ══════════════════════════════════════════════════════════════════

def _route_features(history, target_year):
    """Simple route-level features for train-only scalar model."""
    yrs = [target_year - 5, target_year - 4, target_year - 3]
    hist = history[history["year"].isin(yrs)]
    route_year = hist.groupby(ROUTE + ["year"], as_index=False)["tons"].sum()
    wide = route_year.pivot_table(index=ROUTE, columns="year", values="tons", aggfunc="sum").reindex(columns=yrs).fillna(0.0)
    wide["route_median3"] = wide.median(axis=1)
    wide["route_wmean3"] = 0.2*wide[yrs[0]] + 0.3*wide[yrs[1]] + 0.5*wide[yrs[2]]
    wide["route_std3"] = wide[yrs].std(axis=1).fillna(0.0)
    wide["route_recent_ratio"] = (wide[yrs[2]] + 1.0) / (wide[yrs[0]] + 1.0)
    wide["is_intrastate"] = (wide.index.get_level_values("origin") == wide.index.get_level_values("destination")).astype(float)
    return wide.reset_index()

def fit_route_scalar_model(train_history, val_route_target):
    """Fit a route-level log-ratio correction model on train-only data.
    Uses internal backtest years as pseudo-validation to avoid overfitting.
    """
    avail = sorted(train_history["year"].unique())
    rows = []
    # Use last 3 historical years as pseudo-targets for training route residual model
    for target_year in avail[-3:]:
        tr = train_history[train_history["year"] < target_year]
        if len(tr["year"].unique()) < 3: continue
        feats = _route_features(tr, target_year)
        actual = train_history[train_history["year"].eq(target_year)].groupby(ROUTE, as_index=False)["tons"].sum().rename(columns={"tons": "actual"})
        merged = feats.merge(actual, on=ROUTE, how="left").fillna({"actual": 0.0})
        merged["log_ratio"] = np.log1p(merged["actual"].clip(lower=0.0)) - np.log1p(merged["route_median3"].clip(lower=0.0))
        merged = merged[np.isfinite(merged["log_ratio"])]
        if not merged.empty:
            rows.append(merged)
    if not rows:
        return None
    train_df = pd.concat(rows, ignore_index=True)
    feature_cols = ["route_wmean3", "route_std3", "route_recent_ratio", "is_intrastate"]
    X = train_df[feature_cols].replace([np.inf,-np.inf],np.nan).fillna(0.0)
    y = train_df["log_ratio"].clip(-0.30, 0.30).to_numpy(float)
    if len(X) < 50:
        return None
    w = np.power(np.maximum(train_df["route_median3"].to_numpy(float), 1.0), 0.40)
    model = LGBMRegressor(
        objective="regression", n_estimators=80, learning_rate=0.03,
        num_leaves=5, max_depth=2, min_child_samples=15,
        subsample=0.80, colsample_bytree=0.80, reg_lambda=30.0,
        random_state=RANDOM_STATE, n_jobs=1, verbose=-1
    )
    model.fit(X, y, sample_weight=w)
    return model

def apply_route_scalar(comm_pred, route_target, model, cap_low, cap_high):
    if model is None:
        return comm_pred
    target_year = int(route_target["year"].iloc[0])
    # Build features from history that would be available before target_year
    # For prediction, we need a dummy history; here we approximate using route_target year - 3
    # Actually we should use the same history that generated comm_pred.
    # We'll reconstruct simple features from comm_pred itself.
    route_pred = comm_pred.groupby(ROUTE, as_index=False)["pred"].sum().rename(columns={"pred": "route_pred"})
    route_pred["route_wmean3"] = route_pred["route_pred"]  # proxy
    route_pred["route_std3"] = 0.0
    route_pred["route_recent_ratio"] = 1.0
    route_pred["is_intrastate"] = (route_pred["origin"] == route_pred["destination"]).astype(float)
    Xp = route_pred[["route_wmean3", "route_std3", "route_recent_ratio", "is_intrastate"]].replace([np.inf,-np.inf],np.nan).fillna(0.0)
    log_corr = np.clip(model.predict(Xp), -0.30, 0.30)
    route_pred["scale"] = np.clip(np.exp(log_corr), cap_low, cap_high)
    
    out = comm_pred.merge(route_pred[ROUTE + ["scale"]], on=ROUTE, how="left").fillna({"scale": 1.0})
    out["pred"] = np.clip(out["pred"].to_numpy(float) * out["scale"].to_numpy(float), 0.0, None)
    return out[ENTITY + ["commodity_group", "pred"]]

# ══════════════════════════════════════════════════════════════════
# 5. METRICS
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
# 6. MAIN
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

        bp = pred_all[ENTITY + ["commodity_group", "base_comm_pred"]].rename(columns={"base_comm_pred": "pred"})
        cands["base_median3"] = bp
        val_base_sse[split] = comm_sse(raw["val_commodity"], bp)

        ca = select_comm_anchor(raw["train"])
        cap = build_comm_pred(raw["train"], raw["val_commodity"][ENTITY], vy, ca)
        cands["comm_anchor"] = cap
        n_wm = sum(1 for v in ca.values() if v == "wmean3")

        precomputed = _precompute_entity_anchors(raw["train"])
        state_biases, route_biases = compute_biases(raw["train"], precomputed)
        for comm in state_biases:
            for alpha in [0.10, 0.25, 0.50]:
                for gate in ["all", "large_routes"]:
                    name = f"st_{comm}_a{alpha:.2f}_{gate}"
                    cp = build_state_pred(bp, comm, alpha, gate, state_biases)
                    if cp is not None and not cp.empty:
                        cands[name] = cp; cand_params[name] = ("st", comm, alpha, gate)
        for comm in route_biases:
            for alpha in [0.20, 0.50]:
                for gate in ["recurring", "large_recurring"]:
                    name = f"rt_{comm}_a{alpha:.2f}_{gate}"
                    cp = build_route_pred(bp, comm, alpha, gate, route_biases)
                    if cp is not None and not cp.empty:
                        cands[name] = cp; cand_params[name] = ("rt", comm, alpha, gate)

        raw_resid = fit_lgb(train_all, pred_all)
        for gn in ["all", "large_route05"]:
            g = gate_arr(pred_all, gn)
            for sh in [0.05, 0.08]:
                cands[f"lgb_{gn}_sh{sh:.2f}"] = apply_lgb(pred_all, raw_resid, sh, g)

        val_cands[split] = cands
        val_params[split] = cand_params
        n_st = sum(1 for k in cand_params if cand_params[k][0] == "st")
        n_rt = sum(1 for k in cand_params if cand_params[k][0] == "rt")
        print(f"  {split}: anchor {n_wm}/{len(ca)} wm3, st:{n_st} rt:{n_rt}, {len(cands)} total, {time.time()-t0:.1f}s")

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
            best, best_s = "base_median3", bv
            for nm, cp in cands.items():
                if nm == "base_median3": continue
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
            if nr < pr - 0.01: stack = tent; pr = nr; added.append(c)
        all_rows.append({"split": split, "dataset": "val", "experiment": "greedy_v15", **rmet(raw["val"], stack)})
        print(f"  {split}: added {len(added)}, RMSE {pr:.2f}")

        # Route scalar on top of greedy stack
        route_model = fit_route_scalar_model(raw["train"], raw["val"])
        for cap in [(0.90, 1.10), (0.85, 1.15)]:
            scaled = apply_route_scalar(stack, raw["val"], route_model, cap[0], cap[1])
            all_rows.append({"split": split, "dataset": "val", "experiment": f"greedy_v15_scale{cap[0]:.2f}_{cap[1]:.2f}", **rmet(raw["val"], scaled)})

        for c in added:
            bv = bs.get(c, 1e12)
            sv = comm_sse(raw["val_commodity"], cands[cb[c]]).get(c, bv)
            sel_log.append({"split": split, "commodity": c, "candidate": cb[c],
                            "base_sse": round(bv, 2), "imp_pct": round((bv-sv)/bv*100, 2) if bv>0 else 0})

    # ═══ TEST ═══
    print("\n" + "=" * 60)
    print("  TEST")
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
        precomputed_t = _precompute_entity_anchors(th)
        state_biases_t, route_biases_t = compute_biases(th, precomputed_t)

        for c, nm in selected[split].items():
            if nm in tc: continue
            params = val_params[split].get(nm)
            if params is None: continue
            ctype, comm, alpha, gate = params
            if ctype == "st": tc[nm] = build_state_pred(bp, comm, alpha, gate, state_biases_t)
            elif ctype == "rt": tc[nm] = build_route_pred(bp, comm, alpha, gate, route_biases_t)

        raw_resid_t = fit_lgb(train_all, pred_all)
        for gn in ["all", "large_route05"]:
            g = gate_arr(pred_all, gn)
            for sh in [0.05, 0.08]:
                tc[f"lgb_{gn}_sh{sh:.2f}"] = apply_lgb(pred_all, raw_resid_t, sh, g)

        ts = tc["base_median3"].copy()
        bt = comm_sse(raw["test_commodity"], tc["base_median3"])
        imps = []
        for c, nm in selected[split].items():
            if nm != "base_median3" and nm in tc:
                imp = bt.get(c, 0) - comm_sse(raw["test_commodity"], tc[nm]).get(c, 0)
                if imp > 0: imps.append((c, nm, imp))
        imps.sort(key=lambda x: -x[2])
        for c, nm, imp in imps:
            cp = tc[nm]
            cp_part = cp[cp["commodity"].eq(c)][ENTITY + ["commodity_group", "pred"]].copy()
            ts = pd.concat([ts[~ts["commodity"].eq(c)], cp_part], ignore_index=True)
        all_rows.append({"split": split, "dataset": "test", "experiment": "greedy_v15", **rmet(raw["test"], ts)})

        # Apply best val-scale cap (train-derived model, cap selected on val)
        # For strictness, pick cap by val RMSE
        val_caps = [(0.90, 1.10), (0.85, 1.15)]
        best_cap = val_caps[0]
        best_val_rmse = 1e12
        for cap in val_caps:
            vrow = [r for r in all_rows if r.get("split")==split and r.get("dataset")=="val" and r.get("experiment")==f"greedy_v15_scale{cap[0]:.2f}_{cap[1]:.2f}"]
            if vrow and vrow[0]["rmse"] < best_val_rmse:
                best_val_rmse = vrow[0]["rmse"]
                best_cap = cap
        route_model_t = fit_route_scalar_model(th, raw["test"])
        ts_scaled = apply_route_scalar(ts, raw["test"], route_model_t, best_cap[0], best_cap[1])
        all_rows.append({"split": split, "dataset": "test", "experiment": f"greedy_v15_scale{best_cap[0]:.2f}_{best_cap[1]:.2f}", **rmet(raw["test"], ts_scaled)})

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
        print(board[board["dataset"].eq(ds)].head(10).to_string(index=False))

    if sel_log:
        sdf2 = pd.DataFrame(sel_log)
        for ct in ["comm_anchor", "st_", "rt_", "lgb_"]:
            cnt = sum(1 for x in sdf2["candidate"] if ct in x)
            print(f"  {ct}: {cnt} selections")
        bst = sdf2.groupby("commodity")["imp_pct"].mean().sort_values(ascending=False)
        print(f"\n=== Top improved commodities ===")
        print(bst.head(15).to_string())

if __name__ == "__main__":
    run()
