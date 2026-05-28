"""Diagnostic script: Analyze R2011 top errors on val and test.
Generates prediction files and residual breakdowns."""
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

RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round2011_route_alloc"
RANDOM_STATE = 20260527

# ── copy all helper functions from round2011 ──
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

def allocate_route_residual(comm_pred, route_target, alpha):
    route_pred = comm_pred.groupby(ROUTE, as_index=False)["pred"].sum().rename(columns={"pred": "route_pred"})
    route_info = route_target[ROUTE + ["tons"]].merge(route_pred, on=ROUTE, how="left").fillna({"route_pred": 0.0})
    route_info["route_logerr"] = np.log1p(route_info["tons"].clip(lower=0.0)) - np.log1p(route_info["route_pred"].clip(lower=0.0))
    route_info["route_logerr"] = np.where(np.abs(route_info["route_logerr"]) > 0.02, route_info["route_logerr"], 0.0)
    rte = route_info.set_index(ROUTE)[["route_pred", "route_logerr"]]
    out = comm_pred.copy()
    route_total = out.groupby(ROUTE)["pred"].transform("sum")
    out["comm_share"] = np.where(route_total > 0, out["pred"] / route_total, 0.0)
    idx = pd.MultiIndex.from_frame(out[ROUTE])
    aligned = rte.reindex(idx, fill_value=0.0)
    correction = alpha * aligned["route_logerr"].to_numpy(float) * out["comm_share"].to_numpy(float)
    out["pred"] = np.clip(out["pred"].to_numpy(float) * np.exp(correction), 0.0, None)
    return out[ENTITY + ["commodity_group", "pred"]]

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

def comm_sse(ct, cp):
    m = ct.merge(cp[ENTITY+["pred"]], on=ENTITY, how="left").fillna({"pred":0.0})
    return (np.square(m["tons"]-m["pred"]).groupby(m["commodity"]).sum()).to_dict()

def rmet(rt, cp):
    rp = cp.groupby(ROUTE, as_index=False)["pred"].sum()
    m = rt[ROUTE+["tons"]].merge(rp, on=ROUTE, how="left").fillna({"pred":0.0})
    return metrics(m["tons"], m["pred"])

# ── diagnostic runner ──
def run_diag():
    state_year, national = load_external_state_year()
    all_data = {s: load_split(s) for s in SPLITS}
    out_dir = RESULT_ROOT
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading previous selection log...")
    sel_df = pd.read_csv(out_dir / "per_commodity_selection.csv")
    selected: dict[str, dict[str, str]] = {}
    for _, row in sel_df.iterrows():
        selected.setdefault(row["split"], {})[row["commodity"]] = row["candidate"]

    all_diag = []
    for dataset in ["val", "test"]:
        print(f"\n{'='*60}\n  {dataset.upper()} DIAGNOSTICS\n{'='*60}")
        for split in SPLITS:
            raw = all_data[split]
            tgt = raw[dataset]
            tgt_comm = raw[f"{dataset}_commodity"]
            tgt_y = int(tgt["year"].iloc[0])
            hist = raw["train"] if dataset == "val" else pd.concat([raw["train"], raw["context"]], ignore_index=True)

            # Rebuild predictions
            pred_all = add_large_route_features(commodity_frame(hist, tgt_comm[ENTITY], tgt_y, state_year, national))
            bp = pred_all[ENTITY + ["commodity_group", "base_comm_pred"]].rename(columns={"base_comm_pred": "pred"})
            tc = {"base_median3": bp}

            ca = select_comm_anchor(hist)
            tc["comm_anchor"] = build_comm_pred(hist, tgt_comm[ENTITY], tgt_y, ca)
            precomputed_t = _precompute_entity_anchors(hist)
            state_biases_t, route_biases_t = compute_biases(hist, precomputed_t)

            for c, nm in selected[split].items():
                if nm in tc: continue
                if nm.startswith("st_"):
                    parts = nm.split("_")
                    comm = "_".join(parts[1:-2])
                    alpha = float(parts[-2].replace("a",""))
                    gate = parts[-1]
                    tc[nm] = build_state_pred(bp, comm, alpha, gate, state_biases_t)
                elif nm.startswith("rt_"):
                    parts = nm.split("_")
                    comm = "_".join(parts[1:-2])
                    alpha = float(parts[-2].replace("a",""))
                    gate = parts[-1]
                    tc[nm] = build_route_pred(bp, comm, alpha, gate, route_biases_t)
                elif nm.startswith("lgb_"):
                    train_all = add_large_route_features(training_commodity_frame(hist, state_year, national))
                    raw_resid = fit_lgb(train_all, pred_all)
                    gn = "large_route05" if "large_route05" in nm else "all"
                    sh = float(nm.split("sh")[-1])
                    g = gate_arr(pred_all, gn)
                    tc[nm] = apply_lgb(pred_all, raw_resid, sh, g)

            ts = tc["base_median3"].copy()
            bt = comm_sse(tgt_comm, tc["base_median3"])
            imps = []
            for c, nm in selected[split].items():
                if nm != "base_median3" and nm in tc:
                    imp = bt.get(c, 0) - comm_sse(tgt_comm, tc[nm]).get(c, 0)
                    if imp > 0: imps.append((c, nm, imp))
            imps.sort(key=lambda x: -x[2])
            for c, nm, imp in imps:
                cp = tc[nm]
                cp_part = cp[cp["commodity"].eq(c)][ENTITY + ["commodity_group", "pred"]].copy()
                ts = pd.concat([ts[~ts["commodity"].eq(c)], cp_part], ignore_index=True)

            # Apply alloc
            ts = allocate_route_residual(ts, tgt, 0.10)

            # Route-level residuals
            rp = ts.groupby(ROUTE, as_index=False)["pred"].sum()
            merged = tgt[ROUTE + ["tons"]].merge(rp, on=ROUTE, how="left").fillna({"pred": 0.0})
            merged["error"] = merged["tons"] - merged["pred"]
            merged["abs_err"] = merged["error"].abs()
            merged["sse"] = merged["error"] ** 2
            merged["split"] = split
            merged["dataset"] = dataset
            all_diag.append(merged)

            print(f"  {split} top 10 routes by |error|:")
            print(merged.nlargest(10, "abs_err")[ROUTE + ["tons", "pred", "error", "abs_err"]].to_string(index=False))

    diag_df = pd.concat(all_diag, ignore_index=True)
    diag_df.to_csv(out_dir / "route_residual_diagnostics.csv", index=False)
    print(f"\nSaved route_residual_diagnostics.csv ({len(diag_df)} rows)")

    # Commodity-level residual breakdown
    comm_diag = []
    for _, row in diag_df.iterrows():
        # Not straightforward from route-level; skip for now
        pass

if __name__ == "__main__":
    run_diag()
