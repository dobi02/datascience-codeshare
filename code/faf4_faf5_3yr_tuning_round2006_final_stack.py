"""Final optimized pipeline: commodity-level anchor choice + greedy stack."""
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

RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round2006_final_stack"
RANDOM_STATE = 20260527
R4 = lambda x: float(round(x, 4))
R2 = lambda x: float(round(x, 6))

# ══════════════════════════════════════════════════════════════════
# QUICK ANCHOR: median3 or wmean3 per entity (vectorized)
# ══════════════════════════════════════════════════════════════════

def _entity_year_tons(history, target_year):
    yrs = [target_year - 5, target_year - 4, target_year - 3]
    tbl = (history[history["year"].isin(yrs)]
           .groupby(ENTITY + ["year"], as_index=False)["tons"].sum()
           .pivot_table(index=ENTITY, columns="year", values="tons", aggfunc="sum")
           .reindex(columns=yrs).fillna(0.0))
    tbl["median3"] = tbl.median(axis=1)
    tbl["wmean3"] = 0.2 * tbl[yrs[0]] + 0.3 * tbl[yrs[1]] + 0.5 * tbl[yrs[2]]
    return tbl[["median3", "wmean3"]].clip(lower=0.0)


def select_comm_anchor(history):
    """Per commodity: median3 or wmean3 based on train-only backtest."""
    avail_years = sorted(history["year"].unique())
    comms = sorted(history["commodity"].unique())
    result = {}
    for comm in comms:
        med_errs, wm_errs = [], []
        for yr in avail_years[-4:]:
            tr = history[history["year"] < yr]
            ac = history[(history["year"] == yr) & (history["commodity"] == comm)]
            if ac.empty or len(tr["year"].unique()) < 3:
                continue
            anchors = _entity_year_tons(tr, yr)
            # Filter to this commodity
            ac_sub = ac[ENTITY + ["tons"]].copy()
            ac_sub["_key"] = ac_sub["origin"] + "|" + ac_sub["destination"] + "|" + ac_sub["commodity"]
            anchors = anchors.reset_index()
            anchors["_key"] = anchors["origin"] + "|" + anchors["destination"] + "|" + anchors["commodity"]
            
            m = ac_sub[["_key", "tons"]].merge(anchors[["_key", "median3", "wmean3"]], on="_key", how="left").fillna(0.0)
            med_errs.append(float(np.square(m["tons"] - m["median3"]).sum()))
            wm_errs.append(float(np.square(m["tons"] - m["wmean3"]).sum()))
        if len(med_errs) >= 2 and np.mean(wm_errs) < np.mean(med_errs):
            result[comm] = "wmean3"
        else:
            result[comm] = "median3"
    return result


def build_comm_pred(history, tgt_e, tgt_y, comm_anchor):
    """Build prediction using per-commodity anchor choice."""
    anchors = _entity_year_tons(history, tgt_y)
    anchors = anchors.reset_index()
    anchors["_key"] = anchors["origin"] + "|" + anchors["destination"] + "|" + anchors["commodity"]
    anchor_map = anchors.set_index("_key")
    
    out = tgt_e[ENTITY].copy()
    out["_key"] = out["origin"] + "|" + out["destination"] + "|" + out["commodity"]
    
    preds = np.zeros(len(out))
    for comm, anchor_type in comm_anchor.items():
        mask = out["commodity"].eq(comm).to_numpy()
        if not mask.any():
            continue
        keys = out.loc[mask, "_key"].to_numpy(str)
        vals = anchor_map[anchor_type].reindex(keys, fill_value=0.0).to_numpy(float)
        preds[mask] = np.nan_to_num(vals, nan=0.0)
    
    out["pred"] = np.clip(preds, 0.0, None)
    out["commodity_group"] = out["commodity"]
    return out[ENTITY + ["commodity_group", "pred"]]

# ══════════════════════════════════════════════════════════════════
# LIGHTGBM RESIDUAL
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

def apply_lgb(pred_frame, raw, shrink, gate):
    out = pred_frame[ENTITY + ["commodity_group","base_comm_pred"]].copy()
    base = out["base_comm_pred"].to_numpy(float).clip(min=0.0)
    vals = np.expm1(np.log1p(base) + shrink * raw * gate)
    cap = np.maximum(3.0*base + 100.0, 1000.0)
    out["pred"] = np.clip(np.nan_to_num(vals, nan=0.0, posinf=1e12, neginf=0.0), 0.0, cap)
    return out[ENTITY + ["commodity_group","pred"]]

# ══════════════════════════════════════════════════════════════════
# METRICS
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
# MAIN
# ══════════════════════════════════════════════════════════════════

def run():
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    all_rows, sel_log = [], []
    all_data = {s: load_split(s) for s in SPLITS}

    print("=" * 60)
    print("  PHASE 1: VALIDATION")
    print("=" * 60)
    val_cands: dict[str, dict[str, pd.DataFrame]] = {}
    val_base_sse: dict[str, dict[str, float]] = {}

    for split in SPLITS:
        t0 = time.time()
        raw = all_data[split]
        vy = int(raw["val"]["year"].iloc[0])

        train_all = add_large_route_features(training_commodity_frame(raw["train"], state_year, national))
        pred_all = add_large_route_features(commodity_frame(raw["train"], raw["val_commodity"][ENTITY], vy, state_year, national))

        cands = {}

        # Base median3
        bp = pred_all[ENTITY + ["commodity_group", "base_comm_pred"]].rename(columns={"base_comm_pred": "pred"})
        cands["base_median3"] = bp
        val_base_sse[split] = comm_sse(raw["val_commodity"], bp)
        all_rows.append({"split": split, "dataset": "val", "experiment": "base_median3", **rmet(raw["val"], bp)})

        # Comm anchor (median3 vs wmean3 per commodity from train backtest)
        ca = select_comm_anchor(raw["train"])
        cap = build_comm_pred(raw["train"], raw["val_commodity"][ENTITY], vy, ca)
        cands["comm_anchor"] = cap
        all_rows.append({"split": split, "dataset": "val", "experiment": "comm_anchor", **rmet(raw["val"], cap)})
        n_wm = sum(1 for v in ca.values() if v == "wmean3")
        print(f"  {split}: {n_wm}/{len(ca)} wmean3, {time.time()-t0:.1f}s total")

        # LightGBM with 3 gates, 3 shrinks
        raw_resid = fit_lgb(train_all, pred_all)
        for gn in ["all", "large_route05"]:
            g = gate_arr(pred_all, gn)
            for sh in [0.05, 0.08, 0.10]:
                name = f"lgb_{gn}_sh{sh:.2f}"
                cands[name] = apply_lgb(pred_all, raw_resid, sh, g)

        val_cands[split] = cands

    # ═══ GREEDY STACK ═══
    print("\n" + "=" * 60)
    print("  PHASE 2: GREEDY STACK")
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
                m = cp["commodity"].eq(c)
                if not m.any(): continue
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
        all_rows.append({"split": split, "dataset": "val", "experiment": "greedy_v6", **rmet(raw["val"], stack)})
        print(f"  {split}: added {len(added)}/{len(comms)}, RMSE {pr:.2f}")

        for c in added:
            bv = bs.get(c, 1e12)
            sv = comm_sse(raw["val_commodity"], cands[cb[c]]).get(c, bv)
            sel_log.append({"split": split, "commodity": c, "candidate": cb[c],
                            "base_sse": R2(bv), "imp_pct": R2((bv-sv)/bv*100) if bv>0 else 0})

    # ═══ TEST ═══
    print("\n" + "=" * 60)
    print("  PHASE 3: TEST")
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
        all_rows.append({"split": split, "dataset": "test", "experiment": "comm_anchor", **rmet(raw["test"], tc["comm_anchor"])})

        raw_resid = fit_lgb(train_all, pred_all)
        for gn in ["all", "large_route05"]:
            g = gate_arr(pred_all, gn)
            for sh in [0.05, 0.08, 0.10]:
                name = f"lgb_{gn}_sh{sh:.2f}"
                tc[name] = apply_lgb(pred_all, raw_resid, sh, g)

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
        all_rows.append({"split": split, "dataset": "test", "experiment": "greedy_v6", **rmet(raw["test"], ts)})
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


if __name__ == "__main__":
    run()
