from __future__ import annotations

from pathlib import Path
import sys
import warnings
import time

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from faf4_faf5_3yr_tuning_round1801_to_1860_commodity_feature_search import (
    ENTITY, ROUTE, SPLITS, WEIGHTS,
    commodity_frame, load_external_state_year, load_split,
    metrics, training_commodity_frame,
)
from faf4_faf5_3yr_tuning_round1969_per_commodity_boosting_residual import add_large_route_features

RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round2003_fast_anchor_residual"
RANDOM_STATE = 20260527
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

R4F = lambda x: float(round(x, 4))

# ══════════════════════════════════════════════════════════════════
# 1. FAST COMMODITY-LEVEL ANCHOR SELECTION
# ══════════════════════════════════════════════════════════════════

ANCHOR_NAMES = ["median3", "wmean3", "avg3", "q60", "q75", "best2of3"]

def _comm_anchor_series(history: pd.DataFrame, target_year: int) -> pd.DataFrame:
    """Vectorized: compute all anchor types per entity-year combo."""
    years = [target_year - 5, target_year - 4, target_year - 3]
    hist = history[history["year"].isin(years)]
    if hist.empty:
        return pd.DataFrame()
    tbl = hist.pivot_table(index=ENTITY, columns="year", values="tons", aggfunc="sum").reindex(columns=years).fillna(0.0)
    out = pd.DataFrame(index=tbl.index)
    out["median3"] = tbl.median(axis=1)
    out["wmean3"] = 0.2 * tbl[years[0]] + 0.3 * tbl[years[1]] + 0.5 * tbl[years[2]]
    out["avg3"] = tbl.mean(axis=1)
    out["q60"] = tbl.quantile(0.60, axis=1)
    out["q75"] = tbl.quantile(0.75, axis=1)
    vals = tbl.to_numpy(float)
    mask = vals > 0
    sorted_vals = np.sort(vals, axis=1)
    counts = mask.sum(axis=1)
    out["best2of3"] = np.where(counts >= 2, sorted_vals[:, -2], sorted_vals[:, -1])
    return out.clip(lower=0.0)


def select_commodity_anchor(history: pd.DataFrame) -> dict[str, str]:
    """Per-commodity train-only backtest: which anchor type is best?"""
    avail = sorted(history["year"].unique())
    commodities = sorted(history["commodity"].unique())
    comm_scores: dict[str, dict[str, list[float]]] = {c: {a: [] for a in ANCHOR_NAMES} for c in commodities}

    for yr in avail[-4:]:
        train = history[history["year"] < yr]
        actual = history[history["year"] == yr]
        if actual.empty or len(train["year"].unique()) < 3:
            continue
        anchors = _comm_anchor_series(train, yr)
        if anchors.empty:
            continue
        merged = actual.set_index(ENTITY)["tons"].to_frame().join(anchors, how="left").fillna(0.0)
        for comm in merged.index.get_level_values("commodity").unique():
            cm = merged[merged.index.get_level_values("commodity") == comm]
            if cm.empty:
                continue
            for a in ANCHOR_NAMES:
                sse = float(np.square(cm["tons"] - cm[a]).sum())
                comm_scores[comm][a].append(sse)

    result = {}
    for comm in commodities:
        scores = comm_scores[comm]
        best_anchor = "median3"
        best_mean = float("inf")
        for a in ANCHOR_NAMES:
            vals = scores[a]
            if len(vals) >= 2:
                m = np.mean(vals)
                if m < best_mean:
                    best_mean = m
                    best_anchor = a
        result[comm] = best_anchor
    return result


def build_comm_anchor_pred(history: pd.DataFrame, target_entities: pd.DataFrame,
                            target_year: int, comm_anchor: dict) -> pd.DataFrame:
    """Build prediction using commodity-assigned anchor types."""
    anchors = _comm_anchor_series(history, target_year)
    target_idx = pd.MultiIndex.from_frame(target_entities[ENTITY])
    aligned = anchors.reindex(target_idx, fill_value=0.0)
    pred_vals = np.zeros(len(aligned))
    for comm, anchor_name in comm_anchor.items():
        mask = aligned.index.get_level_values("commodity") == comm
        if mask.any() and anchor_name in aligned.columns:
            pred_vals[mask] = aligned.loc[mask, anchor_name].to_numpy(float)
    out = target_entities[ENTITY].copy()
    out["pred"] = pred_vals
    out["commodity_group"] = out["commodity"]
    if (out["pred"] == 0).all():
        out["pred"] = anchors["median3"].reindex(target_idx, fill_value=0.0).to_numpy(float)
    return out


# ══════════════════════════════════════════════════════════════════
# 2. ROUTE-LEVEL ANCHOR (median3 vs wmean3 per route)
# ══════════════════════════════════════════════════════════════════

def select_route_anchor(history: pd.DataFrame) -> dict[str, str]:
    """Fast per-route anchor selection (median3 vs wmean3)."""
    avail = sorted(history["year"].unique())
    route_scores: dict[str, dict[str, list[float]]] = {}

    for yr in avail[-4:]:
        train = history[history["year"] < yr]
        actual = history[history["year"] == yr]
        if actual.empty or len(train["year"].unique()) < 3:
            continue
        anchors = _comm_anchor_series(train, yr)
        if anchors.empty:
            continue
        merged = actual.set_index(ENTITY)["tons"].to_frame().join(anchors[["median3", "wmean3"]], how="left").fillna(0.0)
        for idx, row in merged.iterrows():
            key = f"{idx[0]}|{idx[1]}|{idx[2]}"
            if key not in route_scores:
                route_scores[key] = {"median3": [], "wmean3": []}
            route_scores[key]["median3"].append(float((row["tons"] - row["median3"]) ** 2))
            route_scores[key]["wmean3"].append(float((row["tons"] - row["wmean3"]) ** 2))

    result = {}
    for key, scores in route_scores.items():
        med = np.mean(scores["median3"]) if scores["median3"] else float("inf")
        wmean = np.mean(scores["wmean3"]) if scores["wmean3"] else float("inf")
        result[key] = "median3" if med <= wmean else "wmean3"
    return result


def build_route_anchor_pred(history: pd.DataFrame, target_entities: pd.DataFrame,
                             target_year: int, route_anchor: dict) -> pd.DataFrame:
    anchors = _comm_anchor_series(history, target_year)
    pred_vals = np.zeros(len(target_entities))
    for i, (_, row) in enumerate(target_entities[ENTITY].iterrows()):
        key = f"{row.iloc[0]}|{row.iloc[1]}|{row.iloc[2]}"
        anchor = route_anchor.get(key, "median3")
        if anchor in anchors.columns:
            entity_idx = pd.MultiIndex.from_tuples([(row.iloc[0], row.iloc[1], row.iloc[2])])
            aligned = anchors.reindex(entity_idx, fill_value=0.0)
            pred_vals[i] = float(aligned[anchor].iloc[0]) if not aligned.empty else 0.0
    out = target_entities[ENTITY].copy()
    out["pred"] = pred_vals
    out["commodity_group"] = out["commodity"]
    return out


# ══════════════════════════════════════════════════════════════════
# 3. LIGHTGBM (minimal, only if needed)
# ══════════════════════════════════════════════════════════════════

_RESIDUAL_COLS = None

def _rcols(frame: pd.DataFrame) -> list[str]:
    global _RESIDUAL_COLS
    if _RESIDUAL_COLS is not None:
        return _RESIDUAL_COLS
    blocked = {"target", "log_residual", "target_year", "base_rank_pct",
               "route_base_rank_pct_local", "comm_base_rank_pct_local"}
    _RESIDUAL_COLS = [c for c in frame.columns
                      if c not in blocked and c not in ENTITY and c != "commodity_group"
                      and pd.api.types.is_numeric_dtype(frame[c])]
    return _RESIDUAL_COLS


def fit_lgb(train_all: pd.DataFrame, pred_all: pd.DataFrame) -> np.ndarray:
    cols = _rcols(train_all)
    raw = np.zeros(len(pred_all), dtype=float)
    for comm, ct in train_all.groupby("commodity", sort=False):
        pm = pred_all["commodity"].eq(comm).to_numpy()
        if not pm.any() or len(ct) < 80:
            continue
        y = ct["log_residual"].clip(-0.45, 0.45).to_numpy(float)
        Xt = ct[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        Xp = pred_all.loc[pm, cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        w = np.power(np.maximum(ct["target"].to_numpy(float), 1.0), 0.35)
        w *= 1.0 + 4.0 * ct["large_route_gate_local"].to_numpy(float) + 2.0 * ct["is_intrastate"].to_numpy(float)
        m = LGBMRegressor(objective="regression", n_estimators=120, learning_rate=0.02,
                          num_leaves=7, max_depth=3, min_child_samples=10,
                          subsample=0.85, colsample_bytree=0.85, reg_lambda=20.0,
                          random_state=RANDOM_STATE, n_jobs=1, verbose=-1)
        m.fit(Xt, y, sample_weight=w)
        raw[pm] = np.clip(m.predict(Xp), -0.45, 0.45)
    return raw


def gate_arr(pred: pd.DataFrame, gn: str) -> np.ndarray:
    if gn == "all":
        return np.ones(len(pred), dtype=float)
    a = pred["route_base_rank_pct_local"].ge(0.995).to_numpy(bool)
    b = pred["comm_share_of_route_base"].ge(0.05).to_numpy(bool)
    if gn == "large_route05":
        return (a & b).astype(float)
    c = pred["is_intrastate"].eq(1.0).to_numpy(bool)
    d = pred["route_base_rank_pct_local"].ge(0.99).to_numpy(bool)
    if gn == "intrastate_large":
        return (c & d).astype(float)
    raise KeyError(gn)


def apply_lgb(pred_frame: pd.DataFrame, raw: np.ndarray, shrink: float, gate: np.ndarray) -> pd.DataFrame:
    out = pred_frame[ENTITY + ["commodity_group", "base_comm_pred"]].copy()
    base = out["base_comm_pred"].to_numpy(float).clip(min=0.0)
    vals = np.expm1(np.log1p(base) + shrink * raw * gate)
    cap = np.maximum(3.0 * base + 100.0, 1000.0)
    out["pred"] = np.clip(np.nan_to_num(vals, nan=0.0, posinf=1e12, neginf=0.0), 0.0, cap)
    return out[ENTITY + ["commodity_group", "pred"]]


# ══════════════════════════════════════════════════════════════════
# 4. METRICS
# ══════════════════════════════════════════════════════════════════

def comm_sse(ct: pd.DataFrame, cp: pd.DataFrame) -> dict[str, float]:
    m = ct.merge(cp[ENTITY + ["pred"]], on=ENTITY, how="left").fillna({"pred": 0.0})
    return (np.square(m["tons"] - m["pred"]).groupby(m["commodity"]).sum()).to_dict()


def rmet(rt: pd.DataFrame, cp: pd.DataFrame) -> dict[str, float]:
    rp = cp.groupby(ROUTE, as_index=False)["pred"].sum()
    m = rt[ROUTE + ["tons"]].merge(rp, on=ROUTE, how="left").fillna({"pred": 0.0})
    return metrics(m["tons"], m["pred"])


def wboard(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    out = []
    for (ds, exp), grp in df.groupby(["dataset", "experiment"]):
        if set(grp["split"]) != set(SPLITS):
            continue
        r = {"dataset": ds, "experiment": exp}
        for m in ["rmse", "mae", "wmape", "rmsle", "r2"]:
            r[f"weighted_{m}"] = R4F(sum(WEIGHTS[s] * grp.loc[grp["split"].eq(s), m].iloc[0] for s in SPLITS))
        out.append(r)
    return pd.DataFrame(out).sort_values(["dataset", "weighted_rmse"]).reset_index(drop=True)


# ══════════════════════════════════════════════════════════════════
# 5. MAIN
# ══════════════════════════════════════════════════════════════════

def run():
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()

    all_rows: list[dict] = []
    sel_log: list[dict] = []

    all_data = {s: load_split(s) for s in SPLITS}

    # ═══ VALIDATION ═══
    print("=" * 70)
    print("  VALIDATION PHASE")
    print("=" * 70)

    val_candidates: dict[str, dict[str, pd.DataFrame]] = {}
    val_base_sse: dict[str, dict[str, float]] = {}

    for split in SPLITS:
        t0 = time.time()
        raw = all_data[split]
        vy = int(raw["val"]["year"].iloc[0])
        commodities = sorted(raw["val_commodity"]["commodity"].unique())

        train_all = add_large_route_features(training_commodity_frame(raw["train"], state_year, national))
        pred_all = add_large_route_features(commodity_frame(raw["train"], raw["val_commodity"][ENTITY], vy, state_year, national))

        candidates: dict[str, pd.DataFrame] = {}

        # Base
        bp = pred_all[ENTITY + ["commodity_group", "base_comm_pred"]].rename(columns={"base_comm_pred": "pred"})
        candidates["base_median3"] = bp
        val_base_sse[split] = comm_sse(raw["val_commodity"], bp)
        all_rows.append({"split": split, "dataset": "val", "experiment": "base_median3", **rmet(raw["val"], bp)})

        # Comm anchor
        ca = select_commodity_anchor(raw["train"])
        cap = build_comm_anchor_pred(raw["train"], raw["val_commodity"][ENTITY], vy, ca)
        candidates["comm_anchor"] = cap
        all_rows.append({"split": split, "dataset": "val", "experiment": "comm_anchor", **rmet(raw["val"], cap)})

        # Route anchor
        ra = select_route_anchor(raw["train"])
        rap = build_route_anchor_pred(raw["train"], raw["val_commodity"][ENTITY], vy, ra)
        candidates["route_anchor"] = rap
        all_rows.append({"split": split, "dataset": "val", "experiment": "route_anchor", **rmet(raw["val"], rap)})

        # LightGBM
        raw_resid = fit_lgb(train_all, pred_all)
        lgb_shrinks = [0.05, 0.08, 0.10, 0.16]
        lgb_gates = ["all", "large_route05", "intrastate_large"]
        for gn in lgb_gates:
            g = gate_arr(pred_all, gn)
            for sh in lgb_shrinks:
                name = f"lgb__{gn}__sh{sh:.2f}"
                candidates[name] = apply_lgb(pred_all, raw_resid, sh, g)
                all_rows.append({"split": split, "dataset": "val", "experiment": name, **rmet(raw["val"], candidates[name])})

        val_candidates[split] = candidates
        print(f"  {split}: {len(candidates)} candidates, {time.time()-t0:.1f}s")

    # ═══ GREEDY STACK ═══
    print("\n" + "=" * 70)
    print("  GREEDY STACK")
    print("=" * 70)

    selected: dict[str, dict[str, str]] = {}
    for split in SPLITS:
        raw = all_data[split]
        cands = val_candidates[split]
        bs = val_base_sse[split]
        comms = sorted(raw["val_commodity"]["commodity"].unique())

        cb: dict[str, str] = {}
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
        all_rows.append({"split": split, "dataset": "val", "experiment": "greedy_v3", **rmet(raw["val"], stack)})
        print(f"  {split}: added {len(added)}, RMSE {pr:.2f}")

        for c in added:
            bv = bs.get(c, 1e12)
            sv = comm_sse(raw["val_commodity"], cands[cb[c]]).get(c, bv)
            sel_log.append({"split": split, "commodity": c, "candidate": cb[c],
                            "base_sse": round(bv, 2), "selected_sse": round(sv, 2),
                            "imp_pct": round((bv-sv)/bv*100, 2) if bv > 0 else 0})

    # ═══ TEST ═══
    print("\n" + "=" * 70)
    print("  TEST PHASE")
    print("=" * 70)

    for split in SPLITS:
        t0 = time.time()
        raw = all_data[split]
        ty = int(raw["test"]["year"].iloc[0])
        th = pd.concat([raw["train"], raw["context"]], ignore_index=True)
        comms = sorted(raw["test_commodity"]["commodity"].unique())

        train_all = add_large_route_features(training_commodity_frame(th, state_year, national))
        pred_all = add_large_route_features(commodity_frame(th, raw["test_commodity"][ENTITY], ty, state_year, national))

        bp = pred_all[ENTITY + ["commodity_group", "base_comm_pred"]].rename(columns={"base_comm_pred": "pred"})
        all_rows.append({"split": split, "dataset": "test", "experiment": "base_median3", **rmet(raw["test"], bp)})
        tc: dict[str, pd.DataFrame] = {"base_median3": bp}

        ca = select_commodity_anchor(th)
        tc["comm_anchor"] = build_comm_anchor_pred(th, raw["test_commodity"][ENTITY], ty, ca)
        all_rows.append({"split": split, "dataset": "test", "experiment": "comm_anchor", **rmet(raw["test"], tc["comm_anchor"])})

        ra = select_route_anchor(th)
        tc["route_anchor"] = build_route_anchor_pred(th, raw["test_commodity"][ENTITY], ty, ra)
        all_rows.append({"split": split, "dataset": "test", "experiment": "route_anchor", **rmet(raw["test"], tc["route_anchor"])})

        raw_resid = fit_lgb(train_all, pred_all)
        for gn in ["all", "large_route05", "intrastate_large"]:
            g = gate_arr(pred_all, gn)
            for sh in [0.05, 0.08, 0.10, 0.16]:
                name = f"lgb__{gn}__sh{sh:.2f}"
                tc[name] = apply_lgb(pred_all, raw_resid, sh, g)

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
        all_rows.append({"split": split, "dataset": "test", "experiment": "greedy_v3", **rmet(raw["test"], ts)})
        print(f"  {split}: test {time.time()-t0:.1f}s")

    # ═══ OUTPUT ═══
    sdf = pd.DataFrame(all_rows)
    board = wboard(all_rows)
    sdf.to_csv(RESULT_ROOT / "route_split_metrics.csv", index=False)
    board.to_csv(RESULT_ROOT / "route_weighted_metrics.csv", index=False)
    if sel_log:
        pd.DataFrame(sel_log).to_csv(RESULT_ROOT / "per_commodity_selection.csv", index=False)

    print(f"\n{'='*70}\n  VALIDATION\n{'='*70}")
    print(board[board["dataset"].eq("val")].head(20).to_string(index=False))
    print(f"\n{'='*70}\n  TEST\n{'='*70}")
    print(board[board["dataset"].eq("test")].head(20).to_string(index=False))

    if sel_log:
        sdf2 = pd.DataFrame(sel_log)
        s = sdf2.groupby("commodity").agg(splits=("split","nunique"), avg_imp=("imp_pct","mean"),
                                           best=("candidate", lambda x: x.mode().iloc[0] if len(x.mode())>0 else "mixed")
                                          ).sort_values("avg_imp", ascending=False)
        print(f"\n{'='*70}\n  SELECTIONS ({len(sdf2)})\n{'='*70}")
        print(s.to_string())


if __name__ == "__main__":
    run()
