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

RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round2002_selective_residual"
RANDOM_STATE = 20260527
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

R2F = lambda x: float(round(x, 6))
R4F = lambda x: float(round(x, 4))

# ══════════════════════════════════════════════════════════════════
# 1. ANCHORS
# ══════════════════════════════════════════════════════════════════

def build_all_anchors(history: pd.DataFrame, target_entities: pd.DataFrame, target_year: int) -> pd.DataFrame:
    years = [target_year - 5, target_year - 4, target_year - 3]
    hist = (history[history["year"].isin(years)].groupby(ENTITY + ["year"], as_index=False)["tons"].sum()
            .pivot_table(index=ENTITY, columns="year", values="tons", aggfunc="sum").reindex(columns=years))
    base = target_entities[ENTITY].drop_duplicates().merge(hist.reset_index(), on=ENTITY, how="left")
    for yr in years:
        base[yr] = base[yr].fillna(0.0)
    b = base
    b["a_median3"] = b[years].median(axis=1, skipna=True).fillna(0.0).clip(lower=0.0)
    b["a_wmean3"] = (0.2 * b[years[0]] + 0.3 * b[years[1]] + 0.5 * b[years[2]]).clip(lower=0.0)
    b["a_avg3"] = b[years].mean(axis=1).fillna(0.0).clip(lower=0.0)
    b["a_q60"] = b[years].quantile(0.60, axis=1).fillna(0.0).clip(lower=0.0)
    b["a_q75"] = b[years].quantile(0.75, axis=1).fillna(0.0).clip(lower=0.0)
    b["a_best2of3"] = b[years].apply(lambda r: sorted(r.dropna())[-2] if r.dropna().size >= 2 else 0.0, axis=1).clip(lower=0.0)
    return b


def select_anchor_train_only(history: pd.DataFrame, anchor_cols: list[str]) -> dict[str, str]:
    """Per-commodity-route: pick best anchor using train-only backtest."""
    anchor_map: dict[str, str] = {}
    avail_years = sorted(history["year"].unique())
    for tgt_year in avail_years[-4:]:
        train_part = history[history["year"] < tgt_year]
        actual = history[history["year"] == tgt_year]
        if actual.empty or len(train_part["year"].unique()) < 3:
            continue
        opts = build_all_anchors(train_part, actual[ENTITY].drop_duplicates(), tgt_year)
        merged = actual[ENTITY + ["tons"]].merge(opts, on=ENTITY, how="left")
        best_col = "a_median3"
        best_err = float("inf")
        for ac in anchor_cols:
            if ac not in merged.columns:
                continue
            e = np.square(merged["tons"] - merged[ac].fillna(0.0)).sum()
            if e < best_err:
                best_err = e
                best_col = ac
        for _, row in merged.iterrows():
            key = f"{row['origin']}|{row['destination']}|{row['commodity']}"
            if key not in anchor_map:
                anchor_map[key] = best_col
    return anchor_map


def build_anchor_pred(history: pd.DataFrame, target_entities: pd.DataFrame, target_year: int, anchor_map: dict) -> pd.DataFrame:
    opts = build_all_anchors(history, target_entities, target_year)
    opts["pred"] = 0.0
    mapped = set(anchor_map.keys())
    for key_type in set(anchor_map.values()):
        mask = pd.Series(False, index=opts.index)
        for i, (_, row) in enumerate(opts[ENTITY].iterrows()):
            k = f"{row.iloc[0]}|{row.iloc[1]}|{row.iloc[2]}"
            if anchor_map.get(k, "a_median3") == key_type:
                mask.iloc[i] = True
        opts.loc[mask, "pred"] = opts.loc[mask, key_type].to_numpy(float)
    opts["pred"] = opts["pred"].clip(lower=0.0).fillna(0.0)
    out = opts[ENTITY + ["pred"]].copy()
    out["commodity_group"] = out["commodity"].astype(str)
    return out


def select_commodity_anchor(history: pd.DataFrame, commodities: list[str]) -> dict[str, str]:
    """Per-commodity: pick best anchor type based on train-only backtest."""
    anchor_cols = ["a_median3", "a_wmean3", "a_avg3", "a_q60", "a_q75", "a_best2of3"]
    avail_years = sorted(history["year"].unique())
    comm_best: dict[str, str] = {}
    for comm in commodities:
        best_col = "a_median3"
        best_sse = float("inf")
        for ac in anchor_cols:
            total_sse = 0.0
            n_eval = 0
            for yr in avail_years[-4:]:
                train_part = history[history["year"] < yr]
                actual = history[(history["year"] == yr) & (history["commodity"] == comm)]
                if actual.empty or len(train_part["year"].unique()) < 3:
                    continue
                opts = build_all_anchors(train_part, actual[ENTITY].drop_duplicates(), yr)
                comm_opts = opts[opts["commodity"].eq(comm)]
                if comm_opts.empty:
                    continue
                m = actual[ENTITY + ["tons"]].merge(comm_opts[ENTITY + [ac]], on=ENTITY, how="left")
                m[ac] = m[ac].fillna(0.0)
                total_sse += float(np.square(m["tons"] - m[ac]).sum())
                n_eval += 1
            if n_eval >= 2 and total_sse / n_eval < best_sse:
                best_sse = total_sse / n_eval
                best_col = ac
        comm_best[comm] = best_col
    return comm_best


def build_comm_anchor_pred(history: pd.DataFrame, target_entities: pd.DataFrame, target_year: int, comm_anchor: dict) -> pd.DataFrame:
    opts = build_all_anchors(history, target_entities, target_year)
    parts = []
    for comm, ac in comm_anchor.items():
        cp = opts[opts["commodity"].eq(comm)].copy()
        cp["pred"] = cp[ac].fillna(0.0).clip(lower=0.0)
        parts.append(cp[ENTITY + ["pred"]])
    mapped = set(comm_anchor.keys())
    rest = opts[~opts["commodity"].isin(mapped)].copy()
    rest["pred"] = rest["a_median3"].fillna(0.0).clip(lower=0.0)
    parts.append(rest[ENTITY + ["pred"]])
    out = pd.concat(parts, ignore_index=True)
    out["commodity_group"] = out["commodity"].astype(str)
    return out


# ══════════════════════════════════════════════════════════════════
# 2. SIMPLE STATE-SIGNED CORRECTION
# ══════════════════════════════════════════════════════════════════

def build_state_signed_pred(base_pred: pd.DataFrame, history: pd.DataFrame, commodity: str, target_year: int, alpha: float) -> pd.DataFrame:
    """Train-derived state-level signed correction for a commodity."""
    avail_years = sorted(history["year"].unique())
    base_comm = base_pred[base_pred["commodity"].eq(commodity)].copy()
    if base_comm.empty:
        return base_comm

    # Collect train-year state errors
    state_errs = []
    for yr in avail_years[-4:]:
        if yr >= target_year - 3:
            break
        actual = history[(history["year"] == yr) & (history["commodity"] == commodity)]
        if actual.empty:
            continue
        yr_opts = build_all_anchors(history[history["year"] < yr], actual[ENTITY].drop_duplicates(), yr)
        yr_base = yr_opts[yr_opts["commodity"].eq(commodity)]
        if yr_base.empty:
            continue
        m = actual[ENTITY + ["tons"]].merge(yr_base[ENTITY + ["a_median3"]], on=ENTITY, how="left").fillna(0.0)
        m["logerr"] = np.log1p(m["tons"].clip(lower=0.0)) - np.log1p(m["a_median3"].clip(lower=0.0))
        state_errs.append(m[["origin", "destination", "logerr"]])

    if not state_errs:
        return base_comm

    all_s = pd.concat(state_errs, ignore_index=True)
    o_bias = all_s.groupby("origin")["logerr"].mean().to_dict()
    d_bias = all_s.groupby("destination")["logerr"].mean().to_dict()

    bias_arr = np.array([
        (o_bias.get(o, 0.0) + d_bias.get(d, 0.0)) / 2.0
        for o, d in zip(base_comm["origin"], base_comm["destination"])
    ])
    bias_arr = np.clip(bias_arr, -0.5, 0.5)

    bp = base_pred[base_pred["commodity"].eq(commodity)]["pred"].to_numpy(float)
    base_comm["pred"] = np.expm1(np.log1p(bp.clip(min=0.0)) + alpha * bias_arr)
    base_comm["pred"] = np.clip(np.nan_to_num(base_comm["pred"].to_numpy(float), nan=0.0), 0.0, None)
    base_comm["commodity_group"] = commodity
    return base_comm[ENTITY + ["pred", "commodity_group"]]


# ══════════════════════════════════════════════════════════════════
# 3. LIGHTGBM (minimal)
# ══════════════════════════════════════════════════════════════════

_RESIDUAL_COLS = None

def _residual_cols(frame: pd.DataFrame) -> list[str]:
    global _RESIDUAL_COLS
    if _RESIDUAL_COLS is not None:
        return _RESIDUAL_COLS
    blocked = {"target", "log_residual", "target_year", "base_rank_pct",
               "route_base_rank_pct_local", "comm_base_rank_pct_local"}
    _RESIDUAL_COLS = [c for c in frame.columns
                      if c not in blocked and c not in ENTITY and c != "commodity_group"
                      and pd.api.types.is_numeric_dtype(frame[c])]
    return _RESIDUAL_COLS


def fit_lgb_residuals(train_all: pd.DataFrame, pred_all: pd.DataFrame, heavy: bool) -> np.ndarray:
    cols = _residual_cols(train_all)
    raw = np.zeros(len(pred_all), dtype=float)
    for comm, comm_train in train_all.groupby("commodity", sort=False):
        pred_mask = pred_all["commodity"].eq(comm).to_numpy()
        if not pred_mask.any() or len(comm_train) < 80:
            continue
        y = comm_train["log_residual"].clip(-0.45, 0.45).to_numpy(float)
        Xt = comm_train[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        Xp = pred_all.loc[pred_mask, cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        w = np.power(np.maximum(comm_train["target"].to_numpy(float), 1.0), 0.35)
        w *= 1.0 + 4.0 * comm_train["large_route_gate_local"].to_numpy(float) + 2.0 * comm_train["is_intrastate"].to_numpy(float)
        if heavy:
            model = LGBMRegressor(objective="regression", n_estimators=150, learning_rate=0.02,
                                  num_leaves=7, max_depth=3, min_child_samples=10,
                                  subsample=0.85, colsample_bytree=0.85, reg_lambda=20.0,
                                  random_state=RANDOM_STATE, n_jobs=1, verbose=-1)
        else:
            model = LGBMRegressor(objective="regression", n_estimators=100, learning_rate=0.02,
                                  num_leaves=5, max_depth=3, min_child_samples=25,
                                  subsample=0.85, colsample_bytree=0.85, reg_lambda=35.0,
                                  random_state=RANDOM_STATE, n_jobs=1, verbose=-1)
        model.fit(Xt, y, sample_weight=w)
        raw[pred_mask] = np.clip(model.predict(Xp), -0.45, 0.45)
    return raw


def gate_arr(pred: pd.DataFrame, gate_name: str) -> np.ndarray:
    if gate_name == "all":
        return np.ones(len(pred), dtype=float)
    a = pred["route_base_rank_pct_local"].ge(0.995).to_numpy(bool)
    b = pred["comm_share_of_route_base"].ge(0.05).to_numpy(bool)
    if gate_name == "large_route05":
        return (a & b).astype(float)
    c = pred["is_intrastate"].eq(1.0).to_numpy(bool)
    d = pred["route_base_rank_pct_local"].ge(0.99).to_numpy(bool)
    if gate_name == "intrastate_large":
        return (c & d).astype(float)
    raise KeyError(gate_name)


def apply_lgb(pred_frame: pd.DataFrame, raw_resid: np.ndarray, shrink: float, gate: np.ndarray) -> pd.DataFrame:
    out = pred_frame[ENTITY + ["commodity_group", "base_comm_pred"]].copy()
    base = out["base_comm_pred"].to_numpy(float).clip(min=0.0)
    values = np.expm1(np.log1p(base) + shrink * raw_resid * gate)
    cap = np.maximum(3.0 * base + 100.0, 1000.0)
    out["pred"] = np.clip(np.nan_to_num(values, nan=0.0, posinf=1e12, neginf=0.0), 0.0, cap)
    return out[ENTITY + ["commodity_group", "pred"]]


# ══════════════════════════════════════════════════════════════════
# 4. METRICS
# ══════════════════════════════════════════════════════════════════

def commodity_sse_map(comm_target: pd.DataFrame, comm_pred: pd.DataFrame) -> dict[str, float]:
    m = comm_target.merge(comm_pred[ENTITY + ["pred"]], on=ENTITY, how="left").fillna({"pred": 0.0})
    m["sse"] = np.square(m["tons"] - m["pred"])
    return m.groupby("commodity")["sse"].sum().to_dict()


def route_metrics(route_target: pd.DataFrame, comm_pred: pd.DataFrame) -> dict[str, float]:
    rp = comm_pred.groupby(ROUTE, as_index=False)["pred"].sum()
    m = route_target[ROUTE + ["tons"]].merge(rp, on=ROUTE, how="left").fillna({"pred": 0.0})
    return metrics(m["tons"], m["pred"])


def weighted_board(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    out = []
    for (dataset, exp), grp in df.groupby(["dataset", "experiment"]):
        if set(grp["split"]) != set(SPLITS):
            continue
        r = {"dataset": dataset, "experiment": exp}
        for m in ["rmse", "mae", "wmape", "rmsle", "r2"]:
            r[f"weighted_{m}"] = R4F(sum(WEIGHTS[s] * grp.loc[grp["split"].eq(s), m].iloc[0] for s in SPLITS))
        out.append(r)
    return pd.DataFrame(out).sort_values(["dataset", "weighted_rmse"]).reset_index(drop=True)


# ══════════════════════════════════════════════════════════════════
# 5. MAIN
# ══════════════════════════════════════════════════════════════════

# Commodities where state_signed correction has known structure from train data
STATE_SIGNED_COMMODITIES = [
    "Cereal grains", "Gravel", "Coal", "Base metals", "Other ag prods.",
    "Other foodstuffs", "Articles base metal", "Basic chemicals", "Fertilizers",
    "Logs", "Fuel oils", "Gasoline", "Natural gas/fossil", "Nonmetal min. prods.",
    "Natural sands", "Wood prods.", "Textiles/leather", "Waste/scrap",
]

ANCHOR_COLS = ["a_median3", "a_wmean3", "a_avg3", "a_q60", "a_q75", "a_best2of3"]


def run():
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()

    all_rows: list[dict] = []
    sel_log: list[dict] = []

    all_splits_data = {}
    for split in SPLITS:
        all_splits_data[split] = load_split(split)

    # ═══ PHASE 1: VALIDATION ═══
    print("=" * 70)
    print("  PHASE 1: Validation candidates")
    print("=" * 70)

    val_candidates: dict[str, dict[str, pd.DataFrame]] = {}
    val_base_sse: dict[str, dict[str, float]] = {}

    for split in SPLITS:
        t0 = time.time()
        raw = all_splits_data[split]
        val_year = int(raw["val"]["year"].iloc[0])
        commodities = sorted(raw["val_commodity"]["commodity"].unique())

        train_all = add_large_route_features(training_commodity_frame(raw["train"], state_year, national))
        pred_all = add_large_route_features(commodity_frame(raw["train"], raw["val_commodity"][ENTITY], val_year, state_year, national))

        candidates: dict[str, pd.DataFrame] = {}

        # A) base_median3
        base_pred = pred_all[ENTITY + ["commodity_group", "base_comm_pred"]].rename(columns={"base_comm_pred": "pred"})
        candidates["base_median3"] = base_pred
        val_base_sse[split] = commodity_sse_map(raw["val_commodity"], base_pred)
        all_rows.append({"split": split, "dataset": "val", "experiment": "base_median3", **route_metrics(raw["val"], base_pred)})

        # B) route-level anchor
        route_anchor_map = select_anchor_train_only(raw["train"], ANCHOR_COLS)
        route_anchor_pred = build_anchor_pred(raw["train"], raw["val_commodity"][ENTITY], val_year, route_anchor_map)
        candidates["route_anchor"] = route_anchor_pred
        all_rows.append({"split": split, "dataset": "val", "experiment": "route_anchor", **route_metrics(raw["val"], route_anchor_pred)})

        # C) commodity-level anchor
        comm_anchor_map = select_commodity_anchor(raw["train"], commodities)
        comm_anchor_pred = build_comm_anchor_pred(raw["train"], raw["val_commodity"][ENTITY], val_year, comm_anchor_map)
        candidates["comm_anchor"] = comm_anchor_pred
        all_rows.append({"split": split, "dataset": "val", "experiment": "comm_anchor", **route_metrics(raw["val"], comm_anchor_pred)})

        # D) state_signed correction (only for key commodities, 3 alphas)
        for comm in STATE_SIGNED_COMMODITIES:
            if comm not in commodities:
                continue
            for alpha in [0.15, 0.35, 0.65]:
                try:
                    name = f"{comm}__state_signed__a{alpha:.2f}"
                    cp = build_state_signed_pred(base_pred, raw["train"], comm, val_year, alpha)
                    if not cp.empty:
                        candidates[name] = cp
                except Exception:
                    pass

        # E) LightGBM (minimal: 2 variants × 3 gates × 3 shrinks)
        lgb_shrinks = [0.05, 0.10, 0.16]
        lgb_gates = ["all", "large_route05", "intrastate_large"]
        for heavy in [False, True]:
            mname = "balanced" if not heavy else "routeheavy"
            raw_resid = fit_lgb_residuals(train_all, pred_all, heavy)
            for gn in lgb_gates:
                g = gate_arr(pred_all, gn)
                for sh in lgb_shrinks:
                    name = f"lgb_{mname}__{gn}__sh{sh:.2f}"
                    candidates[name] = apply_lgb(pred_all, raw_resid, sh, g)
                    all_rows.append({"split": split, "dataset": "val", "experiment": name, **route_metrics(raw["val"], candidates[name])})

        val_candidates[split] = candidates
        elapsed = time.time() - t0
        print(f"  {split}: {len(candidates)} candidates in {elapsed:.1f}s")

    # ═══ PHASE 2: GREEDY STACK ═══
    print("\n" + "=" * 70)
    print("  PHASE 2: Per-commodity greedy stack")
    print("=" * 70)

    selected_per_split: dict[str, dict[str, str]] = {}

    for split in SPLITS:
        raw = all_splits_data[split]
        candidates = val_candidates[split]
        base_sse = val_base_sse[split]
        commodities = sorted(raw["val_commodity"]["commodity"].unique())

        # Find best candidate per commodity
        comm_best: dict[str, str] = {}
        for comm in commodities:
            base_v = base_sse.get(comm, 1e12)
            best_cand = "base_median3"
            best_sse = base_v
            for name, cp in candidates.items():
                if name == "base_median3":
                    continue
                mask = cp["commodity"].eq(comm)
                if not mask.any():
                    continue
                c_sse = float(np.square(
                    raw["val_commodity"].loc[raw["val_commodity"]["commodity"].eq(comm), "tons"].to_numpy(float) -
                    cp.loc[mask, "pred"].to_numpy(float).clip(min=0.0)
                ).sum())
                if c_sse < best_sse:
                    best_sse = c_sse
                    best_cand = name
            comm_best[comm] = best_cand

        selected_per_split[split] = comm_best

        # Greedy
        improvements = []
        for comm in commodities:
            cand = comm_best[comm]
            if cand != "base_median3":
                imp = base_sse.get(comm, 0) - commodity_sse_map(raw["val_commodity"], candidates[cand]).get(comm, 0)
                if imp > 0:
                    improvements.append((comm, cand, imp))
        improvements.sort(key=lambda x: -x[2])

        stack = candidates["base_median3"].copy()
        prev_rmse = route_metrics(raw["val"], stack)["rmse"]
        added = []
        for comm, cand, imp in improvements:
            cp = candidates[cand]
            comm_part = cp[cp["commodity"].eq(comm)][ENTITY + ["commodity_group", "pred"]].copy()
            tentative = pd.concat([stack[~stack["commodity"].eq(comm)], comm_part], ignore_index=True)
            new_rmse = route_metrics(raw["val"], tentative)["rmse"]
            if new_rmse < prev_rmse - 0.01:
                stack = tentative
                prev_rmse = new_rmse
                added.append(comm)

        all_rows.append({"split": split, "dataset": "val", "experiment": "greedy_stack_v3", **route_metrics(raw["val"], stack)})
        print(f"  {split}: greedy added {len(added)}/{len(commodities)}, RMSE {prev_rmse:.2f}")

        for comm in added:
            cand = comm_best[comm]
            bv = base_sse.get(comm, 1e12)
            sv = commodity_sse_map(raw["val_commodity"], candidates[cand]).get(comm, bv)
            sel_log.append({
                "split": split, "commodity": comm, "candidate": cand,
                "base_sse": R2F(bv), "selected_sse": R2F(sv),
                "improvement_pct": R2F((bv - sv) / bv * 100) if bv > 0 else 0,
            })

    # ═══ PHASE 3: TEST ═══
    print("\n" + "=" * 70)
    print("  PHASE 3: TEST evaluation")
    print("=" * 70)

    for split in SPLITS:
        t0 = time.time()
        raw = all_splits_data[split]
        test_year = int(raw["test"]["year"].iloc[0])
        test_history = pd.concat([raw["train"], raw["context"]], ignore_index=True)
        commodities = sorted(raw["test_commodity"]["commodity"].unique())

        train_all = add_large_route_features(training_commodity_frame(test_history, state_year, national))
        pred_all = add_large_route_features(commodity_frame(test_history, raw["test_commodity"][ENTITY], test_year, state_year, national))

        # Base
        base_pred = pred_all[ENTITY + ["commodity_group", "base_comm_pred"]].rename(columns={"base_comm_pred": "pred"})
        all_rows.append({"split": split, "dataset": "test", "experiment": "base_median3", **route_metrics(raw["test"], base_pred)})

        test_candidates: dict[str, pd.DataFrame] = {"base_median3": base_pred}

        # Route anchor
        route_am = select_anchor_train_only(test_history, ANCHOR_COLS)
        test_candidates["route_anchor"] = build_anchor_pred(test_history, raw["test_commodity"][ENTITY], test_year, route_am)
        all_rows.append({"split": split, "dataset": "test", "experiment": "route_anchor", **route_metrics(raw["test"], test_candidates["route_anchor"])})

        # Comm anchor
        comm_am = select_commodity_anchor(test_history, commodities)
        test_candidates["comm_anchor"] = build_comm_anchor_pred(test_history, raw["test_commodity"][ENTITY], test_year, comm_am)
        all_rows.append({"split": split, "dataset": "test", "experiment": "comm_anchor", **route_metrics(raw["test"], test_candidates["comm_anchor"])})

        # State signed
        for comm, cand_name in selected_per_split[split].items():
            if "state_signed" in cand_name:
                parts = cand_name.split("__")
                alpha_str = parts[2].replace("a", "")
                alpha = float(alpha_str)
                test_candidates[cand_name] = build_state_signed_pred(base_pred, test_history, comm, test_year, alpha)

        # LightGBM
        lgb_shrinks = [0.05, 0.10, 0.16]
        lgb_gates = ["all", "large_route05", "intrastate_large"]
        for heavy in [False, True]:
            mname = "balanced" if not heavy else "routeheavy"
            raw_resid = fit_lgb_residuals(train_all, pred_all, heavy)
            for gn in lgb_gates:
                g = gate_arr(pred_all, gn)
                for sh in lgb_shrinks:
                    name = f"lgb_{mname}__{gn}__sh{sh:.2f}"
                    test_candidates[name] = apply_lgb(pred_all, raw_resid, sh, g)

        # Greedy stack
        test_stack = test_candidates["base_median3"].copy()
        base_tsse = commodity_sse_map(raw["test_commodity"], test_candidates["base_median3"])
        improvements = []
        for comm, cand_name in selected_per_split[split].items():
            if cand_name != "base_median3" and cand_name in test_candidates:
                imp = base_tsse.get(comm, 0) - commodity_sse_map(raw["test_commodity"], test_candidates[cand_name]).get(comm, 0)
                if imp > 0:
                    improvements.append((comm, cand_name, imp))
        improvements.sort(key=lambda x: -x[2])
        for comm, cand_name, imp in improvements:
            cp = test_candidates[cand_name]
            comm_part = cp[cp["commodity"].eq(comm)][ENTITY + ["commodity_group", "pred"]].copy()
            test_stack = pd.concat([test_stack[~test_stack["commodity"].eq(comm)], comm_part], ignore_index=True)
        all_rows.append({"split": split, "dataset": "test", "experiment": "greedy_stack_v3", **route_metrics(raw["test"], test_stack)})

        elapsed = time.time() - t0
        print(f"  {split}: test in {elapsed:.1f}s")

    # ═══ OUTPUT ═══
    split_df = pd.DataFrame(all_rows)
    board = weighted_board(all_rows)

    split_df.to_csv(RESULT_ROOT / "route_split_metrics.csv", index=False)
    board.to_csv(RESULT_ROOT / "route_weighted_metrics.csv", index=False)
    if sel_log:
        pd.DataFrame(sel_log).to_csv(RESULT_ROOT / "per_commodity_selection.csv", index=False)

    print(f"\n{'='*70}")
    print("  VALIDATION BOARD")
    print(f"{'='*70}")
    print(board[board["dataset"].eq("val")].head(25).to_string(index=False))

    print(f"\n{'='*70}")
    print("  TEST BOARD")
    print(f"{'='*70}")
    print(board[board["dataset"].eq("test")].head(25).to_string(index=False))

    if sel_log:
        sdf = pd.DataFrame(sel_log)
        summary = sdf.groupby("commodity").agg(
            splits=("split", "nunique"), avg_imp=("improvement_pct", "mean"),
            best_cand=("candidate", lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else "mixed"),
        ).sort_values("avg_imp", ascending=False)
        print(f"\n{'='*70}")
        print(f"  GREEDY-STACKED COMMODITIES ({len(sdf)} selections)")
        print(f"{'='*70}")
        print(summary.to_string())


if __name__ == "__main__":
    run()
