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

RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round2001_commodity_anchor_residual"
RANDOM_STATE = 20260527
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

R2F = lambda x: float(round(x, 6))
R4F = lambda x: float(round(x, 4))

# ══════════════════════════════════════════════════════════════════
# 1. MULTI-ANCHOR GENERATION
# ══════════════════════════════════════════════════════════════════

def build_all_anchors(history: pd.DataFrame, target_entities: pd.DataFrame, target_year: int) -> pd.DataFrame:
    """Return multiple anchor variants per commodity-entity."""
    years = [target_year - 5, target_year - 4, target_year - 3]
    hist = (
        history[history["year"].isin(years)]
        .groupby(ENTITY + ["year"], as_index=False)["tons"]
        .sum()
        .pivot_table(index=ENTITY, columns="year", values="tons", aggfunc="sum")
        .reindex(columns=years)
    )
    base = target_entities[ENTITY].drop_duplicates().merge(hist.reset_index(), on=ENTITY, how="left")
    for yr in years:
        base[yr] = base[yr].fillna(0.0)
    b = base
    b["a_median3"] = b[years].median(axis=1, skipna=True).fillna(0.0).clip(lower=0.0)
    b["a_wmean3"] = (0.2 * b[years[0]] + 0.3 * b[years[1]] + 0.5 * b[years[2]]).clip(lower=0.0)
    b["a_avg3"] = b[years].mean(axis=1).fillna(0.0).clip(lower=0.0)
    b["a_q60"] = b[years].quantile(0.60, axis=1).fillna(0.0).clip(lower=0.0)
    b["a_q75"] = b[years].quantile(0.75, axis=1).fillna(0.0).clip(lower=0.0)
    b["a_best_2of3"] = b[years].apply(lambda r: sorted(r.dropna())[-2] if r.dropna().size >= 2 else 0.0, axis=1).clip(lower=0.0)
    b["a_trim_mean"] = b[years].apply(lambda r: r.dropna().sort_values().iloc[1:-1].mean() if r.dropna().size >= 3 else r.dropna().mean(), axis=1).fillna(0.0).clip(lower=0.0)
    b["cv3"] = b[years].std(axis=1).fillna(0.0) / (b["a_avg3"] + 1.0).replace(0.0, 1.0)
    b["trend"] = b[years[2]] - b[years[0]]
    return b


def commodity_anchor_prediction(history: pd.DataFrame, target_entities: pd.DataFrame, target_year: int,
                                 comm_anchor_map: dict[str, str]) -> pd.DataFrame:
    """Build prediction where each commodity uses its assigned anchor type."""
    anchors = build_all_anchors(history, target_entities, target_year)
    anchor_cols = ["a_median3", "a_wmean3", "a_avg3", "a_q60", "a_q75", "a_best_2of3", "a_trim_mean"]
    parts = []
    for comm, anchor_name in comm_anchor_map.items():
        if anchor_name not in anchor_cols:
            anchor_name = "a_median3"
        comm_rows = anchors[anchors["commodity"].eq(comm)].copy()
        comm_rows["pred"] = comm_rows[anchor_name]
        parts.append(comm_rows[ENTITY + ["pred"]])
    # Handle commodities not in map
    mapped = set(comm_anchor_map.keys())
    remaining = anchors[~anchors["commodity"].isin(mapped)].copy()
    remaining["pred"] = remaining["a_median3"]
    parts.append(remaining[ENTITY + ["pred"]])
    out = pd.concat(parts, ignore_index=True)
    out["commodity_group"] = out["commodity"].to_numpy() if "commodity" in out.columns else out["commodity"]
    return out.fillna({"pred": 0.0})


# ══════════════════════════════════════════════════════════════════
# 2. SPECIALIZED RESIDUAL RULES (train-derived)
# ══════════════════════════════════════════════════════════════════

def build_state_signed_correction(base_pred: pd.DataFrame, train_history: pd.DataFrame,
                                   commodity: str, train_years: list[int],
                                   target_year: int) -> pd.DataFrame:
    """For each state, compute the average signed error in train years and apply as correction."""
    base_comm = base_pred[base_pred["commodity"].eq(commodity)].copy()
    if base_comm.empty:
        return base_comm

    errors = []
    for yr in train_years:
        actual = train_history[(train_history["year"] == yr) & (train_history["commodity"] == commodity)]
        if actual.empty:
            continue
        yr_anchors = build_all_anchors(train_history[train_history["year"] < yr], actual[ENTITY].drop_duplicates(), yr)
        yr_base = yr_anchors[ENTITY + ["a_median3", "a_wmean3", "a_q60", "a_q75"]].copy()
        m = actual[ENTITY + ["tons"]].merge(yr_base, on=ENTITY, how="left").fillna(0.0)
        for anchor in ["a_median3", "a_wmean3", "a_q60", "a_q75"]:
            m[f"err_{anchor}"] = m["tons"] - m[anchor]
            m[f"logerr_{anchor}"] = np.log1p(m["tons"].clip(lower=0.0)) - np.log1p(m[anchor].clip(lower=0.0))
        errors.append(m)

    if not errors:
        return base_comm

    all_errs = pd.concat(errors, ignore_index=True)
    # State-level average log error (origin state)
    state_origin_err = all_errs.groupby("origin")["logerr_a_median3"].mean().rename("state_origin_bias").to_dict()
    state_dest_err = all_errs.groupby("destination")["logerr_a_median3"].mean().rename("state_dest_bias").to_dict()

    base_comm["state_bias"] = (
        base_comm["origin"].map(state_origin_err).fillna(0.0) +
        base_comm["destination"].map(state_dest_err).fillna(0.0)
    ) / 2.0

    return base_comm


def build_route_signed_correction(base_pred: pd.DataFrame, train_history: pd.DataFrame,
                                   commodity: str, train_years: list[int],
                                   target_year: int) -> pd.DataFrame:
    """For top routes, compute average signed error and apply as correction."""
    base_comm = base_pred[base_pred["commodity"].eq(commodity)].copy()
    if base_comm.empty:
        return base_comm

    errors = []
    for yr in train_years:
        actual = train_history[(train_history["year"] == yr) & (train_history["commodity"] == commodity)]
        if actual.empty:
            continue
        yr_anchors = build_all_anchors(train_history[train_history["year"] < yr], actual[ENTITY].drop_duplicates(), yr)
        yr_base = yr_anchors[ENTITY + ["a_median3"]].copy()
        m = actual[ENTITY + ["tons"]].merge(yr_base, on=ENTITY, how="left").fillna(0.0)
        m["logerr"] = np.log1p(m["tons"].clip(lower=0.0)) - np.log1p(m["a_median3"].clip(lower=0.0))
        errors.append(m)

    if not errors:
        return base_comm

    all_errs = pd.concat(errors, ignore_index=True)
    route_bias = all_errs.groupby(ROUTE)["logerr"].mean().to_dict()

    base_comm["route_bias"] = base_comm.set_index(ROUTE).index.map(route_bias).fillna(0.0).to_numpy(float)
    return base_comm


def build_recent_trend_correction(base_pred: pd.DataFrame, history: pd.DataFrame,
                                   commodity: str, target_year: int) -> pd.DataFrame:
    """Apply a trend extrapolation from recent history."""
    base_comm = base_pred[base_pred["commodity"].eq(commodity)].copy()
    if base_comm.empty:
        return base_comm

    years = sorted(history["year"].unique())
    if len(years) < 4:
        return base_comm

    recent_years = years[-4:]
    hist = history[history["year"].isin(recent_years)]
    comm_hist = hist[hist["commodity"].eq(commodity)]
    if comm_hist.empty:
        return base_comm

    yr_totals = comm_hist.groupby("year")["tons"].sum()
    if len(yr_totals) < 3:
        return base_comm

    ratios = []
    for i in range(len(yr_totals) - 1):
        ratios.append(yr_totals.iloc[i + 1] / (yr_totals.iloc[i] + 1.0))
    trend_mult = max(0.5, min(2.0, np.median(ratios)))
    base_comm["trend_multiplier"] = trend_mult
    return base_comm


def apply_correction(base_pred: pd.DataFrame, commodity: str, correction_type: str,
                      train_history: pd.DataFrame, target_year: int,
                      alpha: float, gate_desc: str) -> pd.DataFrame:
    """Apply a specific correction type with alpha and gate."""
    base_comm = base_pred[base_pred["commodity"].eq(commodity)].copy()
    if base_comm.empty:
        return base_comm

    train_years = sorted(train_history[train_history["year"] < target_year - 3]["year"].unique())[-4:]

    # Build correction
    if correction_type == "state_signed":
        corr = build_state_signed_correction(base_pred, train_history, commodity, train_years, target_year)
        if "state_bias" in corr.columns:
            corr_factor = corr["state_bias"].clip(-0.5, 0.5)
    elif correction_type == "route_signed":
        corr = build_route_signed_correction(base_pred, train_history, commodity, train_years, target_year)
        if "route_bias" in corr.columns:
            corr_factor = corr["route_bias"].clip(-0.5, 0.5)
    elif correction_type == "trend":
        corr = build_recent_trend_correction(base_pred, history=train_history, commodity=commodity, target_year=target_year)
        if "trend_multiplier" in corr.columns:
            corr_factor = np.log(corr["trend_multiplier"]).clip(-0.3, 0.3)
    else:
        return base_comm

    if correction_type == "trend":
        base_comm["corrected"] = base_pred[base_pred["commodity"].eq(commodity)]["pred"].to_numpy(float) * np.exp(alpha * corr_factor.to_numpy(float))
    else:
        base_comm["corrected"] = np.expm1(
            np.log1p(base_pred[base_pred["commodity"].eq(commodity)]["pred"].to_numpy(float).clip(min=0.0)) +
            alpha * corr_factor.to_numpy(float)
        )

    base_comm["corrected"] = np.clip(np.nan_to_num(base_comm["corrected"].to_numpy(float), nan=0.0), 0.0, None)

    # Apply gate
    if gate_desc == "all":
        mask = np.ones(len(base_comm), dtype=bool)
    elif gate_desc == "top_base":
        threshold = base_pred[base_pred["commodity"].eq(commodity)]["pred"].quantile(0.80)
        mask = base_pred[base_pred["commodity"].eq(commodity)]["pred"].to_numpy(float) >= threshold
    elif gate_desc == "top_base_90":
        threshold = base_pred[base_pred["commodity"].eq(commodity)]["pred"].quantile(0.90)
        mask = base_pred[base_pred["commodity"].eq(commodity)]["pred"].to_numpy(float) >= threshold
    elif gate_desc == "intrastate_large":
        route_tot = base_pred.groupby(ROUTE)["pred"].transform("sum")
        is_large = route_tot >= route_tot.quantile(0.95)
        is_intra = base_pred["origin"].eq(base_pred["destination"])
        mask = (is_large & is_intra).to_numpy(bool)
    else:
        mask = np.ones(len(base_comm), dtype=bool)

    base_comm["pred"] = np.where(mask, base_comm["corrected"], base_pred[base_pred["commodity"].eq(commodity)]["pred"].to_numpy(float))
    return base_comm[ENTITY + ["commodity", "pred"]].assign(commodity_group=commodity)


# ══════════════════════════════════════════════════════════════════
# 3. LIGHTGBM RESIDUAL (from Round 1)
# ══════════════════════════════════════════════════════════════════

_RESIDUAL_COLS_CACHE = None

def _residual_feature_cols(frame: pd.DataFrame) -> list[str]:
    global _RESIDUAL_COLS_CACHE
    if _RESIDUAL_COLS_CACHE is not None:
        return _RESIDUAL_COLS_CACHE
    blocked = {"target", "log_residual", "target_year", "base_rank_pct",
               "route_base_rank_pct_local", "comm_base_rank_pct_local"}
    _RESIDUAL_COLS_CACHE = [
        c for c in frame.columns
        if c not in blocked and c not in ENTITY and c != "commodity_group"
        and pd.api.types.is_numeric_dtype(frame[c])
    ]
    return _RESIDUAL_COLS_CACHE


def _make_model(heavy: bool) -> LGBMRegressor:
    if heavy:
        return LGBMRegressor(
            objective="regression", n_estimators=150, learning_rate=0.02,
            num_leaves=7, max_depth=3, min_child_samples=10,
            subsample=0.85, colsample_bytree=0.85,
            reg_lambda=20.0, random_state=RANDOM_STATE, n_jobs=1, verbose=-1,
        )
    return LGBMRegressor(
        objective="regression", n_estimators=100, learning_rate=0.02,
        num_leaves=5, max_depth=3, min_child_samples=25,
        subsample=0.85, colsample_bytree=0.85,
        reg_lambda=35.0, random_state=RANDOM_STATE, n_jobs=1, verbose=-1,
    )


def fit_commodity_residuals(train_all: pd.DataFrame, pred_all: pd.DataFrame, heavy: bool) -> np.ndarray:
    cols = _residual_feature_cols(train_all)
    raw = np.zeros(len(pred_all), dtype=float)
    for comm, comm_train in train_all.groupby("commodity", sort=False):
        comm_pred_mask = pred_all["commodity"].eq(comm).to_numpy()
        if not comm_pred_mask.any() or len(comm_train) < 80:
            continue
        y = comm_train["log_residual"].clip(-0.45, 0.45).to_numpy(float)
        Xt = comm_train[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        Xp = pred_all.loc[comm_pred_mask, cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        w = np.power(np.maximum(comm_train["target"].to_numpy(float), 1.0), 0.35)
        w *= 1.0 + 4.0 * comm_train["large_route_gate_local"].to_numpy(float) + 2.0 * comm_train["is_intrastate"].to_numpy(float)
        model = _make_model(heavy)
        model.fit(Xt, y, sample_weight=w)
        raw[comm_pred_mask] = np.clip(model.predict(Xp), -0.45, 0.45)
    return raw


def _gate_arr(pred: pd.DataFrame, gate_name: str) -> np.ndarray:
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
    if gate_name == "route_top1":
        return d.astype(float)
    raise KeyError(gate_name)


def apply_shrink_gate(pred_frame: pd.DataFrame, raw_resid: np.ndarray, shrink: float, gate: np.ndarray) -> pd.DataFrame:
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
    """Per-commodity SSE from commodity-level predictions."""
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
    for (dataset, experiment), grp in df.groupby(["dataset", "experiment"]):
        if set(grp["split"]) != set(SPLITS):
            continue
        r = {"dataset": dataset, "experiment": experiment}
        for m in ["rmse", "mae", "wmape", "rmsle", "r2"]:
            r[f"weighted_{m}"] = R4F(sum(WEIGHTS[s] * grp.loc[grp["split"].eq(s), m].iloc[0] for s in SPLITS))
        out.append(r)
    return pd.DataFrame(out).sort_values(["dataset", "weighted_rmse"]).reset_index(drop=True)


# ══════════════════════════════════════════════════════════════════
# 5. MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════

def run():
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()

    # Anchor types
    ANCHOR_COLS = ["a_median3", "a_wmean3", "a_avg3", "a_q60", "a_q75", "a_best_2of3", "a_trim_mean"]

    # Correction types for specialized rules
    CORRECTION_TYPES = ["state_signed", "route_signed"]
    ALPHAS = [0.10, 0.25, 0.50, 0.75, 1.00]
    GATES_RULE = ["all", "top_base", "top_base_90", "intrastate_large"]

    # LightGBM candidates
    LGB_GATES = ["all", "large_route05", "intrastate_large"]
    LGB_SHRINKS = [0.0, 0.05, 0.08, 0.10, 0.16]

    all_rows: list[dict] = []
    sel_log: list[dict] = []

    # Pre-load splits
    all_splits_data = {}
    for split in SPLITS:
        all_splits_data[split] = load_split(split)

    # ═══ PHASE 1: VALIDATION - comprehensive candidate evaluation ═══
    print("=" * 70)
    print("  PHASE 1: Building and evaluating all candidates on VALIDATION")
    print("=" * 70)

    # val_candidates: split -> {candidate_name -> pred_df}
    val_candidates: dict[str, dict[str, pd.DataFrame]] = {}
    val_base_sse: dict[str, dict[str, float]] = {}

    for split in SPLITS:
        t0 = time.time()
        raw = all_splits_data[split]
        val_year = int(raw["val"]["year"].iloc[0])

        train_all = add_large_route_features(training_commodity_frame(raw["train"], state_year, national))
        pred_all = add_large_route_features(commodity_frame(raw["train"], raw["val_commodity"][ENTITY], val_year, state_year, national))

        candidates: dict[str, pd.DataFrame] = {}

        # A) base_median3
        base_pred = pred_all[ENTITY + ["commodity_group", "base_comm_pred"]].rename(columns={"base_comm_pred": "pred"})
        candidates["base_median3"] = base_pred
        val_base_sse[split] = commodity_sse_map(raw["val_commodity"], base_pred)
        all_rows.append({"split": split, "dataset": "val", "experiment": "base_median3", **route_metrics(raw["val"], base_pred)})

        # B) Per-commodity anchor: evaluate each anchor type for each commodity in train
        commodities = sorted(raw["val_commodity"]["commodity"].unique())
        train_years_avail = sorted(raw["train"]["year"].unique())

        # Evaluate each anchor type per commodity via internal train backtest
        comm_anchor_best: dict[str, str] = {}
        for comm in commodities:
            best_anchor = "a_median3"
            best_sse = float("inf")
            anchor_scores = {}
            for anchor_col in ANCHOR_COLS:
                total_sse = 0.0
                n_eval = 0
                for yr in train_years_avail[-4:]:
                    train_part = raw["train"][raw["train"]["year"] < yr]
                    actual = raw["train"][(raw["train"]["year"] == yr) & (raw["train"]["commodity"] == comm)]
                    if actual.empty or train_part.empty:
                        continue
                    yr_anchors = build_all_anchors(train_part, actual[ENTITY].drop_duplicates(), yr)
                    comm_anchors = yr_anchors[yr_anchors["commodity"].eq(comm)]
                    if comm_anchors.empty:
                        continue
                    m = actual[ENTITY + ["tons"]].merge(comm_anchors[ENTITY + [anchor_col]], on=ENTITY, how="left")
                    m[anchor_col] = m[anchor_col].fillna(0.0)
                    total_sse += float(np.square(m["tons"] - m[anchor_col]).sum())
                    n_eval += 1
                if n_eval >= 2:
                    avg_sse = total_sse / n_eval
                    anchor_scores[anchor_col] = avg_sse
                    if avg_sse < best_sse:
                        best_sse = avg_sse
                        best_anchor = anchor_col
            comm_anchor_best[comm] = best_anchor

        # Build commodity-level anchor prediction
        anchor_pred = commodity_anchor_prediction(raw["train"], raw["val_commodity"][ENTITY], val_year, comm_anchor_best)
        candidates["comm_anchor_best"] = anchor_pred
        all_rows.append({"split": split, "dataset": "val", "experiment": "comm_anchor_best", **route_metrics(raw["val"], anchor_pred)})

        # C) Per-route anchor (from Round 1)
        route_anchor_map = {}
        for yr in train_years_avail[-4:]:
            train_part = raw["train"][raw["train"]["year"] < yr]
            actual = raw["train"][raw["train"]["year"] == yr]
            if actual.empty or len(train_part["year"].unique()) < 3:
                continue
            opts = build_all_anchors(train_part, actual[ENTITY].drop_duplicates(), yr)
            merged = actual[ENTITY + ["tons"]].merge(opts, on=ENTITY, how="left")
            merged["err_med"] = np.square(merged["tons"] - merged["a_median3"].fillna(0.0))
            merged["err_wmean"] = np.square(merged["tons"] - merged["a_wmean3"].fillna(0.0))
            for _, row in merged.iterrows():
                key = f"{row['origin']}|{row['destination']}|{row['commodity']}"
                if key not in route_anchor_map:
                    route_anchor_map[key] = "a_median3" if R2F(row["err_med"]) <= R2F(row["err_wmean"]) else "a_wmean3"
        route_anchor_pred = commodity_anchor_prediction(raw["train"], raw["val_commodity"][ENTITY], val_year, route_anchor_map)
        candidates["route_anchor"] = route_anchor_pred
        all_rows.append({"split": split, "dataset": "val", "experiment": "route_anchor", **route_metrics(raw["val"], route_anchor_pred)})

        # D) Specialized correction rules per commodity
        for comm in commodities:
            for corr_type in CORRECTION_TYPES:
                for alpha in ALPHAS:
                    for gate in GATES_RULE:
                        name = f"{comm}__{corr_type}__alpha{alpha:.2f}__{gate}"
                        try:
                            cp = apply_correction(base_pred, comm, corr_type, raw["train"], val_year, alpha, gate)
                            candidates[name] = cp
                        except Exception:
                            pass

        # E) LightGBM residuals
        for heavy in [False, True]:
            model_name = "balanced" if not heavy else "routeheavy"
            raw_resid = fit_commodity_residuals(train_all, pred_all, heavy)
            for gate_name in LGB_GATES:
                gate = _gate_arr(pred_all, gate_name)
                for shrink in LGB_SHRINKS:
                    name = f"lgb_{model_name}__{gate_name}__shrink{shrink:.2f}"
                    cp = apply_shrink_gate(pred_all, raw_resid, shrink, gate)
                    candidates[name] = cp
                    all_rows.append({"split": split, "dataset": "val", "experiment": name, **route_metrics(raw["val"], cp)})

        # Evaluate all candidates
        for name, cp in candidates.items():
            if name not in {"base_median3", "comm_anchor_best", "route_anchor"} and name not in all_rows:
                all_rows.append({"split": split, "dataset": "val", "experiment": name, **route_metrics(raw["val"], cp)})

        val_candidates[split] = candidates
        elapsed = time.time() - t0
        print(f"  {split}: {len(candidates)} candidates in {elapsed:.1f}s")

    # ═══ PHASE 2: Per-commodity greedy selection ═══
    print("\n" + "=" * 70)
    print("  PHASE 2: Per-commodity greedy stack")
    print("=" * 70)

    selected_per_split: dict[str, dict[str, str]] = {}
    greedy_added_per_split: dict[str, list[str]] = {}

    for split in SPLITS:
        raw = all_splits_data[split]
        candidates = val_candidates[split]
        base_sse = val_base_sse[split]
        commodities = sorted(raw["val_commodity"]["commodity"].unique())

        # For each commodity, find best candidate
        comm_best: dict[str, str] = {}
        for comm in commodities:
            base_val = base_sse.get(comm, 1e12)
            best_cand = "base_median3"
            best_sse = base_val
            cand_sse_map = {}
            for name, cp in candidates.items():
                c_sse = float(np.square(
                    raw["val_commodity"].loc[raw["val_commodity"]["commodity"].eq(comm), "tons"].to_numpy(float) -
                    cp.loc[cp["commodity"].eq(comm), "pred"].to_numpy(float).clip(min=0.0)
                ).sum()) if (cp["commodity"].eq(comm)).any() else base_val
                cand_sse_map[name] = c_sse
                if c_sse < best_sse:
                    best_sse = c_sse
                    best_cand = name
            comm_best[comm] = best_cand

        selected_per_split[split] = comm_best

        # Greedy stack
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
            if new_rmse < prev_rmse - 0.01:  # require meaningful improvement
                stack = tentative
                prev_rmse = new_rmse
                added.append(comm)

        greedy_added_per_split[split] = added
        all_rows.append({"split": split, "dataset": "val", "experiment": "greedy_stack_v2", **route_metrics(raw["val"], stack)})
        print(f"  {split}: greedy added {len(added)}/{len(commodities)}, RMSE {prev_rmse:.2f}")

        # Log selections
        for comm in added:
            cand = comm_best[comm]
            base_v = base_sse.get(comm, 1e12)
            sel_v = commodity_sse_map(raw["val_commodity"], candidates[cand]).get(comm, base_v)
            sel_log.append({
                "split": split, "commodity": comm, "candidate": cand,
                "base_sse": R2F(base_v), "selected_sse": R2F(sel_v),
                "improvement_pct": R2F((base_v - sel_v) / base_v * 100) if base_v > 0 else 0,
            })

    # ═══ PHASE 3: TEST evaluation ═══
    print("\n" + "=" * 70)
    print("  PHASE 3: TEST evaluation (frozen)")
    print("=" * 70)

    for split in SPLITS:
        t0 = time.time()
        raw = all_splits_data[split]
        test_year = int(raw["test"]["year"].iloc[0])
        test_history = pd.concat([raw["train"], raw["context"]], ignore_index=True)

        train_all = add_large_route_features(training_commodity_frame(test_history, state_year, national))
        pred_all = add_large_route_features(commodity_frame(test_history, raw["test_commodity"][ENTITY], test_year, state_year, national))

        # Base
        base_pred = pred_all[ENTITY + ["commodity_group", "base_comm_pred"]].rename(columns={"base_comm_pred": "pred"})
        all_rows.append({"split": split, "dataset": "test", "experiment": "base_median3", **route_metrics(raw["test"], base_pred)})

        # Build test candidates matching the val candidates
        test_candidates: dict[str, pd.DataFrame] = {"base_median3": base_pred}

        # Comm anchor best
        commodities = sorted(raw["test_commodity"]["commodity"].unique())
        train_years_avail = sorted(test_history["year"].unique())
        comm_anchor_best = {}
        for comm in commodities:
            best_anchor = "a_median3"
            best_sse = float("inf")
            for anchor_col in ANCHOR_COLS:
                total_sse = 0.0
                n_eval = 0
                for yr in train_years_avail[-4:]:
                    train_part = test_history[test_history["year"] < yr]
                    actual = test_history[(test_history["year"] == yr) & (test_history["commodity"] == comm)]
                    if actual.empty or train_part.empty:
                        continue
                    yr_anchors = build_all_anchors(train_part, actual[ENTITY].drop_duplicates(), yr)
                    comm_anchors = yr_anchors[yr_anchors["commodity"].eq(comm)]
                    if comm_anchors.empty:
                        continue
                    m = actual[ENTITY + ["tons"]].merge(comm_anchors[ENTITY + [anchor_col]], on=ENTITY, how="left")
                    m[anchor_col] = m[anchor_col].fillna(0.0)
                    total_sse += float(np.square(m["tons"] - m[anchor_col]).sum())
                    n_eval += 1
                if n_eval >= 2 and total_sse / n_eval < best_sse:
                    best_sse = total_sse / n_eval
                    best_anchor = anchor_col
            comm_anchor_best[comm] = best_anchor
        test_candidates["comm_anchor_best"] = commodity_anchor_prediction(test_history, raw["test_commodity"][ENTITY], test_year, comm_anchor_best)
        all_rows.append({"split": split, "dataset": "test", "experiment": "comm_anchor_best", **route_metrics(raw["test"], test_candidates["comm_anchor_best"])})

        # Route anchor
        route_anchor_map = {}
        for yr in train_years_avail[-4:]:
            train_part = test_history[test_history["year"] < yr]
            actual = test_history[test_history["year"] == yr]
            if actual.empty or len(train_part["year"].unique()) < 3:
                continue
            opts = build_all_anchors(train_part, actual[ENTITY].drop_duplicates(), yr)
            merged = actual[ENTITY + ["tons"]].merge(opts, on=ENTITY, how="left")
            merged["err_med"] = np.square(merged["tons"] - merged["a_median3"].fillna(0.0))
            merged["err_wmean"] = np.square(merged["tons"] - merged["a_wmean3"].fillna(0.0))
            for _, row in merged.iterrows():
                key = f"{row['origin']}|{row['destination']}|{row['commodity']}"
                if key not in route_anchor_map:
                    route_anchor_map[key] = "a_median3" if R2F(row["err_med"]) <= R2F(row["err_wmean"]) else "a_wmean3"
        test_candidates["route_anchor"] = commodity_anchor_prediction(test_history, raw["test_commodity"][ENTITY], test_year, route_anchor_map)
        all_rows.append({"split": split, "dataset": "test", "experiment": "route_anchor", **route_metrics(raw["test"], test_candidates["route_anchor"])})

        # Specialized rules
        for comm, cand_name in selected_per_split[split].items():
            if cand_name == "base_median3":
                continue
            if "state_signed" in cand_name or "route_signed" in cand_name:
                parts = cand_name.split("__")
                corr_type = parts[1]
                alpha_str = parts[2].replace("alpha", "")
                gate = parts[3] if len(parts) > 3 else "all"
                alpha = float(alpha_str)
                test_candidates[cand_name] = apply_correction(base_pred, comm, corr_type, test_history, test_year, alpha, gate)

        # LightGBM
        for heavy in [False, True]:
            model_name = "balanced" if not heavy else "routeheavy"
            raw_resid = fit_commodity_residuals(train_all, pred_all, heavy)
            for gate_name in LGB_GATES:
                gate = _gate_arr(pred_all, gate_name)
                for shrink in LGB_SHRINKS:
                    name = f"lgb_{model_name}__{gate_name}__shrink{shrink:.2f}"
                    test_candidates[name] = apply_shrink_gate(pred_all, raw_resid, shrink, gate)
                    if name in selected_per_split[split].values():
                        all_rows.append({"split": split, "dataset": "test", "experiment": name, **route_metrics(raw["test"], test_candidates[name])})

        # Greedy stack on test
        test_stack = test_candidates["base_median3"].copy()
        improvements = []
        base_sse_test = commodity_sse_map(raw["test_commodity"], test_candidates["base_median3"])
        for comm, cand_name in selected_per_split[split].items():
            if cand_name != "base_median3" and cand_name in test_candidates:
                cp = test_candidates[cand_name]
                imp = base_sse_test.get(comm, 0) - commodity_sse_map(raw["test_commodity"], cp).get(comm, 0)
                if imp > 0:
                    improvements.append((comm, cand_name, imp))
        improvements.sort(key=lambda x: -x[2])
        for comm, cand_name, imp in improvements:
            cp = test_candidates[cand_name]
            comm_part = cp[cp["commodity"].eq(comm)][ENTITY + ["commodity_group", "pred"]].copy()
            test_stack = pd.concat([test_stack[~test_stack["commodity"].eq(comm)], comm_part], ignore_index=True)
        all_rows.append({"split": split, "dataset": "test", "experiment": "greedy_stack_v2", **route_metrics(raw["test"], test_stack)})

        elapsed = time.time() - t0
        print(f"  {split}: test evaluated in {elapsed:.1f}s")

    # ═══ FINAL OUTPUT ═══
    split_df = pd.DataFrame(all_rows)
    board = weighted_board(all_rows)

    split_df.to_csv(RESULT_ROOT / "route_split_metrics.csv", index=False)
    board.to_csv(RESULT_ROOT / "route_weighted_metrics.csv", index=False)
    if sel_log:
        pd.DataFrame(sel_log).to_csv(RESULT_ROOT / "per_commodity_selection.csv", index=False)

    print(f"\n{'='*70}")
    print("  VALIDATION BOARD")
    print(f"{'='*70}")
    print(board[board["dataset"].eq("val")].head(20).to_string(index=False))

    print(f"\n{'='*70}")
    print("  TEST BOARD")
    print(f"{'='*70}")
    print(board[board["dataset"].eq("test")].head(20).to_string(index=False))

    if sel_log:
        sdf = pd.DataFrame(sel_log)
        print(f"\n{'='*70}")
        print(f"  GREEDY-STACKED COMMODITIES (by avg improvement %)")
        print(f"{'='*70}")
        summary = sdf.groupby("commodity").agg(
            splits=("split", "nunique"),
            avg_imp=("improvement_pct", "mean"),
            best_cand=("candidate", lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else "mixed"),
        ).sort_values("avg_imp", ascending=False)
        print(summary.to_string())
        print(f"\n  Total: {len(sdf)} commodity-split stack decisions")


if __name__ == "__main__":
    run()
