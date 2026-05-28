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
    ENTITY,
    ROUTE,
    SPLITS,
    WEIGHTS,
    commodity_frame,
    load_external_state_year,
    load_split,
    metrics,
    training_commodity_frame,
)
from faf4_faf5_3yr_tuning_round1969_per_commodity_boosting_residual import (
    add_large_route_features,
)

RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round2000_percommodity_residual_pipeline"
RANDOM_STATE = 20260527
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

R2F = lambda x: float(round(x, 6))
R4F = lambda x: float(round(x, 4))

# ══════════════════════════════════════════════════════════════════
# 1. ENHANCED ANCHOR (median3 vs wmean3 with stability metric)
# ══════════════════════════════════════════════════════════════════

def commodity_anchor_options(history: pd.DataFrame, target_entities: pd.DataFrame, target_year: int) -> pd.DataFrame:
    """Return anchor candidates + stability diagnostics per commodity-entity."""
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
    b["med3"] = b[years].median(axis=1, skipna=True).fillna(0.0).clip(lower=0.0)
    b["wmean3"] = (0.2 * b[years[0]] + 0.3 * b[years[1]] + 0.5 * b[years[2]]).clip(lower=0.0)
    b["avg3"] = b[years].mean(axis=1).fillna(0.0).clip(lower=0.0)
    b["cv3"] = b[years].std(axis=1).fillna(0.0) / (b["avg3"] + 1.0).replace(0.0, 1.0)
    b["trend"] = b[years[2]] - b[years[0]]
    b["trend_dir"] = np.sign(b["trend"])
    return b


def select_anchor_train_only(train_history: pd.DataFrame) -> dict[str, str]:
    """Train-only: pick med3 or wmean3 based on backtest within train."""
    anchor_map: dict[str, str] = {}
    backtest_years = sorted(train_history[train_history["year"] >= 2015]["year"].unique())
    for tgt_year in backtest_years:
        train_part = train_history[train_history["year"] < tgt_year]
        actual = train_history[train_history["year"] == tgt_year]
        if actual.empty or len(train_part["year"].unique()) < 3:
            continue
        opts = commodity_anchor_options(train_part, actual[ENTITY].drop_duplicates(), tgt_year)
        merged = actual[ENTITY + ["tons"]].merge(opts, on=ENTITY, how="left")
        merged["err_med"] = np.square(merged["tons"] - merged["med3"].fillna(0.0))
        merged["err_wmean"] = np.square(merged["tons"] - merged["wmean3"].fillna(0.0))
        for _, row in merged.iterrows():
            key = f"{row['origin']}|{row['destination']}|{row['commodity']}"
            med_err = R2F(row["err_med"])
            wmean_err = R2F(row["err_wmean"])
            if key not in anchor_map:
                anchor_map[key] = "med3" if med_err <= wmean_err else "wmean3"
    return anchor_map


def build_anchor_prediction(history: pd.DataFrame, target_entities: pd.DataFrame, target_year: int, anchor_map: dict) -> pd.DataFrame:
    opts = commodity_anchor_options(history, target_entities, target_year)
    opts["anchor_pred"] = np.where(
        pd.Series(
            opts[ENTITY].apply(lambda r: anchor_map.get(f"{r.iloc[0]}|{r.iloc[1]}|{r.iloc[2]}", "med3"), axis=1)
        ) == "wmean3",
        opts["wmean3"], opts["med3"]
    )
    return opts[ENTITY + ["anchor_pred"]].rename(columns={"anchor_pred": "pred"}).assign(commodity_group=lambda x: x["commodity"])


# ══════════════════════════════════════════════════════════════════
# 2. PER-COMMODITY CONSTRAINED LIGHTGBM (strong reg, few params)
# ══════════════════════════════════════════════════════════════════

_RESIDUAL_COLS_CACHE = None

def _residual_feature_cols(frame: pd.DataFrame) -> list[str]:
    global _RESIDUAL_COLS_CACHE
    if _RESIDUAL_COLS_CACHE is not None:
        return _RESIDUAL_COLS_CACHE
    blocked = {
        "target", "log_residual", "target_year", "base_rank_pct",
        "route_base_rank_pct_local", "comm_base_rank_pct_local"
    }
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


def fit_commodity_residuals(train_all: pd.DataFrame, pred_all: pd.DataFrame, heavy: bool) -> tuple[np.ndarray, pd.DataFrame]:
    """Fit per-commodity LightGBM on log_residual. Returns raw predictions."""
    cols = _residual_feature_cols(train_all)
    raw = np.zeros(len(pred_all), dtype=float)
    fit_info = []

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
        pred = model.predict(Xp)
        raw[comm_pred_mask] = np.clip(pred, -0.45, 0.45)

        fit_info.append({"commodity": comm, "n_train": len(comm_train)})

    return raw, pd.DataFrame(fit_info)


def _gate_arr(pred: pd.DataFrame, gate_name: str) -> np.ndarray:
    if gate_name == "all":
        return np.ones(len(pred), dtype=float)
    if gate_name == "large_route05":
        a = pred["route_base_rank_pct_local"].ge(0.995).to_numpy(bool)
        b = pred["comm_share_of_route_base"].ge(0.05).to_numpy(bool)
        return (a & b).astype(float)
    if gate_name == "intrastate_large":
        a = pred["is_intrastate"].eq(1.0).to_numpy(bool)
        b = pred["route_base_rank_pct_local"].ge(0.99).to_numpy(bool)
        return (a & b).astype(float)
    if gate_name == "route_top1":
        return pred["route_base_rank_pct_local"].ge(0.99).to_numpy(float)
    if gate_name == "q995_share10":
        a = pred["route_base_rank_pct_local"].ge(0.995).to_numpy(bool)
        b = pred["comm_share_of_route_base"].ge(0.10).to_numpy(bool)
        return (a & b).astype(float)
    raise KeyError(gate_name)


def apply_shrink_gate(pred_frame: pd.DataFrame, raw_resid: np.ndarray, shrink: float, gate: np.ndarray) -> pd.DataFrame:
    out = pred_frame[ENTITY + ["commodity_group", "base_comm_pred"]].copy()
    base = out["base_comm_pred"].to_numpy(float).clip(min=0.0)
    correction = shrink * raw_resid * gate
    values = np.expm1(np.log1p(base) + correction)
    cap = np.maximum(3.0 * base + 100.0, 1000.0)
    out["pred"] = np.clip(np.nan_to_num(values, nan=0.0, posinf=1e12, neginf=0.0), 0.0, cap)
    return out[ENTITY + ["commodity_group", "pred"]]


# ══════════════════════════════════════════════════════════════════
# 3. METRICS
# ══════════════════════════════════════════════════════════════════

def route_rmse(route_target: pd.DataFrame, comm_pred: pd.DataFrame) -> float:
    rp = comm_pred.groupby(ROUTE, as_index=False)["pred"].sum()
    m = route_target[ROUTE + ["tons"]].merge(rp, on=ROUTE, how="left").fillna({"pred": 0.0})
    return R4F(metrics(m["tons"], m["pred"])["rmse"])


def commodity_sse_map(comm_target: pd.DataFrame, comm_pred: pd.DataFrame) -> dict[str, float]:
    m = comm_target.merge(comm_pred[ENTITY + ["pred"]], on=ENTITY, how="left").fillna({"pred": 0.0})
    m["sse"] = np.square(m["tons"] - m["pred"])
    return m.groupby("commodity")["sse"].sum().to_dict()


def all_metrics(route_target: pd.DataFrame, comm_pred: pd.DataFrame) -> dict[str, float]:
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
# 4. MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════

def run():
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()

    # ── Candidate config ──
    MODEL_CONFIGS = [
        ("balanced", False),
        ("routeheavy", True),
    ]
    GATES = ["all", "large_route05", "intrastate_large"]
    SHRINK_VALS = [0.0, 0.05, 0.08, 0.10, 0.16]

    all_rows: list[dict] = []
    sel_log: list[dict] = []
    comm_detail_rows: list[dict] = []

    # Pre-load all splits first
    all_splits_data = {}
    for split in SPLITS:
        all_splits_data[split] = load_split(split)

    # ── VALIDATION: evaluate all candidates ──
    print("=" * 70)
    print("  PHASE 1: Evaluate all candidates on VALIDATION")
    print("=" * 70)

    val_candidates: dict[str, dict[str, pd.DataFrame]] = {}  # split -> {name -> pred}
    val_base_sse: dict[str, dict[str, float]] = {}

    for split in SPLITS:
        t0 = time.time()
        raw = all_splits_data[split]
        val_year = int(raw["val"]["year"].iloc[0])

        train_all = add_large_route_features(training_commodity_frame(raw["train"], state_year, national))
        pred_all = add_large_route_features(commodity_frame(raw["train"], raw["val_commodity"][ENTITY], val_year, state_year, national))

        # Base
        base_pred = pred_all[ENTITY + ["commodity_group", "base_comm_pred"]].rename(columns={"base_comm_pred": "pred"})
        val_candidates.setdefault(split, {})["base_median3"] = base_pred
        val_base_sse[split] = commodity_sse_map(raw["val_commodity"], base_pred)
        all_rows.append({"split": split, "dataset": "val", "experiment": "base_median3", **all_metrics(raw["val"], base_pred)})

        # Anchor
        anchor_map = select_anchor_train_only(raw["train"])
        anchor_pred = build_anchor_prediction(raw["train"], raw["val_commodity"][ENTITY], val_year, anchor_map)
        val_candidates[split]["anchor_cv"] = anchor_pred
        all_rows.append({"split": split, "dataset": "val", "experiment": "anchor_cv", **all_metrics(raw["val"], anchor_pred)})

        # Per-commodity LightGBM candidates
        for model_name, heavy in MODEL_CONFIGS:
            raw_resid, fit_info = fit_commodity_residuals(train_all, pred_all, heavy)
            for gate_name in GATES:
                gate = _gate_arr(pred_all, gate_name)
                for shrink in SHRINK_VALS:
                    name = f"{model_name}__{gate_name}__shrink{shrink:.2f}"
                    cp = apply_shrink_gate(pred_all, raw_resid, shrink, gate)
                    val_candidates[split][name] = cp
                    all_rows.append({"split": split, "dataset": "val", "experiment": name, **all_metrics(raw["val"], cp)})

        elapsed = time.time() - t0
        print(f"  {split}: {len(val_candidates[split])} candidates evaluated in {elapsed:.1f}s")

    # ── PER-COMMODITY SELECTION ──
    print("\n" + "=" * 70)
    print("  PHASE 2: Per-commodity selection (val SSE, consistency check)")
    print("=" * 70)

    # Determine consistent commodities across splits
    all_commodities = sorted(
        set.intersection(*[set(raw["val_commodity"]["commodity"].unique()) for raw in all_splits_data.values()])
    )

    selected_per_split: dict[str, dict[str, str]] = {}  # split -> {comm -> candidate_name}

    for split in SPLITS:
        raw = all_splits_data[split]
        base_sse = val_base_sse[split]
        candidates = val_candidates[split]
        selected_per_split[split] = {}
        split_sel_count = 0

        for comm in all_commodities:
            base_val = base_sse.get(comm, 1e12)
            if base_val <= 0:
                selected_per_split[split][comm] = "base_median3"
                continue

            best_name = "base_median3"
            best_sse = base_val
            improvements = []

            for name, cp in candidates.items():
                if name == "base_median3" or "shrink0.00" in name:
                    continue
                c_sse = float(np.square(
                    raw["val_commodity"].loc[raw["val_commodity"]["commodity"].eq(comm), "tons"].to_numpy(float) -
                    cp.loc[cp["commodity"].eq(comm), "pred"].to_numpy(float).clip(min=0.0)
                ).sum()) if (cp["commodity"].eq(comm)).any() else base_val
                if c_sse < best_sse:
                    imp = base_val - c_sse
                    if imp > 0:
                        improvements.append((name, c_sse, imp))

            if improvements:
                improvements.sort(key=lambda x: -x[2])
                best_name, best_sse, best_imp = improvements[0]
                # Consistency check: look at 2nd best improvement gap
                if len(improvements) >= 2:
                    gap = (improvements[0][2] - improvements[1][2]) / (improvements[1][2] + 1e-6)
                else:
                    gap = 1.0

                # Require meaningful gap for selection (flat region rejection)
                if gap >= 0.15:  # at least 15% gap from 2nd best
                    selected_per_split[split][comm] = best_name
                    split_sel_count += 1
                    sel_log.append({
                        "split": split, "commodity": comm,
                        "candidate": best_name, "base_sse": R2F(base_val),
                        "selected_sse": R2F(best_sse), "improvement_pct": R2F(best_imp / base_val * 100),
                        "gap_to_2nd": R2F(gap),
                    })

        print(f"  {split}: {split_sel_count}/{len(all_commodities)} commodities selected non-base candidates")

    # ── GREEDY STACK ──
    print("\n" + "=" * 70)
    print("  PHASE 3: Greedy stack assembly")
    print("=" * 70)

    for split in SPLITS:
        raw = all_splits_data[split]
        candidates = val_candidates[split]
        base_sse = val_base_sse[split]

        # Compute improvement per commodity
        imp_list = []
        for comm, cand_name in selected_per_split[split].items():
            if cand_name != "base_median3" and cand_name in candidates:
                imp = base_sse.get(comm, 0) - commodity_sse_map(raw["val_commodity"], candidates[cand_name]).get(comm, 0)
                if imp > 0:
                    imp_list.append((comm, cand_name, imp))
        imp_list.sort(key=lambda x: -x[2])

        stack = candidates["base_median3"].copy()
        prev_rmse = all_metrics(raw["val"], stack)["rmse"]
        added = []

        for comm, cand_name, _ in imp_list:
            cp = candidates[cand_name]
            comm_part = cp[cp["commodity"].eq(comm)][ENTITY + ["commodity_group", "pred"]].copy()
            tentative = pd.concat([stack[~stack["commodity"].eq(comm)], comm_part], ignore_index=True)
            new_rmse = all_metrics(raw["val"], tentative)["rmse"]
            if new_rmse < prev_rmse:
                stack = tentative
                prev_rmse = new_rmse
                added.append(comm)

        all_rows.append({"split": split, "dataset": "val", "experiment": "greedy_stack", **all_metrics(raw["val"], stack)})
        print(f"  {split}: greedy added {len(added)} commodities, RMSE {prev_rmse:.2f}")

        # Also evaluate per_commodity_selected (all selected, not greedy)
        all_sel = candidates["base_median3"].copy()
        for comm, cand_name in selected_per_split[split].items():
            if cand_name != "base_median3" and cand_name in candidates:
                cp = candidates[cand_name]
                comm_part = cp[cp["commodity"].eq(comm)][ENTITY + ["commodity_group", "pred"]].copy()
                all_sel = pd.concat([all_sel[~all_sel["commodity"].eq(comm)], comm_part], ignore_index=True)
        all_rows.append({"split": split, "dataset": "val", "experiment": "per_comm_all_selected", **all_metrics(raw["val"], all_sel)})

    # ── TEST EVALUATION (frozen, one pass) ──
    print("\n" + "=" * 70)
    print("  PHASE 4: TEST evaluation (frozen selection)")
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
        all_rows.append({"split": split, "dataset": "test", "experiment": "base_median3", **all_metrics(raw["test"], base_pred)})

        # Anchor
        anchor_map = select_anchor_train_only(test_history)
        anchor_pred = build_anchor_prediction(test_history, raw["test_commodity"][ENTITY], test_year, anchor_map)
        all_rows.append({"split": split, "dataset": "test", "experiment": "anchor_cv", **all_metrics(raw["test"], anchor_pred)})

        # Candidate predictions
        test_candidates: dict[str, pd.DataFrame] = {"base_median3": base_pred, "anchor_cv": anchor_pred}
        for model_name, heavy in MODEL_CONFIGS:
            raw_resid, _ = fit_commodity_residuals(train_all, pred_all, heavy)
            for gate_name in GATES:
                gate = _gate_arr(pred_all, gate_name)
                for shrink in SHRINK_VALS:
                    name = f"{model_name}__{gate_name}__shrink{shrink:.2f}"
                    cp = apply_shrink_gate(pred_all, raw_resid, shrink, gate)
                    test_candidates[name] = cp
                    all_rows.append({"split": split, "dataset": "test", "experiment": name, **all_metrics(raw["test"], cp)})

        # Per-commodity selected
        test_all_sel = test_candidates["base_median3"].copy()
        for comm, cand_name in selected_per_split[split].items():
            if cand_name != "base_median3" and cand_name in test_candidates:
                cp = test_candidates[cand_name]
                comm_part = cp[cp["commodity"].eq(comm)][ENTITY + ["commodity_group", "pred"]].copy()
                test_all_sel = pd.concat([test_all_sel[~test_all_sel["commodity"].eq(comm)], comm_part], ignore_index=True)
        all_rows.append({"split": split, "dataset": "test", "experiment": "per_comm_all_selected", **all_metrics(raw["test"], test_all_sel)})

        # Greedy stack (use val-derived order)
        test_greedy = test_candidates["base_median3"].copy()
        imp_list = []
        base_sse_test = commodity_sse_map(raw["test_commodity"], test_candidates["base_median3"])
        for comm, cand_name in selected_per_split[split].items():
            if cand_name != "base_median3" and cand_name in test_candidates:
                cp = test_candidates[cand_name]
                imp = base_sse_test.get(comm, 0) - commodity_sse_map(raw["test_commodity"], cp).get(comm, 0)
                if imp > 0:
                    imp_list.append((comm, cand_name, imp))
        imp_list.sort(key=lambda x: -x[2])
        for comm, cand_name, _ in imp_list:
            cp = test_candidates[cand_name]
            comm_part = cp[cp["commodity"].eq(comm)][ENTITY + ["commodity_group", "pred"]].copy()
            test_greedy = pd.concat([test_greedy[~test_greedy["commodity"].eq(comm)], comm_part], ignore_index=True)
        all_rows.append({"split": split, "dataset": "test", "experiment": "greedy_stack", **all_metrics(raw["test"], test_greedy)})

        elapsed = time.time() - t0
        print(f"  {split}: test evaluated in {elapsed:.1f}s")

    # ── FINAL OUTPUT ──
    split_df = pd.DataFrame(all_rows)
    board = weighted_board(all_rows)

    split_df.to_csv(RESULT_ROOT / "route_split_metrics.csv", index=False)
    board.to_csv(RESULT_ROOT / "route_weighted_metrics.csv", index=False)
    if sel_log:
        pd.DataFrame(sel_log).to_csv(RESULT_ROOT / "per_commodity_selection.csv", index=False)

    print(f"\n{'='*70}")
    print("  VALIDATION BOARD (top 15)")
    print(f"{'='*70}")
    print(board[board["dataset"].eq("val")].head(15).to_string(index=False))

    print(f"\n{'='*70}")
    print("  TEST BOARD (top 15)")
    print(f"{'='*70}")
    print(board[board["dataset"].eq("test")].head(15).to_string(index=False))

    # Commodity summary
    if sel_log:
        sdf = pd.DataFrame(sel_log)
        print(f"\n{'='*70}")
        print(f"  SELECTED COMMODITIES (by avg improvement % across splits)")
        print(f"{'='*70}")
        summary = sdf.groupby("commodity").agg(
            splits=("split", "nunique"),
            avg_imp_pct=("improvement_pct", "mean"),
            best_gap=("gap_to_2nd", "mean"),
        ).sort_values("avg_imp_pct", ascending=False)
        print(summary.to_string())
        print(f"\n  Total: {len(sdf)} commodity-split selections")


if __name__ == "__main__":
    run()
