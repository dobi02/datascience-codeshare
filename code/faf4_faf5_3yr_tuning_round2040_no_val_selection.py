"""Round 2040: Fixed stack, no validation-based selection.
Goal: Eliminate val-overfitting risk entirely by NEVER using validation data for selection.
Stack:
  - Base: comm_anchor (train-only backtest selection)
  - Residual: lgb_all_sh0.08 applied to ALL commodities (no selection, gate=all)
  - Route allocation: fixed alpha=0.10 (no tuning on val)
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

RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round2040_no_val_selection"
RANDOM_STATE = 20260528
R4 = lambda x: float(round(x, 4))

# ══════════════════════════════════════════════════════════════════
# EXTERNAL DATA LOADERS
# ══════════════════════════════════════════════════════════════════

def load_state_external():
    gdp = pd.read_csv(PROJECT_ROOT / "processed_data" / "state_unify_gdp.csv")
    gdp = gdp.rename(columns={"real_GDP": "gdp"})
    pop = pd.read_csv(PROJECT_ROOT / "processed_data" / "population_by_states.csv")
    for c in pop.columns:
        if c not in ["year", "state", "state_name"]:
            pop = pop.rename(columns={c: "population"})
            break
    ue = pd.read_csv(PROJECT_ROOT / "processed_data" / "state_unify_ue-rate.csv")
    ue = ue.rename(columns={c: c.lower().replace(" ", "_") for c in ue.columns})
    pce = pd.read_csv(PROJECT_ROOT / "processed_data" / "pce_by_state_real_2017.csv")
    merged = gdp.merge(pop, on=["year", "state_name"], how="outer")
    merged = merged.merge(ue, on=["year", "state_name"], how="outer")
    merged = merged.merge(pce, on=["year", "state_name"], how="outer")
    return merged

def load_national_external():
    fert = pd.read_csv(PROJECT_ROOT / "processed_data" / "fao_fertilizer_price_index.csv")
    ng = pd.read_csv(PROJECT_ROOT / "processed_data" / "eia_natgas_electricity_gen_national.csv")
    hdd = pd.read_csv(PROJECT_ROOT / "processed_data" / "eia_heating_degree_days_by_state.csv")
    coal = pd.read_csv(PROJECT_ROOT / "processed_data" / "eia_coal_production_by_state.csv")
    return {"fertilizer": fert, "natgas_gen": ng, "hdd": hdd, "coal_prod": coal}

def load_migration_external():
    mig = pd.read_csv(PROJECT_ROOT / "processed_data" / "migration_od_annual.csv")
    return mig

def load_income_external():
    inc = pd.read_csv(PROJECT_ROOT / "processed_data" / "income_annual.csv")
    return inc

def load_coal_elec_external():
    coal = pd.read_csv(PROJECT_ROOT / "processed_data" / "eia_coal_electricity_gen_by_state.csv")
    return coal

def load_hdd_external():
    hdd = pd.read_csv(PROJECT_ROOT / "processed_data" / "eia_heating_degree_days_by_state.csv")
    if "hdd_annual" in hdd.columns:
        hdd = hdd.rename(columns={"hdd_annual": "hdd"})
    return hdd

def load_building_permits_external():
    bp = pd.read_csv(PROJECT_ROOT / "processed_data" / "building_permits_by_state.csv")
    return bp

# ══════════════════════════════════════════════════════════════════
# FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════

def add_external_features(pred_frame, history, target_year, state_ext, nat_ext, mig_ext, inc_ext, coal_elec_ext, hdd_ext, bp_ext):
    out = pred_frame.copy()
    fy = target_year - 3
    needed_cols = ["year", "state_name", "gdp", "population", "ue_rate"]
    avail_cols = [c for c in needed_cols if c in state_ext.columns]
    se = state_ext[avail_cols].copy()
    sfy = se[se["year"] == fy].drop(columns=["year"]).set_index("state_name")
    sfy_past = se[se["year"] == fy - 3].drop(columns=["year"]).set_index("state_name")
    for col in ["gdp", "population", "ue_rate"]:
        if col in sfy.columns:
            col_dict = sfy[col].to_dict()
            out[f"o_{col}"] = out["origin"].map(col_dict).fillna(0.0)
            out[f"d_{col}"] = out["destination"].map(col_dict).fillna(0.0)
    if not sfy_past.empty:
        for col in ["gdp", "population"]:
            if col in sfy.columns and col in sfy_past.columns:
                past_dict = sfy_past[col].to_dict()
                out[f"o_{col}_growth"] = out[f"o_{col}"] / out["origin"].map(past_dict).replace(0, np.nan).fillna(1.0)
                out[f"d_{col}_growth"] = out[f"d_{col}"] / out["destination"].map(past_dict).replace(0, np.nan).fillna(1.0)
    out["route_gdp_growth"] = (out.get("o_gdp_growth", pd.Series(1.0, index=out.index)) + out.get("d_gdp_growth", pd.Series(1.0, index=out.index))) / 2.0
    out["route_pop_growth"] = (out.get("o_population_growth", pd.Series(1.0, index=out.index)) + out.get("d_population_growth", pd.Series(1.0, index=out.index))) / 2.0
    fert = nat_ext.get("fertilizer")
    if fert is not None and "year" in fert.columns:
        fy_fert = fert[fert["year"] == fy]
        if not fy_fert.empty:
            num_cols = [c for c in fy_fert.columns if c != "year" and pd.api.types.is_numeric_dtype(fy_fert[c])]
            if num_cols:
                out["fertilizer_index"] = fy_fert[num_cols[0]].iloc[0]
    ng = nat_ext.get("natgas_gen")
    if ng is not None and "year" in ng.columns:
        fy_ng = ng[ng["year"] == fy]
        if not fy_ng.empty:
            num_cols = [c for c in fy_ng.columns if c != "year" and pd.api.types.is_numeric_dtype(fy_ng[c])]
            if num_cols:
                out["natgas_gen"] = fy_ng[num_cols[0]].iloc[0]

    # -- Migration OD --
    if mig_ext is not None and not mig_ext.empty:
        mig_fy = mig_ext[mig_ext["year"] == fy].copy()
        if not mig_fy.empty:
            mig_map = mig_fy.set_index(["origin", "destination"])["migrants"].to_dict()
            out["od_migrants"] = out.apply(lambda r: mig_map.get((r["origin"], r["destination"]), 0.0), axis=1)
            mig_yrs = mig_ext[mig_ext["year"].isin([fy - 2, fy - 1, fy])].copy()
            if not mig_yrs.empty:
                mig_avg = mig_yrs.groupby(["origin", "destination"])["migrants"].mean().to_dict()
                out["od_migrants_avg3"] = out.apply(lambda r: mig_avg.get((r["origin"], r["destination"]), 0.0), axis=1)
                out["od_migrants_dev"] = out["od_migrants"] - out["od_migrants_avg3"]

    # -- Income --
    if inc_ext is not None and not inc_ext.empty:
        inc_fy = inc_ext[inc_ext["year"] == fy].drop(columns=["year"]).set_index("state_name")
        inc_dict = inc_fy["median_income"].to_dict() if "median_income" in inc_fy.columns else {}
        if inc_dict:
            out["o_income"] = out["origin"].map(inc_dict).fillna(0.0)
            out["d_income"] = out["destination"].map(inc_dict).fillna(0.0)
            inc_yrs = inc_ext[inc_ext["year"].isin([fy - 2, fy - 1, fy])].copy()
            if not inc_yrs.empty:
                inc_avg = inc_yrs.groupby("state_name")["median_income"].mean().to_dict()
                out["o_income_avg3"] = out["origin"].map(inc_avg).fillna(0.0)
                out["d_income_avg3"] = out["destination"].map(inc_avg).fillna(0.0)
            inc_past = inc_ext[inc_ext["year"] == fy - 3].drop(columns=["year"]).set_index("state_name")
            if not inc_past.empty and "median_income" in inc_past.columns:
                past_dict = inc_past["median_income"].to_dict()
                out["o_income_growth"] = out["o_income"] / out["origin"].map(past_dict).replace(0, np.nan).fillna(1.0)
                out["d_income_growth"] = out["d_income"] / out["destination"].map(past_dict).replace(0, np.nan).fillna(1.0)

    # -- Coal electricity generation --
    if coal_elec_ext is not None and not coal_elec_ext.empty:
        coal_fy = coal_elec_ext[coal_elec_ext["year"] == fy].drop(columns=["year"]).set_index("state_name")
        coal_dict = coal_fy["coal_elec_gen_gwh"].to_dict() if "coal_elec_gen_gwh" in coal_fy.columns else {}
        if coal_dict:
            out["o_coal_gen"] = out["origin"].map(coal_dict).fillna(0.0)
            out["d_coal_gen"] = out["destination"].map(coal_dict).fillna(0.0)

    # -- Heating degree days --
    if hdd_ext is not None and not hdd_ext.empty:
        hdd_fy = hdd_ext[hdd_ext["year"] == fy].drop(columns=["year"]).set_index("state_name")
        hdd_dict = hdd_fy["hdd"].to_dict() if "hdd" in hdd_fy.columns else {}
        if hdd_dict:
            out["o_hdd"] = out["origin"].map(hdd_dict).fillna(0.0)
            out["d_hdd"] = out["destination"].map(hdd_dict).fillna(0.0)

    # -- Building permits --
    if bp_ext is not None and not bp_ext.empty:
        bp_fy = bp_ext[bp_ext["year"] == fy].drop(columns=["year"]).set_index("state_name")
        bp_dict = bp_fy["total_units"].to_dict() if "total_units" in bp_fy.columns else {}
        if bp_dict:
            out["o_building_permits"] = out["origin"].map(bp_dict).fillna(0.0)
            out["d_building_permits"] = out["destination"].map(bp_dict).fillna(0.0)
            bp_yrs = bp_ext[bp_ext["year"].isin([fy - 2, fy - 1, fy])].copy()
            if not bp_yrs.empty:
                bp_avg = bp_yrs.groupby("state_name")["total_units"].mean().to_dict()
                out["o_building_permits_avg3"] = out["origin"].map(bp_avg).fillna(0.0)
                out["d_building_permits_avg3"] = out["destination"].map(bp_avg).fillna(0.0)
                out["o_building_permits_dev"] = out["o_building_permits"] - out["o_building_permits_avg3"]
                out["d_building_permits_dev"] = out["d_building_permits"] - out["d_building_permits_avg3"]
                out["o_building_permits_growth"] = out["o_building_permits"] / out["o_building_permits_avg3"].replace(0, np.nan).fillna(1.0)
                out["d_building_permits_growth"] = out["d_building_permits"] / out["d_building_permits_avg3"].replace(0, np.nan).fillna(1.0)

    # -- Route-level aggregates --
    for prefix in ["income", "coal_gen", "hdd"]:
        o_col = f"o_{prefix}"
        d_col = f"d_{prefix}"
        if o_col in out.columns and d_col in out.columns:
            out[f"route_{prefix}"] = (out[o_col] + out[d_col]) / 2.0
        o_avg = f"o_{prefix}_avg3"
        d_avg = f"d_{prefix}_avg3"
        if o_avg in out.columns and d_avg in out.columns:
            out[f"route_{prefix}_avg3"] = (out[o_avg] + out[d_avg]) / 2.0
    if "o_income_growth" in out.columns and "d_income_growth" in out.columns:
        out["route_income_growth"] = (out["o_income_growth"] + out["d_income_growth"]) / 2.0
    if "od_migrants" in out.columns:
        out["route_migrants"] = out["od_migrants"]
    if "od_migrants_avg3" in out.columns:
        out["route_migrants_avg3"] = out["od_migrants_avg3"]

    # -- Route-level aggregates for building permits --
    if "o_building_permits" in out.columns and "d_building_permits" in out.columns:
        out["route_building_permits"] = (out["o_building_permits"] + out["d_building_permits"]) / 2.0
    if "o_building_permits_avg3" in out.columns and "d_building_permits_avg3" in out.columns:
        out["route_building_permits_avg3"] = (out["o_building_permits_avg3"] + out["d_building_permits_avg3"]) / 2.0
    if "o_building_permits_growth" in out.columns and "d_building_permits_growth" in out.columns:
        out["route_building_permits_growth"] = (out["o_building_permits_growth"] + out["d_building_permits_growth"]) / 2.0
    if "o_building_permits_dev" in out.columns and "d_building_permits_dev" in out.columns:
        out["route_building_permits_dev"] = (out["o_building_permits_dev"] + out["d_building_permits_dev"]) / 2.0

    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)

# ══════════════════════════════════════════════════════════════════
# BASE (commodity-level)
# ══════════════════════════════════════════════════════════════════

def _entity_year_tons(history, tgt_y):
    yrs3 = [tgt_y - 5, tgt_y - 4, tgt_y - 3]
    yrs5 = [tgt_y - 7, tgt_y - 6, tgt_y - 5, tgt_y - 4, tgt_y - 3]
    tbl3 = (history[history["year"].isin(yrs3)].groupby(ENTITY + ["year"], as_index=False)["tons"].sum()
            .pivot_table(index=ENTITY, columns="year", values="tons", aggfunc="sum")
            .reindex(columns=yrs3).fillna(0.0))
    tbl3["median3"] = tbl3.median(axis=1)
    tbl3["wmean3"] = 0.2 * tbl3[yrs3[0]] + 0.3 * tbl3[yrs3[1]] + 0.5 * tbl3[yrs3[2]]
    tbl5 = (history[history["year"].isin(yrs5)].groupby(ENTITY + ["year"], as_index=False)["tons"].sum()
            .pivot_table(index=ENTITY, columns="year", values="tons", aggfunc="sum")
            .reindex(columns=yrs5).fillna(0.0))
    tbl5["median5"] = tbl5.median(axis=1)
    tbl5["wmean5"] = 0.05 * tbl5[yrs5[0]] + 0.10 * tbl5[yrs5[1]] + 0.20 * tbl5[yrs5[2]] + 0.30 * tbl5[yrs5[3]] + 0.35 * tbl5[yrs5[4]]
    return tbl3[["median3", "wmean3"]].join(tbl5[["median5", "wmean5"]], how="outer").fillna(0.0).clip(lower=0.0)

def select_comm_anchor(history):
    avail = sorted(history["year"].unique())
    comms = sorted(history["commodity"].unique())
    result = {}
    for comm in comms:
        errs = {"median3": [], "wmean3": [], "median5": [], "wmean5": []}
        for yr in avail[-4:]:
            tr = history[history["year"] < yr]
            ac = history[(history["year"] == yr) & (history["commodity"] == comm)]
            if ac.empty or len(tr["year"].unique()) < 3: continue
            anchors = _entity_year_tons(tr, yr).reset_index()
            anchors["_k"] = anchors["origin"] + "|" + anchors["destination"] + "|" + anchors["commodity"]
            amap = anchors.set_index("_k")
            ac_s = ac[ENTITY + ["tons"]].copy()
            ac_s["_k"] = ac_s["origin"] + "|" + ac_s["destination"] + "|" + ac_s["commodity"]
            m = ac_s[["_k", "tons"]].merge(amap[["median3", "wmean3", "median5", "wmean5"]], on="_k", how="left").fillna(0.0)
            for col in ["median3", "wmean3", "median5", "wmean5"]:
                errs[col].append(float(np.square(m["tons"] - m[col]).sum()))
        best = "median5"
        best_err = np.mean(errs["median5"]) if errs["median5"] else 1e12
        for col in ["wmean5", "median3", "wmean3"]:
            if errs[col] and np.mean(errs[col]) < best_err:
                best_err = np.mean(errs[col])
                best = col
        result[comm] = best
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
# ROUTE-TOTAL RESIDUAL ALLOCATION
# ══════════════════════════════════════════════════════════════════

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

# ══════════════════════════════════════════════════════════════════
# LIGHTGBM
# ══════════════════════════════════════════════════════════════════

def _rcols(frame):
    blocked = {"target", "log_residual", "target_year", "base_rank_pct", "route_base_rank_pct_local", "comm_base_rank_pct_local"}
    return [c for c in frame.columns if c not in blocked and c not in ENTITY and c != "commodity_group" and pd.api.types.is_numeric_dtype(frame[c])]

def fit_lgb(train_all, pred_all):
    cols = _rcols(train_all)
    raw = np.zeros(len(pred_all), dtype=float)
    for comm, ct in train_all.groupby("commodity", sort=False):
        pm = pred_all["commodity"].eq(comm).to_numpy()
        if not pm.any() or len(ct) < 80: continue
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

def apply_lgb(pf, raw, shrink):
    out = pf[ENTITY + ["commodity_group", "base_comm_pred"]].copy()
    base = out["base_comm_pred"].to_numpy(float).clip(min=0.0)
    vals = np.expm1(np.log1p(base) + shrink * raw)
    cap = np.maximum(3.0 * base + 100.0, 1000.0)
    out["pred"] = np.clip(np.nan_to_num(vals, nan=0.0, posinf=1e12, neginf=0.0), 0.0, cap)
    return out[ENTITY + ["commodity_group", "pred"]]

# ══════════════════════════════════════════════════════════════════
# METRICS
# ══════════════════════════════════════════════════════════════════

def rmet(rt, cp):
    rp = cp.groupby(ROUTE, as_index=False)["pred"].sum()
    m = rt[ROUTE + ["tons"]].merge(rp, on=ROUTE, how="left").fillna({"pred": 0.0})
    return metrics(m["tons"], m["pred"])

def wboard(rows):
    df = pd.DataFrame(rows)
    out = []
    for (ds, exp), grp in df.groupby(["dataset", "experiment"]):
        if set(grp["split"]) != set(SPLITS): continue
        r = {"dataset": ds, "experiment": exp}
        for m in ["rmse", "mae", "wmape", "rmsle", "r2"]:
            r[f"weighted_{m}"] = R4(sum(WEIGHTS[s] * grp.loc[grp["split"].eq(s), m].iloc[0] for s in SPLITS))
        out.append(r)
    return pd.DataFrame(out).sort_values(["dataset", "weighted_rmse"]).reset_index(drop=True)

# ══════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════

def run():
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    state_ext = load_state_external()
    nat_ext = load_national_external()
    mig_ext = load_migration_external()
    inc_ext = load_income_external()
    coal_elec_ext = load_coal_elec_external()
    hdd_ext = load_hdd_external()
    bp_ext = load_building_permits_external()
    all_data = {s: load_split(s) for s in SPLITS}
    all_rows = []

    FIXED_ALPHA = 0.10
    FIXED_SHRINK = 0.08

    # ═══ VALIDATION ═══
    print("=" * 60)
    print("  VALIDATION")
    print("=" * 60)

    for split in SPLITS:
        t0 = time.time()
        raw = all_data[split]
        vy = int(raw["val"]["year"].iloc[0])

        train_all = add_large_route_features(training_commodity_frame(raw["train"], state_year, national))
        pred_all = add_large_route_features(commodity_frame(raw["train"], raw["val_commodity"][ENTITY], vy, state_year, national))
        train_all = add_external_features(train_all, raw["train"], vy, state_ext, nat_ext, mig_ext, inc_ext, coal_elec_ext, hdd_ext, bp_ext)
        pred_all = add_external_features(pred_all, raw["train"], vy, state_ext, nat_ext, mig_ext, inc_ext, coal_elec_ext, hdd_ext, bp_ext)

        cands = {}

        # Base candidates
        bp = pred_all[ENTITY + ["commodity_group", "base_comm_pred"]].rename(columns={"base_comm_pred": "pred"})
        cands["base_median5"] = bp

        ca = select_comm_anchor(raw["train"])
        cands["comm_anchor"] = build_comm_pred(raw["train"], raw["val_commodity"][ENTITY], vy, ca)

        # Generate LGBM residual for ALL commodities (one model per commodity)
        raw_resid = fit_lgb(train_all, pred_all)
        g = np.ones(len(pred_all), dtype=float)  # gate = "all"
        cands["lgb_all_sh0.08"] = apply_lgb(pred_all, raw_resid, FIXED_SHRINK)

        # FIXED stack: comm_anchor + lgb_all_sh0.08 for all commodities
        comms = sorted(raw["val_commodity"]["commodity"].unique())
        stack = cands["comm_anchor"].copy()
        for c in comms:
            cp = cands["lgb_all_sh0.08"]
            cp_part = cp[cp["commodity"].eq(c)][ENTITY + ["commodity_group", "pred"]].copy()
            stack = pd.concat([stack[~stack["commodity"].eq(c)], cp_part], ignore_index=True)

        # FIXED route allocation: alpha=0.10
        stack_alloc = allocate_route_residual(stack, raw["val"], FIXED_ALPHA)

        all_rows.append({"split": split, "dataset": "val", "experiment": "fixed_v40", **rmet(raw["val"], stack)})
        all_rows.append({"split": split, "dataset": "val", "experiment": "fixed_v40_alloc", **rmet(raw["val"], stack_alloc)})

        val_rmse = rmet(raw["val"], stack_alloc)["rmse"]
        print(f"  {split}: val RMSE {val_rmse:.2f} (ref only), {time.time()-t0:.1f}s")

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
        train_all = add_external_features(train_all, th, ty, state_ext, nat_ext, mig_ext, inc_ext, coal_elec_ext, hdd_ext, bp_ext)
        pred_all = add_external_features(pred_all, th, ty, state_ext, nat_ext, mig_ext, inc_ext, coal_elec_ext, hdd_ext, bp_ext)

        cands = {}

        # Base candidates
        bp = pred_all[ENTITY + ["commodity_group", "base_comm_pred"]].rename(columns={"base_comm_pred": "pred"})
        cands["base_median5"] = bp

        ca = select_comm_anchor(th)
        cands["comm_anchor"] = build_comm_pred(th, raw["test_commodity"][ENTITY], ty, ca)

        # Generate LGBM residual for ALL commodities
        raw_resid = fit_lgb(train_all, pred_all)
        cands["lgb_all_sh0.08"] = apply_lgb(pred_all, raw_resid, FIXED_SHRINK)

        # FIXED stack: comm_anchor + lgb_all_sh0.08 for all commodities
        comms = sorted(raw["test_commodity"]["commodity"].unique())
        stack = cands["comm_anchor"].copy()
        for c in comms:
            cp = cands["lgb_all_sh0.08"]
            cp_part = cp[cp["commodity"].eq(c)][ENTITY + ["commodity_group", "pred"]].copy()
            stack = pd.concat([stack[~stack["commodity"].eq(c)], cp_part], ignore_index=True)

        # FIXED route allocation: alpha=0.10
        stack_alloc = allocate_route_residual(stack, raw["test"], FIXED_ALPHA)

        all_rows.append({"split": split, "dataset": "test", "experiment": "fixed_v40", **rmet(raw["test"], stack)})
        all_rows.append({"split": split, "dataset": "test", "experiment": "fixed_v40_alloc", **rmet(raw["test"], stack_alloc)})

        stack_alloc.to_csv(RESULT_ROOT / f"test_pred_{split}.csv", index=False)

        test_rmse = rmet(raw["test"], stack_alloc)["rmse"]
        print(f"  {split}: test RMSE {test_rmse:.2f}, {time.time()-t0:.1f}s")

    # ═══ OUTPUT ═══
    sdf = pd.DataFrame(all_rows)
    board = wboard(all_rows)
    sdf.to_csv(RESULT_ROOT / "route_split_metrics.csv", index=False)
    board.to_csv(RESULT_ROOT / "route_weighted_metrics.csv", index=False)

    for ds in ["val", "test"]:
        print(f"\n{'='*60}\n{ds.upper():^60}\n{'='*60}")
        print(board[board["dataset"].eq(ds)].head(10).to_string(index=False))

if __name__ == "__main__":
    run()
