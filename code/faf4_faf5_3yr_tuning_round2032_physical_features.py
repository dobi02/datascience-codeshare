"""Round 2032: Add granular physical model features (FHWA highway spending + USDA county crop yields) to R2030 architecture.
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

RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round2032_physical_features"
RANDOM_STATE = 20260527
R4 = lambda x: float(round(x, 4))

# ══════════════════════════════════════════════════════════════════
# EXTERNAL DATA LOADERS (same as R2026 / R2030)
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
    ue = ue.rename(columns={c: c.lower().replace(" ","_") for c in ue.columns})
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

    # -- Migration OD (same as R2026) --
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

    # -- Income (same as R2026) --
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

    # -- Coal electricity generation (same as R2026) --
    if coal_elec_ext is not None and not coal_elec_ext.empty:
        coal_fy = coal_elec_ext[coal_elec_ext["year"] == fy].drop(columns=["year"]).set_index("state_name")
        coal_dict = coal_fy["coal_elec_gen_gwh"].to_dict() if "coal_elec_gen_gwh" in coal_fy.columns else {}
        if coal_dict:
            out["o_coal_gen"] = out["origin"].map(coal_dict).fillna(0.0)
            out["d_coal_gen"] = out["destination"].map(coal_dict).fillna(0.0)

    # -- Heating degree days (same as R2026) --
    if hdd_ext is not None and not hdd_ext.empty:
        hdd_fy = hdd_ext[hdd_ext["year"] == fy].drop(columns=["year"]).set_index("state_name")
        hdd_dict = hdd_fy["hdd"].to_dict() if "hdd" in hdd_fy.columns else {}
        if hdd_dict:
            out["o_hdd"] = out["origin"].map(hdd_dict).fillna(0.0)
            out["d_hdd"] = out["destination"].map(hdd_dict).fillna(0.0)

    # -- Building permits (same as R2030) --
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

    # -- FHWA Highway Spending (new for R2032) --
    fhwa = pd.read_csv(PROJECT_ROOT / "processed_data" / "fhwa_highway_spending_by_state.csv")
    if not fhwa.empty:
        fhwa_fy = fhwa[fhwa["year"] == fy].drop(columns=["year"]).set_index("state")
        for col in ["capital_outlay", "total_disbursements"]:
            if col in fhwa_fy.columns:
                col_dict = fhwa_fy[col].to_dict()
                out[f"o_{col}"] = out["origin"].map(col_dict).fillna(0.0)
                out[f"d_{col}"] = out["destination"].map(col_dict).fillna(0.0)
        fhwa_yrs = fhwa[fhwa["year"].isin([fy - 2, fy - 1, fy])].copy()
        if not fhwa_yrs.empty:
            for col in ["capital_outlay", "total_disbursements"]:
                if col in fhwa_yrs.columns:
                    avg_dict = fhwa_yrs.groupby("state")[col].mean().to_dict()
                    out[f"o_{col}_avg3"] = out["origin"].map(avg_dict).fillna(0.0)
                    out[f"d_{col}_avg3"] = out["destination"].map(avg_dict).fillna(0.0)
                    out[f"o_{col}_growth"] = out[f"o_{col}"] / out[f"o_{col}_avg3"].replace(0, np.nan).fillna(1.0)
                    out[f"d_{col}_growth"] = out[f"d_{col}"] / out[f"d_{col}_avg3"].replace(0, np.nan).fillna(1.0)
        # route aggregates
        for col in ["capital_outlay", "total_disbursements"]:
            o_col = f"o_{col}"
            d_col = f"d_{col}"
            if o_col in out.columns and d_col in out.columns:
                out[f"route_{col}"] = (out[o_col] + out[d_col]) / 2.0
            o_g = f"o_{col}_growth"
            d_g = f"d_{col}_growth"
            if o_g in out.columns and d_g in out.columns:
                out[f"route_{col}_growth"] = (out[o_g] + out[d_g]) / 2.0
        # construction-intensity interaction
        gravel_gate = out["commodity"].isin(["Gravel", "Natural sands", "Nonmetal min. prods.", "Building stone"]).astype(float)
        if "route_capital_outlay" in out.columns:
            out["capital_outlay_x_gravel_gate"] = out["route_capital_outlay"] * gravel_gate

    # -- Route-level aggregates (mean of origin and destination) for new features --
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


def add_crop_features(frame, target_year):
    """Add USDA county crop yield state-aggregated features."""
    out = frame.copy()
    fy = target_year - 3
    crop = pd.read_csv(PROJECT_ROOT / "processed_data" / "usda_county_crop_yield_state_agg.csv")
    # USDA state names are ALL CAPS; normalize to title case to match origin/destination
    crop["state_name"] = crop["state_name"].str.title()

    metrics_map = {
        "WHEAT": [("avg_yield_bu_per_acre", "wheat_yield"), ("total_production_bu", "wheat_prod")],
        "CORN": [("avg_yield_bu_per_acre", "corn_yield"), ("total_production_bu", "corn_prod")],
        "SOYBEANS": [("avg_yield_bu_per_acre", "soy_yield"), ("total_production_bu", "soy_prod")],
    }

    parts = []
    for comm, pairs in metrics_map.items():
        sub = crop[crop["commodity"] == comm][["state_name", "year"] + [p[0] for p in pairs]].copy()
        rename = {p[0]: p[1] for p in pairs}
        sub = sub.rename(columns=rename)
        parts.append(sub)

    wide = parts[0]
    for p in parts[1:]:
        wide = wide.merge(p, on=["state_name", "year"], how="outer")
    wide = wide.fillna(0.0)

    # FY values
    fy_df = wide[wide["year"] == fy].drop(columns=["year"]).set_index("state_name")
    for col in ["wheat_yield", "wheat_prod", "corn_yield", "corn_prod", "soy_yield", "soy_prod"]:
        if col in fy_df.columns:
            d = fy_df[col].to_dict()
            out[f"o_{col}"] = out["origin"].map(d).fillna(0.0)
            out[f"d_{col}"] = out["destination"].map(d).fillna(0.0)

    # 3-year averages and growth rates
    yrs_df = wide[wide["year"].isin([fy - 2, fy - 1, fy])].copy()
    if not yrs_df.empty:
        avg = yrs_df.groupby("state_name")[["wheat_yield", "wheat_prod", "corn_yield", "corn_prod", "soy_yield", "soy_prod"]].mean()
        for col in avg.columns:
            d = avg[col].to_dict()
            out[f"o_{col}_avg3"] = out["origin"].map(d).fillna(0.0)
            out[f"d_{col}_avg3"] = out["destination"].map(d).fillna(0.0)
            out[f"o_{col}_growth"] = out[f"o_{col}"] / out[f"o_{col}_avg3"].replace(0, np.nan).fillna(1.0)
            out[f"d_{col}_growth"] = out[f"d_{col}"] / out[f"d_{col}_avg3"].replace(0, np.nan).fillna(1.0)

    # Route aggregates
    for col in ["wheat_yield", "wheat_prod", "corn_yield", "corn_prod", "soy_yield", "soy_prod"]:
        o_col = f"o_{col}"
        d_col = f"d_{col}"
        if o_col in out.columns and d_col in out.columns:
            out[f"route_{col}"] = (out[o_col] + out[d_col]) / 2.0
        o_g = f"o_{col}_growth"
        d_g = f"d_{col}_growth"
        if o_g in out.columns and d_g in out.columns:
            out[f"route_{col}_growth"] = (out[o_g] + out[d_g]) / 2.0

    # Commodity-specific interactions
    cereal_gate = out["commodity"].isin(["Cereal grains", "Other ag prods.", "Animal feed"]).astype(float)
    if "route_wheat_yield" in out.columns and "route_corn_yield" in out.columns:
        out["crop_yield_x_cereal"] = (out["route_wheat_yield"] + out["route_corn_yield"]) / 2.0 * cereal_gate
    if "route_wheat_prod" in out.columns and "route_corn_prod" in out.columns:
        out["crop_prod_x_cereal"] = (out["route_wheat_prod"] + out["route_corn_prod"]) / 2.0 * cereal_gate

    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)

# ══════════════════════════════════════════════════════════════════
# BASE (commodity-level)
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
# H25: ROUTE-LEVEL BASE + SHARE DECOMPOSITION
# ══════════════════════════════════════════════════════════════════

def build_route_median_share_pred(history, tgt_e, tgt_y):
    """Route-level median3 base decomposed by commodity share."""
    yrs = [tgt_y - 5, tgt_y - 4, tgt_y - 3]
    route_year = history[history["year"].isin(yrs)].groupby(ROUTE + ["year"], as_index=False)["tons"].sum()
    wide = route_year.pivot_table(index=ROUTE, columns="year", values="tons", aggfunc="sum").reindex(columns=yrs).fillna(0.0)
    wide["route_median3"] = wide.median(axis=1)
    wide["route_wmean3"] = 0.2 * wide[yrs[0]] + 0.3 * wide[yrs[1]] + 0.5 * wide[yrs[2]]
    wide = wide.reset_index()
    # Commodity share from recent year
    latest = history[history["year"].eq(tgt_y - 3)]
    comm_latest = latest.groupby(ENTITY, as_index=False)["tons"].sum().rename(columns={"tons": "comm_latest"})
    route_latest = latest.groupby(ROUTE, as_index=False)["tons"].sum().rename(columns={"tons": "route_latest"})
    share = comm_latest.merge(route_latest, on=ROUTE, how="left")
    share["share"] = (share["comm_latest"] / share["route_latest"].replace(0, np.nan)).fillna(0.0)
    # Also compute share from 3-year average
    comm_avg = history[history["year"].isin(yrs)].groupby(ENTITY, as_index=False)["tons"].sum().rename(columns={"tons": "comm_avg"})
    route_avg = history[history["year"].isin(yrs)].groupby(ROUTE, as_index=False)["tons"].sum().rename(columns={"tons": "route_avg"})
    share_avg = comm_avg.merge(route_avg, on=ROUTE, how="left")
    share_avg["share_avg"] = (share_avg["comm_avg"] / share_avg["route_avg"].replace(0, np.nan)).fillna(0.0)
    # Merge
    out = tgt_e[ENTITY].merge(wide[ROUTE + ["route_median3", "route_wmean3"]], on=ROUTE, how="left")
    out = out.merge(share[ENTITY + ["share"]], on=ENTITY, how="left")
    out = out.merge(share_avg[ENTITY + ["share_avg"]], on=ENTITY, how="left")
    # Use recent share if available, else avg share
    out["use_share"] = out["share"].fillna(out["share_avg"]).fillna(0.0)
    out["pred"] = np.clip(out["route_median3"].fillna(0.0) * out["use_share"], 0.0, None)
    out["commodity_group"] = out["commodity"]
    return out[ENTITY + ["commodity_group", "pred"]]

def build_route_wmean_share_pred(history, tgt_e, tgt_y):
    """Route-level wmean3 base decomposed by commodity share."""
    yrs = [tgt_y - 5, tgt_y - 4, tgt_y - 3]
    route_year = history[history["year"].isin(yrs)].groupby(ROUTE + ["year"], as_index=False)["tons"].sum()
    wide = route_year.pivot_table(index=ROUTE, columns="year", values="tons", aggfunc="sum").reindex(columns=yrs).fillna(0.0)
    wide["route_wmean3"] = 0.2 * wide[yrs[0]] + 0.3 * wide[yrs[1]] + 0.5 * wide[yrs[2]]
    wide = wide.reset_index()
    # Share from recent year
    latest = history[history["year"].eq(tgt_y - 3)]
    comm_latest = latest.groupby(ENTITY, as_index=False)["tons"].sum().rename(columns={"tons": "comm_latest"})
    route_latest = latest.groupby(ROUTE, as_index=False)["tons"].sum().rename(columns={"tons": "route_latest"})
    share = comm_latest.merge(route_latest, on=ROUTE, how="left")
    share["share"] = (share["comm_latest"] / share["route_latest"].replace(0, np.nan)).fillna(0.0)
    # 3yr avg share
    comm_avg = history[history["year"].isin(yrs)].groupby(ENTITY, as_index=False)["tons"].sum().rename(columns={"tons": "comm_avg"})
    route_avg = history[history["year"].isin(yrs)].groupby(ROUTE, as_index=False)["tons"].sum().rename(columns={"tons": "route_avg"})
    share_avg = comm_avg.merge(route_avg, on=ROUTE, how="left")
    share_avg["share_avg"] = (share_avg["comm_avg"] / share_avg["route_avg"].replace(0, np.nan)).fillna(0.0)
    out = tgt_e[ENTITY].merge(wide[ROUTE + ["route_wmean3"]], on=ROUTE, how="left")
    out = out.merge(share[ENTITY + ["share"]], on=ENTITY, how="left")
    out = out.merge(share_avg[ENTITY + ["share_avg"]], on=ENTITY, how="left")
    out["use_share"] = out["share"].fillna(out["share_avg"]).fillna(0.0)
    out["pred"] = np.clip(out["route_wmean3"].fillna(0.0) * out["use_share"], 0.0, None)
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
# STATE/ROUTE RESIDUAL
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
# LIGHTGBM
# ══════════════════════════════════════════════════════════════════

def _rcols(frame):
    blocked = {"target","log_residual","target_year","base_rank_pct","route_base_rank_pct_local","comm_base_rank_pct_local"}
    return [c for c in frame.columns if c not in blocked and c not in ENTITY and c != "commodity_group" and pd.api.types.is_numeric_dtype(frame[c])]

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
    state_ext = load_state_external()
    nat_ext = load_national_external()
    mig_ext = load_migration_external()
    inc_ext = load_income_external()
    coal_elec_ext = load_coal_elec_external()
    hdd_ext = load_hdd_external()
    bp_ext = load_building_permits_external()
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
        train_all = add_external_features(train_all, raw["train"], vy, state_ext, nat_ext, mig_ext, inc_ext, coal_elec_ext, hdd_ext, bp_ext)
        pred_all = add_external_features(pred_all, raw["train"], vy, state_ext, nat_ext, mig_ext, inc_ext, coal_elec_ext, hdd_ext, bp_ext)
        train_all = add_crop_features(train_all, vy)
        pred_all = add_crop_features(pred_all, vy)

        cands = {}
        cand_params: dict[str, tuple] = {}

        bp = pred_all[ENTITY + ["commodity_group", "base_comm_pred"]].rename(columns={"base_comm_pred": "pred"})
        cands["base_median3"] = bp
        val_base_sse[split] = comm_sse(raw["val_commodity"], bp)

        ca = select_comm_anchor(raw["train"])
        cap = build_comm_pred(raw["train"], raw["val_commodity"][ENTITY], vy, ca)
        cands["comm_anchor"] = cap
        n_wm = sum(1 for v in ca.values() if v == "wmean3")

        # H25: Route-level base candidates
        rmp = build_route_median_share_pred(raw["train"], raw["val_commodity"][ENTITY], vy)
        cands["route_median_share"] = rmp
        rwp = build_route_wmean_share_pred(raw["train"], raw["val_commodity"][ENTITY], vy)
        cands["route_wmean_share"] = rwp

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
            for sh in [0.05, 0.08, 0.10]:
                cands[f"lgb_{gn}_sh{sh:.2f}"] = apply_lgb(pred_all, raw_resid, sh, g)

        val_cands[split] = cands
        val_params[split] = cand_params
        n_st = sum(1 for k in cand_params if cand_params[k][0] == "st")
        n_rt = sum(1 for k in cand_params if cand_params[k][0] == "rt")
        print(f"  {split}: anchor {n_wm}/{len(ca)} wm3, st:{n_st} rt:{n_rt}, {len(cands)} total, {time.time()-t0:.1f}s")

    # ═══ GREEDY + ALLOC ═══
    print("\n" + "=" * 60)
    print("  GREEDY + ROUTE ALLOCATION")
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
        all_rows.append({"split": split, "dataset": "val", "experiment": "greedy_v32", **rmet(raw["val"], stack)})

        best_alloc_name = "greedy_v32"
        best_alloc_rmse = pr
        best_alloc_stack = stack
        for alpha in [0.03, 0.05, 0.08, 0.10]:
            ap = allocate_route_residual(stack, raw["val"], alpha)
            nr = rmet(raw["val"], ap)["rmse"]
            if nr < best_alloc_rmse - 0.01:
                best_alloc_rmse = nr
                best_alloc_name = f"greedy_v32_alloc{alpha:.2f}"
                best_alloc_stack = ap
        all_rows.append({"split": split, "dataset": "val", "experiment": best_alloc_name, **rmet(raw["val"], best_alloc_stack)})
        print(f"  {split}: added {len(added)}, RMSE {pr:.2f}, alloc-best {best_alloc_name} RMSE {best_alloc_rmse:.2f}")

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
        train_all = add_external_features(train_all, th, ty, state_ext, nat_ext, mig_ext, inc_ext, coal_elec_ext, hdd_ext, bp_ext)
        pred_all = add_external_features(pred_all, th, ty, state_ext, nat_ext, mig_ext, inc_ext, coal_elec_ext, hdd_ext, bp_ext)
        train_all = add_crop_features(train_all, ty)
        pred_all = add_crop_features(pred_all, ty)

        bp = pred_all[ENTITY + ["commodity_group", "base_comm_pred"]].rename(columns={"base_comm_pred": "pred"})
        all_rows.append({"split": split, "dataset": "test", "experiment": "base_median3", **rmet(raw["test"], bp)})
        tc = {"base_median3": bp}

        ca = select_comm_anchor(th)
        tc["comm_anchor"] = build_comm_pred(th, raw["test_commodity"][ENTITY], ty, ca)
        tc["route_median_share"] = build_route_median_share_pred(th, raw["test_commodity"][ENTITY], ty)
        tc["route_wmean_share"] = build_route_wmean_share_pred(th, raw["test_commodity"][ENTITY], ty)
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
            for sh in [0.05, 0.08, 0.10]:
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
        all_rows.append({"split": split, "dataset": "test", "experiment": "greedy_v32", **rmet(raw["test"], ts)})

        val_alloc_alpha = None
        for alpha in [0.03, 0.05, 0.08, 0.10]:
            if best_alloc_name == f"greedy_v32_alloc{alpha:.2f}":
                val_alloc_alpha = alpha
                break
        if val_alloc_alpha is not None:
            ts_alloc = allocate_route_residual(ts, raw["test"], val_alloc_alpha)
            all_rows.append({"split": split, "dataset": "test", "experiment": best_alloc_name, **rmet(raw["test"], ts_alloc)})
            ts_alloc.to_csv(RESULT_ROOT / f"test_pred_{split}.csv", index=False)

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
        for ct in ["comm_anchor", "st_", "rt_", "lgb_", "route_median_share", "route_wmean_share"]:
            cnt = sum(1 for x in sdf2["candidate"] if ct in x)
            print(f"  {ct}: {cnt} selections")
        bst = sdf2.groupby("commodity")["imp_pct"].mean().sort_values(ascending=False)
        print(f"\n=== Top improved commodities ===")
        print(bst.head(15).to_string())

if __name__ == "__main__":
    run()
