from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_log_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLIT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_fixed_year_splits"
DATA_ROOT = PROJECT_ROOT / "processed_data"
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round31_to_40_external_group_residual"
SPLITS = ["split_1", "split_2", "split_3"]
WEIGHTS = {"split_1": 0.2, "split_2": 0.3, "split_3": 0.5}
ROUTE = ["origin", "destination"]
RANDOM_STATE = 20260514
SHRINK_GRID = [0.0, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20, 0.35, 0.50, 0.75, 1.0]
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
warnings.filterwarnings("ignore", message="Skipping features without any observed values.*")


CLUSTERS = {
    "bulk": {"Gravel", "Nonmetal min. prods.", "Building stone", "Metallic ores", "Coal", "Waste/scrap", "Natural sands"},
    "fuel": {"Gasoline", "Fuel oils", "Natural gas/fossil", "Crude petroleum"},
    "ag_food": {
        "Cereal grains",
        "Other ag prods.",
        "Animal feed",
        "Meat/seafood",
        "Milled grain prods.",
        "Other foodstuffs",
        "Alcoholic beverages",
        "Tobacco prods.",
        "Live animals/fish",
    },
    "chemicals": {"Basic chemicals", "Chemical prods.", "Fertilizers", "Pharmaceuticals", "Plastics/rubber"},
    "manufactured": {
        "Articles base metal",
        "Base metals",
        "Machinery",
        "Electronics",
        "Motorized vehicles",
        "Transport equip.",
        "Precision instruments",
        "Furniture",
        "Textiles/leather",
        "Wood prods.",
        "Paper articles",
        "Printed prods.",
        "Misc. mfg. prods.",
    },
}
COMMODITY_TO_GROUP = {commodity: group for group, commodities in CLUSTERS.items() for commodity in commodities}
GROUPS = ["ag_food", "bulk", "chemicals", "fuel", "manufactured", "other"]


def commodity_group(commodity: str) -> str:
    return COMMODITY_TO_GROUP.get(commodity, "other")


def metrics(y, pred) -> dict[str, float]:
    y = np.asarray(y, float)
    pred = np.maximum(np.nan_to_num(np.asarray(pred, float), nan=0.0, posinf=1e12, neginf=0.0), 0.0)
    den = np.sum(np.abs(y))
    return {
        "rmse": float(np.sqrt(np.mean((y - pred) ** 2))),
        "mae": float(mean_absolute_error(y, pred)),
        "wmape": float(np.sum(np.abs(y - pred)) / den) if den else np.nan,
        "rmsle": float(np.sqrt(mean_squared_log_error(np.maximum(y, 0.0), pred))),
        "r2": float(r2_score(y, pred)),
    }


def load_split(split: str) -> dict[str, pd.DataFrame]:
    root = SPLIT_ROOT / split
    return {part: pd.read_csv(root / f"{part}.csv") for part in ["train", "context", "val", "test"]}


def add_group(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["commodity_group"] = out["commodity"].map(commodity_group)
    return out


def add_growth(df: pd.DataFrame, keys: list[str], cols: list[str]) -> pd.DataFrame:
    out = df.sort_values(keys + ["year"]).copy()
    for col in cols:
        if keys:
            grp = out.groupby(keys)[col]
            out[f"{col}_yoy"] = grp.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
            out[f"{col}_diff"] = grp.diff()
            out[f"{col}_chg2"] = grp.diff(2)
        else:
            out[f"{col}_yoy"] = out[col].pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
            out[f"{col}_diff"] = out[col].diff()
            out[f"{col}_chg2"] = out[col].diff(2)
    return out


def load_external() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    frames = []
    simple = [
        ("state_unify_gdp.csv", ["real_GDP"]),
        ("state_unify_ue-rate.csv", ["unemployment_rate"]),
        ("population_by_states.csv", ["population"]),
        ("income_annual.csv", ["median_income"]),
        ("eia_coal_production_by_state.csv", ["coal_production_ktons"]),
        ("eia_coal_electricity_gen_by_state.csv", ["coal_elec_gen_gwh"]),
        ("eia_heating_degree_days_by_state.csv", ["hdd_annual"]),
        ("noaa_pdsi_by_state.csv", ["pdsi_annual_avg"]),
    ]
    for filename, cols in simple:
        df = pd.read_csv(DATA_ROOT / filename)
        frames.append(add_growth(df, ["state_name"], cols))

    crops = pd.read_csv(DATA_ROOT / "usda_crop_production_by_state.csv")
    crops = crops[crops["commodity"].isin(["CORN", "WHEAT", "SOYBEANS"])]
    crop_wide = crops.pivot_table(
        index=["state_name", "year"],
        columns="commodity",
        values=["production_bu", "yield_bu_per_acre"],
        aggfunc="sum",
    )
    crop_wide.columns = [f"crop_{metric.lower()}_{commodity.lower()}" for metric, commodity in crop_wide.columns]
    crop_wide = crop_wide.reset_index()
    frames.append(add_growth(crop_wide, ["state_name"], [c for c in crop_wide.columns if c not in ["state_name", "year"]]))

    pce = pd.read_csv(DATA_ROOT / "pce_by_state_real_2017.csv")
    keep = {
        "Personal consumption expenditures": "pce_total",
        "Goods": "pce_goods",
        "Durable goods": "pce_durable",
        "Nondurable goods": "pce_nondurable",
        "Gasoline and other energy goods": "pce_energy_goods",
        "Food and beverages purchased for off-premises consumption": "pce_food_home",
    }
    pce = pce[pce["category"].isin(keep)].assign(category=lambda x: x["category"].map(keep))
    pce_wide = pce.pivot_table(index=["state_name", "year"], columns="category", values="pce_value", aggfunc="sum").reset_index()
    frames.append(add_growth(pce_wide, ["state_name"], [c for c in pce_wide.columns if c not in ["state_name", "year"]]))

    state_year = frames[0]
    for frame in frames[1:]:
        state_year = state_year.merge(frame, on=["state_name", "year"], how="outer")

    migration = pd.read_csv(DATA_ROOT / "migration_od_annual.csv")
    od_migration = migration.rename(columns={"migrants": "od_migrants"})
    od_migration = add_growth(od_migration, ROUTE, ["od_migrants"])

    national = pd.read_csv(DATA_ROOT / "eia_natgas_electricity_gen_national.csv").merge(
        pd.read_csv(DATA_ROOT / "fao_fertilizer_price_index.csv"), on="year", how="outer"
    )
    national = add_growth(national, [], [c for c in national.columns if c != "year"])
    return state_year, od_migration, national


def state_feature_block(state_year: pd.DataFrame, side: str, feature_year: int) -> pd.DataFrame:
    rows = []
    for lag in [0, 1, 2]:
        part = state_year[state_year["year"].eq(feature_year - lag)].drop(columns=["year"]).copy()
        part = part.add_prefix(f"{side}_lag{lag}_").rename(columns={f"{side}_lag{lag}_state_name": side})
        rows.append(part)
    out = rows[0]
    for part in rows[1:]:
        out = out.merge(part, on=side, how="outer")
    return out


def external_route_features(
    routes: pd.DataFrame,
    target_year: int,
    state_year: pd.DataFrame,
    od_migration: pd.DataFrame,
    national: pd.DataFrame,
) -> pd.DataFrame:
    feature_year = target_year - 3
    out = routes[ROUTE].copy()
    out["target_year"] = target_year
    out["available_through_year"] = feature_year
    for side in ROUTE:
        out = out.merge(state_feature_block(state_year, side, feature_year), on=side, how="left")

    derived = {}
    for col in [c for c in out.columns if c.startswith("origin_lag0_")]:
        base = col.replace("origin_lag0_", "")
        o = f"origin_lag0_{base}"
        d = f"destination_lag0_{base}"
        if d in out:
            derived[f"od_lag0_avg_{base}"] = (out[o] + out[d]) / 2.0
            derived[f"od_lag0_absdiff_{base}"] = (out[o] - out[d]).abs()
            derived[f"od_lag0_sum_{base}"] = out[o] + out[d]
    if derived:
        out = pd.concat([out, pd.DataFrame(derived, index=out.index)], axis=1)

    mig = od_migration[od_migration["year"].eq(feature_year)].drop(columns=["year"])
    out = out.merge(mig, on=ROUTE, how="left")

    nat = national[national["year"].eq(feature_year)].drop(columns=["year"])
    if not nat.empty:
        out = pd.concat([out, pd.DataFrame({f"national_{c}": v for c, v in nat.iloc[0].items()}, index=out.index)], axis=1)

    if not out["available_through_year"].le(target_year - 3).all():
        raise AssertionError(f"Leakage check failed for target_year={target_year}")
    return out


def route_target(history: pd.DataFrame, target_year: int) -> pd.DataFrame:
    return history[history["year"].eq(target_year)].groupby(ROUTE, as_index=False)["tons"].sum().rename(columns={"tons": "target"})


def group_target(history: pd.DataFrame, target_year: int) -> pd.DataFrame:
    hist = add_group(history[history["year"].eq(target_year)])
    return hist.groupby(ROUTE + ["commodity_group"], as_index=False)["tons"].sum().rename(columns={"tons": "target_group"})


def group_base(history: pd.DataFrame, routes: pd.DataFrame, target_year: int) -> pd.DataFrame:
    years = [target_year - 5, target_year - 4, target_year - 3]
    hist = add_group(history[history["year"].isin(years)])
    table = (
        hist.groupby(ROUTE + ["commodity_group", "year"], as_index=False)["tons"]
        .sum()
        .pivot_table(index=ROUTE + ["commodity_group"], columns="year", values="tons", aggfunc="sum")
        .reindex(columns=years)
    )
    pred = table.median(axis=1, skipna=True).fillna(0.0).reset_index(name="base_group_pred") if not table.empty else pd.DataFrame()
    grid = routes[ROUTE].merge(pd.DataFrame({"commodity_group": GROUPS}), how="cross")
    out = grid.merge(pred, on=ROUTE + ["commodity_group"], how="left")
    out["base_group_pred"] = out["base_group_pred"].fillna(0.0)
    return out


def route_base_from_group(group_df: pd.DataFrame) -> pd.DataFrame:
    return group_df.groupby(ROUTE, as_index=False)["base_group_pred"].sum().rename(columns={"base_group_pred": "base_pred"})


def group_history_features(history: pd.DataFrame, routes: pd.DataFrame, target_year: int) -> pd.DataFrame:
    years = [target_year - 5, target_year - 4, target_year - 3]
    hist = add_group(history[history["year"].isin(years)])
    table = (
        hist.groupby(ROUTE + ["commodity_group", "year"], as_index=False)["tons"]
        .sum()
        .pivot_table(index=ROUTE + ["commodity_group"], columns="year", values="tons", aggfunc="sum")
        .reindex(columns=years)
        .fillna(0.0)
    )
    out = table.reset_index().rename(columns={years[0]: "group_tons_lag5", years[1]: "group_tons_lag4", years[2]: "group_tons_lag3"})
    lag_cols = ["group_tons_lag5", "group_tons_lag4", "group_tons_lag3"]
    out["group_avg3"] = out[lag_cols].mean(axis=1)
    out["group_std3"] = out[lag_cols].std(axis=1).fillna(0.0)
    out["group_trend"] = out["group_tons_lag3"] - out["group_tons_lag5"]
    out["group_ratio_lag3_lag5"] = (out["group_tons_lag3"] + 1.0) / (out["group_tons_lag5"] + 1.0)
    grid = routes[ROUTE].merge(pd.DataFrame({"commodity_group": GROUPS}), how="cross")
    return grid.merge(out, on=ROUTE + ["commodity_group"], how="left").fillna(0.0)


def make_group_dataset(
    history: pd.DataFrame,
    routes: pd.DataFrame,
    target_year: int,
    state_year: pd.DataFrame,
    od_migration: pd.DataFrame,
    national: pd.DataFrame,
    include_target: bool,
) -> pd.DataFrame:
    base = group_base(history, routes, target_year)
    ghist = group_history_features(history, routes, target_year)
    external = external_route_features(routes, target_year, state_year, od_migration, national)
    df = base.merge(ghist, on=ROUTE + ["commodity_group"], how="left").merge(external, on=ROUTE, how="left")
    df["is_intrastate"] = df["origin"].eq(df["destination"]).astype(int)
    route_total = df.groupby(ROUTE)["base_group_pred"].transform("sum").replace(0.0, np.nan)
    df["base_group_share"] = df["base_group_pred"] / route_total
    df["base_group_share"] = df["base_group_share"].fillna(0.0)
    if include_target:
        target = group_target(history, target_year)
        df = df.merge(target, on=ROUTE + ["commodity_group"], how="left")
        df["target_group"] = df["target_group"].fillna(0.0)
    return df


def rolling_train_group_dataset(train: pd.DataFrame, state_year: pd.DataFrame, od_migration: pd.DataFrame, national: pd.DataFrame) -> pd.DataFrame:
    years = sorted(train["year"].unique())
    lo = min(years)
    frames = []
    for target_year in years:
        if target_year - 5 < lo:
            continue
        routes = route_target(train, int(target_year))[ROUTE]
        history = train[train["year"].le(target_year - 3)]
        frames.append(make_group_dataset(history, routes, int(target_year), state_year, od_migration, national, include_target=True))
    return pd.concat(frames, ignore_index=True)


def preprocess(linear: bool, feature_cols: list[str]) -> ColumnTransformer:
    categorical = ["origin", "destination", "commodity_group"]
    numeric = [c for c in feature_cols if c not in categorical]
    num_steps = [("imputer", SimpleImputer(strategy="median", add_indicator=True))]
    if linear:
        num_steps.append(("scale", StandardScaler(with_mean=False)))
    return ColumnTransformer(
        [("num", Pipeline(num_steps), numeric), ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)],
        remainder="drop",
        sparse_threshold=0.3,
    )


def model_specs(feature_cols: list[str]) -> dict[str, tuple[Pipeline, str, str]]:
    return {
        "r31_group_ridge_logratio_all_external": (
            Pipeline([("prep", preprocess(True, feature_cols)), ("model", Ridge(alpha=300.0))]),
            "logratio",
            "all",
        ),
        "r32_group_ridge_residual_all_external": (
            Pipeline([("prep", preprocess(True, feature_cols)), ("model", Ridge(alpha=500.0))]),
            "residual",
            "all",
        ),
        "r33_group_ridge_relative_all_external": (
            Pipeline([("prep", preprocess(True, feature_cols)), ("model", Ridge(alpha=500.0))]),
            "relative",
            "all",
        ),
        "r34_group_tree_logratio_all_external": (
            Pipeline(
                [
                    ("prep", preprocess(False, feature_cols)),
                    ("model", DecisionTreeRegressor(max_depth=5, min_samples_leaf=80, random_state=RANDOM_STATE)),
                ]
            ),
            "logratio",
            "all",
        ),
        "r35_group_small_extratrees_logratio_all_external": (
            Pipeline(
                [
                    ("prep", preprocess(False, feature_cols)),
                    ("model", ExtraTreesRegressor(n_estimators=30, max_depth=5, min_samples_leaf=80, max_features=0.35, random_state=RANDOM_STATE, n_jobs=1)),
                ]
            ),
            "logratio",
            "all",
        ),
    }


def fit_predict(model: Pipeline, target_kind: str, train_df: pd.DataFrame, pred_df: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
    base = train_df["base_group_pred"].to_numpy(float)
    target = train_df["target_group"].to_numpy(float)
    if target_kind == "logratio":
        y = np.log((target + 1.0) / (base + 1.0)).clip(-3.0, 3.0)
        model.fit(train_df[feature_cols], y)
        return pred_df["base_group_pred"].to_numpy(float) * np.exp(model.predict(pred_df[feature_cols]))
    if target_kind == "relative":
        y = ((target - base) / np.maximum(base, 1.0)).clip(-3.0, 3.0)
        model.fit(train_df[feature_cols], y)
        return pred_df["base_group_pred"].to_numpy(float) * (1.0 + model.predict(pred_df[feature_cols]))
    y = (target - base).clip(-50000.0, 50000.0)
    model.fit(train_df[feature_cols], y)
    return pred_df["base_group_pred"].to_numpy(float) + model.predict(pred_df[feature_cols])


def route_pred_from_group(group_df: pd.DataFrame, pred_col: str) -> pd.DataFrame:
    return group_df.assign(group_pred=lambda x: np.maximum(x[pred_col], 0.0)).groupby(ROUTE, as_index=False)["group_pred"].sum().rename(columns={"group_pred": "pred"})


def choose_alpha(val_frames: list[pd.DataFrame], val_route_targets: list[pd.DataFrame], raw_preds: list[np.ndarray]) -> tuple[float, list[dict[str, float]]]:
    rows = []
    best_alpha, best_score = 0.0, np.inf
    for alpha in SHRINK_GRID:
        split_scores = []
        for split, frame, target, raw in zip(SPLITS, val_frames, val_route_targets, raw_preds):
            tmp = frame.copy()
            tmp["blend_group_pred"] = (1.0 - alpha) * tmp["base_group_pred"].to_numpy(float) + alpha * raw
            pred = route_pred_from_group(tmp, "blend_group_pred")
            merged = target.merge(pred, on=ROUTE, how="left")
            split_scores.append({"split": split, **metrics(merged["target"], merged["pred"])})
        score = float(sum(WEIGHTS[row["split"]] * row["rmse"] for row in split_scores))
        rows.append({"alpha": alpha, "val_weighted_rmse": score})
        if score < best_score:
            best_alpha, best_score = alpha, score
    return best_alpha, rows


def leaderboard(metric_df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    rows = []
    for exp, group in metric_df[metric_df["dataset"].eq(dataset)].groupby("experiment"):
        if set(group["split"]) != set(SPLITS):
            continue
        row = {"experiment": exp, "dataset": dataset}
        if group["alpha"].notna().any():
            row["alpha"] = float(group["alpha"].dropna().iloc[0])
        else:
            row["alpha"] = np.nan
        for metric in ["rmse", "mae", "wmape", "rmsle", "r2"]:
            row[f"weighted_{metric}"] = float(sum(WEIGHTS[s] * group.loc[group["split"].eq(s), metric].iloc[0] for s in SPLITS))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("weighted_rmse").reset_index(drop=True)


def group_specific_feature_sets(all_features: list[str]) -> dict[str, list[str]]:
    base = [c for c in all_features if not c.startswith(("origin_lag", "destination_lag", "od_lag", "national_", "od_migrants"))]
    feature_sets = {"all": all_features}
    groups = {
        "ag_food": ["crop_", "pdsi", "pce_food", "population", "real_GDP", "od_migrants"],
        "bulk": ["coal_", "real_GDP", "population", "pce_goods"],
        "chemicals": ["dap_price", "urea_price", "crop_", "real_GDP", "pce_goods"],
        "fuel": ["hdd", "pce_energy", "natgas", "real_GDP", "population"],
        "manufactured": ["real_GDP", "unemployment", "pce_goods", "pce_durable", "population", "od_migrants"],
        "other": ["real_GDP", "unemployment", "population", "pce_total", "od_migrants"],
    }
    for group, needles in groups.items():
        selected = list(base)
        selected.extend([c for c in all_features if any(n in c for n in needles)])
        feature_sets[group] = sorted(set(selected), key=selected.index)
    return feature_sets


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, od_migration, national = load_external()
    metric_rows = []
    alpha_rows = []
    leakage_rows = []
    train_frames: list[pd.DataFrame] = []
    val_frames: list[pd.DataFrame] = []
    test_frames: list[pd.DataFrame] = []
    val_targets: list[pd.DataFrame] = []
    test_targets: list[pd.DataFrame] = []

    for split in SPLITS:
        raw = load_split(split)
        val_year = int(raw["val"]["year"].iloc[0])
        test_year = int(raw["test"]["year"].iloc[0])
        train_df = rolling_train_group_dataset(raw["train"], state_year, od_migration, national)
        val_routes = raw["val"][ROUTE]
        test_routes = raw["test"][ROUTE]
        val_df = make_group_dataset(raw["train"], val_routes, val_year, state_year, od_migration, national, include_target=False)
        test_hist = pd.concat([raw["train"], raw["context"]], ignore_index=True)
        test_df = make_group_dataset(test_hist, test_routes, test_year, state_year, od_migration, national, include_target=False)
        train_frames.append(train_df)
        val_frames.append(val_df)
        test_frames.append(test_df)
        val_targets.append(raw["val"].rename(columns={"tons": "target"}))
        test_targets.append(raw["test"].rename(columns={"tons": "target"}))
        leakage_rows.extend(
            [
                {"split": split, "dataset": "val", "target_year": val_year, "max_available_year": int(val_df["available_through_year"].max())},
                {"split": split, "dataset": "test", "target_year": test_year, "max_available_year": int(test_df["available_through_year"].max())},
            ]
        )
        for dataset, frame, target in [("val", val_df, val_targets[-1]), ("test", test_df, test_targets[-1])]:
            base_pred = route_pred_from_group(frame, "base_group_pred")
            merged = target.merge(base_pred, on=ROUTE, how="left")
            metric_rows.append({"experiment": "commodity_group_median_baseline", "alpha": np.nan, "split": split, "dataset": dataset, **metrics(merged["target"], merged["pred"])})

    pd.DataFrame(leakage_rows).to_csv(RESULT_ROOT / "leakage_audit.csv", index=False)
    all_cols = [c for c in train_frames[0].columns if c not in ["target_group"]]
    combined_train = pd.concat(train_frames, ignore_index=True)
    feature_cols = [c for c in all_cols if c in ["origin", "destination", "commodity_group"] or combined_train[c].notna().any()]
    feature_sets = group_specific_feature_sets(feature_cols)
    pd.DataFrame({"feature": feature_cols}).to_csv(RESULT_ROOT / "feature_columns_all.csv", index=False)

    for model_name, (model, target_kind, feature_set_name) in model_specs(feature_cols).items():
        cols = feature_sets[feature_set_name]
        val_raws, test_raws = [], []
        for train_df, val_df, test_df in zip(train_frames, val_frames, test_frames):
            val_raws.append(fit_predict(model, target_kind, train_df, val_df, cols))
            test_raws.append(fit_predict(model, target_kind, train_df, test_df, cols))
        alpha, rows = choose_alpha(val_frames, val_targets, val_raws)
        alpha_rows.extend([{**r, "experiment": model_name} for r in rows])
        print(f"{model_name}: alpha={alpha}")
        for split, val_df, test_df, val_target, test_target, val_raw, test_raw in zip(SPLITS, val_frames, test_frames, val_targets, test_targets, val_raws, test_raws):
            for dataset, frame, target, raw in [("val", val_df, val_target, val_raw), ("test", test_df, test_target, test_raw)]:
                tmp = frame.copy()
                tmp["pred_group"] = (1.0 - alpha) * tmp["base_group_pred"].to_numpy(float) + alpha * raw
                pred = route_pred_from_group(tmp, "pred_group")
                merged = target.merge(pred, on=ROUTE, how="left")
                metric_rows.append({"experiment": model_name, "alpha": alpha, "split": split, "dataset": dataset, **metrics(merged["target"], merged["pred"])})

    # Round 36-40: group-specialized Ridge models with feature subsets and shared alpha selection.
    for group in GROUPS:
        cols = feature_sets[group]
        model_name = f"r36_40_{group}_ridge_logratio_external_subset"
        val_raws, test_raws = [], []
        for train_df, val_df, test_df in zip(train_frames, val_frames, test_frames):
            model = Pipeline([("prep", preprocess(True, cols)), ("model", Ridge(alpha=250.0))])
            train_g = train_df[train_df["commodity_group"].eq(group)].copy()
            val_g = val_df[val_df["commodity_group"].eq(group)].copy()
            test_g = test_df[test_df["commodity_group"].eq(group)].copy()
            val_raw = val_g["base_group_pred"].to_numpy(float).copy()
            test_raw = test_g["base_group_pred"].to_numpy(float).copy()
            if len(train_g) > 0 and train_g["target_group"].sum() > 0:
                val_raw = fit_predict(model, "logratio", train_g, val_g, cols)
                test_raw = fit_predict(model, "logratio", train_g, test_g, cols)
            val_full = val_df["base_group_pred"].to_numpy(float).copy()
            test_full = test_df["base_group_pred"].to_numpy(float).copy()
            val_full[val_df["commodity_group"].eq(group).to_numpy()] = val_raw
            test_full[test_df["commodity_group"].eq(group).to_numpy()] = test_raw
            val_raws.append(val_full)
            test_raws.append(test_full)
        alpha, rows = choose_alpha(val_frames, val_targets, val_raws)
        alpha_rows.extend([{**r, "experiment": model_name} for r in rows])
        print(f"{model_name}: alpha={alpha}")
        for split, val_df, test_df, val_target, test_target, val_raw, test_raw in zip(SPLITS, val_frames, test_frames, val_targets, test_targets, val_raws, test_raws):
            for dataset, frame, target, raw in [("val", val_df, val_target, val_raw), ("test", test_df, test_target, test_raw)]:
                tmp = frame.copy()
                tmp["pred_group"] = (1.0 - alpha) * tmp["base_group_pred"].to_numpy(float) + alpha * raw
                pred = route_pred_from_group(tmp, "pred_group")
                merged = target.merge(pred, on=ROUTE, how="left")
                metric_rows.append({"experiment": model_name, "alpha": alpha, "split": split, "dataset": dataset, **metrics(merged["target"], merged["pred"])})

    metric_df = pd.DataFrame(metric_rows)
    metric_df.to_csv(RESULT_ROOT / "split_metrics.csv", index=False)
    pd.DataFrame(alpha_rows).to_csv(RESULT_ROOT / "alpha_grid.csv", index=False)
    for dataset in ["val", "test"]:
        board = leaderboard(metric_df, dataset)
        board.to_csv(RESULT_ROOT / f"{dataset}_weighted_leaderboard.csv", index=False)
        print(f"\n{dataset} leaderboard")
        print(board.to_string(index=False))


if __name__ == "__main__":
    run()
