from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_log_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from lightgbm import LGBMRegressor
except Exception:  # pragma: no cover
    LGBMRegressor = None

try:
    from xgboost import XGBRegressor
except Exception:  # pragma: no cover
    XGBRegressor = None


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLIT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_fixed_year_splits"
DATA_ROOT = PROJECT_ROOT / "processed_data"
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round14_external_residual"
SPLITS = ["split_1", "split_2", "split_3"]
WEIGHTS = {"split_1": 0.2, "split_2": 0.3, "split_3": 0.5}
ROUTE = ["origin", "destination"]
RANDOM_STATE = 20260513
SHRINK_GRID = [0.0, 0.025, 0.05, 0.1, 0.15, 0.2, 0.35, 0.5, 0.75, 1.0]
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
warnings.filterwarnings("ignore", message="Skipping features without any observed values.*")


def load_split(split: str) -> dict[str, pd.DataFrame]:
    root = SPLIT_ROOT / split
    return {part: pd.read_csv(root / f"{part}.csv") for part in ["train", "context", "val", "test"]}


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


def weighted_leaderboard(metric_df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    rows = []
    for exp, group in metric_df[metric_df["dataset"] == dataset].groupby("experiment"):
        if set(group["split"]) != set(SPLITS):
            continue
        row = {"experiment": exp, "dataset": dataset}
        if "alpha" in group:
            row["alpha"] = group["alpha"].dropna().iloc[0] if group["alpha"].notna().any() else np.nan
        for metric in ["rmse", "mae", "wmape", "rmsle", "r2"]:
            row[f"weighted_{metric}"] = float(
                sum(WEIGHTS[s] * group.loc[group["split"] == s, metric].iloc[0] for s in SPLITS)
            )
        rows.append(row)
    return pd.DataFrame(rows).sort_values("weighted_rmse").reset_index(drop=True)


def route_target(history: pd.DataFrame, target_year: int) -> pd.DataFrame:
    return history[history["year"] == target_year].groupby(ROUTE, as_index=False)["tons"].sum().rename(columns={"tons": "target"})


def commodity_median_base(history: pd.DataFrame, target: pd.DataFrame, target_year: int) -> pd.DataFrame:
    years = [target_year - 5, target_year - 4, target_year - 3]
    hist = history[history["year"].isin(years)]
    table = (
        hist.groupby(ROUTE + ["commodity", "year"], as_index=False)["tons"]
        .sum()
        .pivot_table(index=ROUTE + ["commodity"], columns="year", values="tons", aggfunc="sum")
        .reindex(columns=years)
    )
    if table.empty:
        pred = pd.DataFrame(columns=ROUTE + ["base_pred"])
    else:
        pred = table.median(axis=1, skipna=True).fillna(0.0).groupby(level=ROUTE).sum().reset_index(name="base_pred")
    out = target[ROUTE].merge(pred, on=ROUTE, how="left")
    out["base_pred"] = out["base_pred"].fillna(0.0)
    return out


def route_history_features(history: pd.DataFrame, target_routes: pd.DataFrame, target_year: int) -> pd.DataFrame:
    years = [target_year - 5, target_year - 4, target_year - 3]
    hist = history[history["year"].isin(years)]
    table = (
        hist.groupby(ROUTE + ["year"], as_index=False)["tons"]
        .sum()
        .pivot_table(index=ROUTE, columns="year", values="tons", fill_value=0.0, aggfunc="sum")
        .reindex(columns=years, fill_value=0.0)
    )
    feat = table.reset_index().rename(columns={years[0]: "tons_lag5", years[1]: "tons_lag4", years[2]: "tons_lag3"})
    lag_cols = ["tons_lag5", "tons_lag4", "tons_lag3"]
    feat["route_avg3"] = feat[lag_cols].mean(axis=1)
    feat["route_median3"] = feat[lag_cols].median(axis=1)
    feat["route_std3"] = feat[lag_cols].std(axis=1).fillna(0.0)
    feat["route_min3"] = feat[lag_cols].min(axis=1)
    feat["route_max3"] = feat[lag_cols].max(axis=1)
    feat["route_trend"] = feat["tons_lag3"] - feat["tons_lag5"]
    feat["route_ratio_lag3_lag5"] = (feat["tons_lag3"] + 1.0) / (feat["tons_lag5"] + 1.0)
    feat["route_nonzero_years"] = (feat[lag_cols] > 0).sum(axis=1)
    feat["is_intrastate"] = (feat["origin"] == feat["destination"]).astype(int)
    feat["target_year"] = target_year
    feat["feature_year"] = target_year - 3
    return target_routes[ROUTE].merge(feat, on=ROUTE, how="left").fillna(0.0)


def commodity_features(history: pd.DataFrame, target_routes: pd.DataFrame, target_year: int) -> pd.DataFrame:
    years = [target_year - 5, target_year - 4, target_year - 3]
    recent_year = target_year - 3
    hist = history[history["year"].isin(years)]
    unit = hist.groupby(ROUTE + ["commodity", "year"], as_index=False)["tons"].sum()
    wide = unit.pivot_table(index=ROUTE + ["commodity"], columns="year", values="tons", fill_value=0.0, aggfunc="sum").reindex(
        columns=years, fill_value=0.0
    )
    ratios = (wide[recent_year] + 1.0) / (wide[years[0]] + 1.0)
    shock = ((ratios < 0.33) | (ratios > 3.0)).rename("shock_flag").reset_index()
    shock_tons = wide[recent_year].rename("recent_tons").reset_index().merge(shock, on=ROUTE + ["commodity"], how="left")
    shock_agg = shock_tons.assign(shock_tons=lambda x: x["recent_tons"] * x["shock_flag"].astype(float)).groupby(ROUTE, as_index=False).agg(
        commodity_shock_count=("shock_flag", "sum"),
        commodity_recent_tons=("recent_tons", "sum"),
        commodity_shock_tons=("shock_tons", "sum"),
    )
    shock_agg["commodity_shock_share"] = shock_agg["commodity_shock_tons"] / shock_agg["commodity_recent_tons"].replace(0.0, np.nan)

    recent = unit[unit["year"] == recent_year].pivot_table(index=ROUTE, columns="commodity", values="tons", fill_value=0.0, aggfunc="sum")
    total = recent.sum(axis=1).replace(0.0, np.nan)
    shares = recent.div(total, axis=0).fillna(0.0)
    arr = np.sort(shares.to_numpy(float), axis=1)
    concentration = pd.DataFrame(index=shares.index)
    concentration["commodity_active_lag3"] = (recent.to_numpy(float) > 0).sum(axis=1)
    concentration["commodity_entropy_lag3"] = -(
        np.clip(shares.to_numpy(float), 1e-12, 1.0) * np.log(np.clip(shares.to_numpy(float), 1e-12, 1.0))
    ).sum(axis=1)
    concentration["commodity_top1_share_lag3"] = arr[:, -1] if arr.shape[1] else 0.0
    concentration["commodity_top3_share_lag3"] = arr[:, -3:].sum(axis=1) if arr.shape[1] >= 3 else arr.sum(axis=1)

    feat = target_routes[ROUTE].merge(concentration.reset_index(), on=ROUTE, how="left")
    feat = feat.merge(shock_agg.drop(columns=["commodity_recent_tons"]), on=ROUTE, how="left")
    return feat.fillna(0.0)


def add_growth(table: pd.DataFrame, keys: list[str], value_cols: list[str]) -> pd.DataFrame:
    out = table.sort_values(keys + ["year"]).copy()
    for col in value_cols:
        if keys:
            out[f"{col}_yoy"] = out.groupby(keys)[col].pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
            out[f"{col}_diff"] = out.groupby(keys)[col].diff()
        else:
            out[f"{col}_yoy"] = out[col].pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
            out[f"{col}_diff"] = out[col].diff()
    return out


def load_external_state_year() -> tuple[pd.DataFrame, pd.DataFrame]:
    frames = []
    simple_specs = [
        ("state_unify_gdp.csv", ["real_GDP"]),
        ("state_unify_ue-rate.csv", ["unemployment_rate"]),
        ("population_by_states.csv", ["population"]),
        ("income_annual.csv", ["median_income"]),
        ("eia_coal_production_by_state.csv", ["coal_production_ktons"]),
        ("eia_coal_electricity_gen_by_state.csv", ["coal_elec_gen_gwh"]),
        ("eia_heating_degree_days_by_state.csv", ["hdd_annual"]),
        ("noaa_pdsi_by_state.csv", ["pdsi_annual_avg"]),
    ]
    for filename, value_cols in simple_specs:
        df = pd.read_csv(DATA_ROOT / filename)
        df = add_growth(df, ["state_name"], value_cols)
        frames.append(df)

    crops = pd.read_csv(DATA_ROOT / "usda_crop_production_by_state.csv")
    crop = crops.pivot_table(
        index=["state_name", "year"],
        columns="commodity",
        values=["harvested_acres", "planted_acres", "production_bu", "yield_bu_per_acre"],
        aggfunc="sum",
    )
    crop.columns = [f"crop_{metric.lower()}_{commodity.lower()}" for metric, commodity in crop.columns]
    crop = add_growth(crop.reset_index(), ["state_name"], [c for c in crop.columns])
    frames.append(crop)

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
    pce_wide = add_growth(pce_wide, ["state_name"], [c for c in pce_wide.columns if c not in ["state_name", "year"]])
    frames.append(pce_wide)

    migration = pd.read_csv(DATA_ROOT / "migration_od_annual.csv")
    inflow = migration.groupby(["destination", "year"])["migrants"].sum().rename("migration_inflow")
    outflow = migration.groupby(["origin", "year"])["migrants"].sum().rename("migration_outflow")
    mig_state = pd.concat(
        [
            inflow.reset_index().rename(columns={"destination": "state_name"}).set_index(["state_name", "year"]),
            outflow.reset_index().rename(columns={"origin": "state_name"}).set_index(["state_name", "year"]),
        ],
        axis=1,
    ).reset_index()
    mig_state["migration_net"] = mig_state["migration_inflow"].fillna(0.0) - mig_state["migration_outflow"].fillna(0.0)
    mig_state = add_growth(mig_state, ["state_name"], ["migration_inflow", "migration_outflow", "migration_net"])
    frames.append(mig_state)

    state_year = frames[0]
    for frame in frames[1:]:
        state_year = state_year.merge(frame, on=["state_name", "year"], how="outer")

    national = pd.read_csv(DATA_ROOT / "eia_natgas_electricity_gen_national.csv")
    fert = pd.read_csv(DATA_ROOT / "fao_fertilizer_price_index.csv")
    national = national.merge(fert, on="year", how="outer")
    national = add_growth(national, [], [c for c in national.columns if c != "year"])
    return state_year, national


def external_features(target_routes: pd.DataFrame, target_year: int, state_year: pd.DataFrame, national: pd.DataFrame) -> pd.DataFrame:
    feature_year = target_year - 3
    routes = target_routes[ROUTE].copy()
    out = routes.copy()
    current_state = state_year[state_year["year"] == feature_year].drop(columns=["year"])
    for side in ROUTE:
        side_df = current_state.add_prefix(f"{side}_").rename(columns={f"{side}_state_name": side})
        out = out.merge(side_df, on=side, how="left")

    state_cols = [c for c in current_state.columns if c != "state_name"]
    derived = {}
    for col in state_cols:
        o, d = f"origin_{col}", f"destination_{col}"
        if o in out and d in out:
            derived[f"od_sum_{col}"] = out[o] + out[d]
            derived[f"od_avg_{col}"] = (out[o] + out[d]) / 2.0
            derived[f"od_absdiff_{col}"] = (out[o] - out[d]).abs()
    if derived:
        out = pd.concat([out, pd.DataFrame(derived, index=out.index)], axis=1)

    national_current = national[national["year"] == feature_year].drop(columns=["year"])
    if not national_current.empty:
        national_cols = {f"national_{col}": value for col, value in national_current.iloc[0].items()}
        out = pd.concat([out, pd.DataFrame(national_cols, index=out.index)], axis=1)

    migration = pd.read_csv(DATA_ROOT / "migration_od_annual.csv")
    mig = migration[migration["year"] == feature_year][ROUTE + ["migrants"]].rename(columns={"migrants": "od_migrants_lag3"})
    out = out.merge(mig, on=ROUTE, how="left")
    return out.fillna(np.nan)


def make_dataset(
    history: pd.DataFrame,
    target: pd.DataFrame,
    target_year: int,
    state_year: pd.DataFrame,
    national: pd.DataFrame,
) -> pd.DataFrame:
    target = target[ROUTE + ["target"]].copy()
    df = target.copy()
    df = df.merge(commodity_median_base(history, target, target_year), on=ROUTE, how="left")
    df = df.merge(route_history_features(history, target, target_year), on=ROUTE, how="left")
    df = df.merge(commodity_features(history, target, target_year), on=ROUTE, how="left")
    df = df.merge(external_features(target, target_year, state_year, national), on=ROUTE, how="left")
    df["base_error_train_only"] = df["target"] - df["base_pred"]
    return df


def rolling_train_dataset(train: pd.DataFrame, state_year: pd.DataFrame, national: pd.DataFrame) -> pd.DataFrame:
    years = sorted(train["year"].unique())
    lo = min(years)
    frames = []
    for target_year in years:
        if target_year - 5 < lo:
            continue
        target = route_target(train, target_year)
        if target.empty:
            continue
        history = train[train["year"] <= target_year - 3]
        frames.append(make_dataset(history, target, int(target_year), state_year, national))
    return pd.concat(frames, ignore_index=True)


def preprocess(linear: bool, feature_cols: list[str]) -> ColumnTransformer:
    categorical = ["origin", "destination"]
    numeric = [col for col in feature_cols if col not in categorical]
    num_steps = [("imputer", SimpleImputer(strategy="median", add_indicator=True))]
    if linear:
        num_steps.append(("scaler", StandardScaler()))
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ],
        remainder="drop",
    )


def model_specs(feature_cols: list[str]) -> dict[str, tuple[Pipeline, str]]:
    specs: dict[str, tuple[Pipeline, str]] = {
        "ridge_external_residual": (Pipeline([("prep", preprocess(True, feature_cols)), ("model", Ridge(alpha=200.0))]), "residual"),
        "ridge_external_logratio": (Pipeline([("prep", preprocess(True, feature_cols)), ("model", Ridge(alpha=200.0))]), "logratio"),
        "huber_external_residual": (
            Pipeline([("prep", preprocess(True, feature_cols)), ("model", HuberRegressor(alpha=10.0, epsilon=1.35, max_iter=500))]),
            "residual",
        ),
        "extratrees_external_residual": (
            Pipeline(
                [
                    ("prep", preprocess(False, feature_cols)),
                    (
                        "model",
                        ExtraTreesRegressor(
                            n_estimators=120,
                            max_depth=6,
                            min_samples_leaf=40,
                            max_features=0.5,
                            random_state=RANDOM_STATE,
                            n_jobs=1,
                        ),
                    ),
                ]
            ),
            "residual",
        ),
        "hgb_external_relative": (
            Pipeline(
                [
                    ("prep", preprocess(False, feature_cols)),
                    (
                        "model",
                        HistGradientBoostingRegressor(
                            learning_rate=0.03,
                            max_leaf_nodes=15,
                            min_samples_leaf=40,
                            l2_regularization=5.0,
                            max_iter=250,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
            "relative",
        ),
    }
    return specs


def fit_predict_pair(
    model: Pipeline,
    target_kind: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    eps = 1e-6
    base_train = train_df["base_pred"].to_numpy(float)
    target = train_df["target"].to_numpy(float)
    if target_kind == "logratio":
        y_train = np.log((target + 1.0) / (base_train + 1.0))
        model.fit(train_df[feature_cols], y_train)
        val_raw = val_df["base_pred"].to_numpy(float) * np.exp(model.predict(val_df[feature_cols]))
        test_raw = test_df["base_pred"].to_numpy(float) * np.exp(model.predict(test_df[feature_cols]))
    elif target_kind == "relative":
        y_train = np.clip((target - base_train) / np.maximum(base_train, eps), -5.0, 5.0)
        model.fit(train_df[feature_cols], y_train)
        val_raw = val_df["base_pred"].to_numpy(float) * (1.0 + model.predict(val_df[feature_cols]))
        test_raw = test_df["base_pred"].to_numpy(float) * (1.0 + model.predict(test_df[feature_cols]))
    else:
        y_train = np.clip(target - base_train, -50000.0, 50000.0)
        model.fit(train_df[feature_cols], y_train)
        val_raw = val_df["base_pred"].to_numpy(float) + model.predict(val_df[feature_cols])
        test_raw = test_df["base_pred"].to_numpy(float) + model.predict(test_df[feature_cols])
    return np.maximum(val_raw, 0.0), np.maximum(test_raw, 0.0)


def choose_alpha(val_frames: list[pd.DataFrame], raw_preds: list[np.ndarray], experiment: str) -> tuple[float, list[dict[str, float | str]]]:
    rows = []
    best_alpha, best_score = 0.0, np.inf
    for alpha in SHRINK_GRID:
        split_rows = []
        for split, frame, raw_pred in zip(SPLITS, val_frames, raw_preds):
            pred = (1.0 - alpha) * frame["base_pred"].to_numpy(float) + alpha * raw_pred
            split_rows.append({"split": split, **metrics(frame["target"], pred)})
        score = float(sum(WEIGHTS[row["split"]] * row["rmse"] for row in split_rows))
        rows.append({"experiment": experiment, "alpha": alpha, "val_weighted_rmse": score})
        if score < best_score:
            best_alpha, best_score = alpha, score
    return best_alpha, rows


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    metric_rows = []
    alpha_rows = []
    dataset_shapes = []

    train_frames, val_frames, test_frames = [], [], []
    for split in SPLITS:
        raw = load_split(split)
        train_df = rolling_train_dataset(raw["train"], state_year, national)
        val_year = int(raw["val"]["year"].iloc[0])
        test_year = int(raw["test"]["year"].iloc[0])
        val_df = make_dataset(raw["train"], raw["val"].rename(columns={"tons": "target"}), val_year, state_year, national)
        test_hist = pd.concat([raw["train"], raw["context"]], ignore_index=True)
        test_df = make_dataset(test_hist, raw["test"].rename(columns={"tons": "target"}), test_year, state_year, national)
        train_frames.append(train_df)
        val_frames.append(val_df)
        test_frames.append(test_df)
        dataset_shapes.append({"split": split, "train_rows": len(train_df), "val_rows": len(val_df), "test_rows": len(test_df)})

        for dataset, frame in [("val", val_df), ("test", test_df)]:
            metric_rows.append(
                {"experiment": "commodity_median_allhistory_none", "split": split, "dataset": dataset, **metrics(frame["target"], frame["base_pred"])}
            )
            metric_rows.append({"experiment": "zero", "split": split, "dataset": dataset, **metrics(frame["target"], np.zeros(len(frame)))})
            metric_rows.append({"experiment": "route_avg3", "split": split, "dataset": dataset, **metrics(frame["target"], frame["route_avg3"])})
            metric_rows.append({"experiment": "naive_lag1", "split": split, "dataset": dataset, **metrics(frame["target"], frame["tons_lag3"])})

    feature_cols = [col for col in train_frames[0].columns if col not in ["target", "base_error_train_only"]]
    combined_train = pd.concat(train_frames, ignore_index=True)
    keep_cols = []
    for col in feature_cols:
        if col in ROUTE or combined_train[col].notna().any():
            keep_cols.append(col)
    feature_cols = keep_cols
    pd.DataFrame({"feature": feature_cols}).to_csv(RESULT_ROOT / "feature_columns.csv", index=False)
    pd.DataFrame(dataset_shapes).to_csv(RESULT_ROOT / "dataset_shapes.csv", index=False)

    for model_name, (model, target_kind) in model_specs(feature_cols).items():
        val_raw_preds, test_raw_preds = [], []
        for train_df, val_df, test_df in zip(train_frames, val_frames, test_frames):
            val_raw, test_raw = fit_predict_pair(model, target_kind, train_df, val_df, test_df, feature_cols)
            val_raw_preds.append(val_raw)
            test_raw_preds.append(test_raw)

        alpha, rows = choose_alpha(val_frames, val_raw_preds, model_name)
        alpha_rows.extend(rows)
        print(f"{model_name}: selected alpha={alpha}")
        for split, val_df, val_raw, test_df, test_raw in zip(SPLITS, val_frames, val_raw_preds, test_frames, test_raw_preds):
            val_pred = (1.0 - alpha) * val_df["base_pred"].to_numpy(float) + alpha * val_raw
            test_pred = (1.0 - alpha) * test_df["base_pred"].to_numpy(float) + alpha * test_raw
            metric_rows.append({"experiment": model_name, "alpha": alpha, "split": split, "dataset": "val", **metrics(val_df["target"], val_pred)})
            metric_rows.append({"experiment": model_name, "alpha": alpha, "split": split, "dataset": "test", **metrics(test_df["target"], test_pred)})

    metric_df = pd.DataFrame(metric_rows)
    metric_df.to_csv(RESULT_ROOT / "split_metrics.csv", index=False)
    pd.DataFrame(alpha_rows).to_csv(RESULT_ROOT / "alpha_grid.csv", index=False)

    for dataset in ["val", "test"]:
        board = weighted_leaderboard(metric_df, dataset)
        board.to_csv(RESULT_ROOT / f"{dataset}_weighted_leaderboard.csv", index=False)
        print(f"\n{dataset} weighted leaderboard")
        print(board.to_string(index=False))


if __name__ == "__main__":
    run()
