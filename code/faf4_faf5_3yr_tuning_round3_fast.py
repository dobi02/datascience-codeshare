from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLIT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_fixed_year_splits"
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round3_fast"
SPLITS = ["split_1", "split_2", "split_3"]
WEIGHTS = {"split_1": 0.2, "split_2": 0.3, "split_3": 0.5}
ROUTE = ["origin", "destination"]
EPS = 1e-3
SEED = 42


def load(split: str) -> dict[str, pd.DataFrame]:
    d = SPLIT_ROOT / split
    return {part: pd.read_csv(d / f"{part}.csv") for part in ["train", "context", "val", "test"]}


def clean(df: pd.DataFrame, policy: str) -> pd.DataFrame:
    if policy == "none":
        return df.copy()
    out = df.copy()
    bad = ((out["tons"] <= 0) & (out["value"] > 0)) | ((out["value"] <= 0) & (out["tons"] > 0))
    out = out.loc[~bad].copy()
    if policy == "logical_unit":
        unit = out["value"] / out["tons"].replace(0, np.nan)
        out = out.loc[~(unit > 10000)].copy()
    return out


def route_year(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby(ROUTE + ["year"], as_index=False)["tons"].sum()


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["avg2"] = out[["lag2", "lag1"]].mean(axis=1)
    out["avg3"] = out[["lag3", "lag2", "lag1"]].mean(axis=1)
    out["median3"] = out[["lag3", "lag2", "lag1"]].median(axis=1)
    out["delta12"] = out["lag1"] - out["lag2"]
    out["delta23"] = out["lag2"] - out["lag3"]
    out["slope"] = (out["lag1"] - out["lag3"]) / 2
    out["std3"] = out[["lag3", "lag2", "lag1"]].std(axis=1).fillna(0)
    out["range3"] = out[["lag3", "lag2", "lag1"]].max(axis=1) - out[["lag3", "lag2", "lag1"]].min(axis=1)
    out["cv3"] = out["std3"] / (out["avg3"].abs() + EPS)
    out["log_lag1"] = np.log1p(out["lag1"])
    return out


def make_train(history: pd.DataFrame) -> pd.DataFrame:
    wide = route_year(history).pivot_table(index=ROUTE, columns="year", values="tons", fill_value=0, aggfunc="sum")
    wide.columns = [int(c) for c in wide.columns]
    rows = []
    for ty in sorted(wide.columns):
        yrs = [ty - 5, ty - 4, ty - 3]
        if not all(y in wide.columns for y in yrs):
            continue
        s = wide[yrs].reset_index().rename(columns={yrs[0]: "lag3", yrs[1]: "lag2", yrs[2]: "lag1"})
        s["target_year"] = ty
        s["target"] = wide[ty].to_numpy()
        rows.append(s)
    return add_features(pd.concat(rows, ignore_index=True))


def make_eval(history: pd.DataFrame, target: pd.DataFrame) -> pd.DataFrame:
    wide = route_year(history).pivot_table(index=ROUTE, columns="year", values="tons", fill_value=0, aggfunc="sum")
    wide.columns = [int(c) for c in wide.columns]
    rows = []
    for ty in sorted(target["year"].astype(int).unique()):
        yrs = [ty - 5, ty - 4, ty - 3]
        s = wide.reindex(columns=yrs, fill_value=0).reset_index().rename(
            columns={yrs[0]: "lag3", yrs[1]: "lag2", yrs[2]: "lag1"}
        )
        s["target_year"] = ty
        t = target.loc[target["year"].astype(int) == ty, ROUTE + ["tons"]].rename(columns={"tons": "target"})
        rows.append(t.merge(s, on=ROUTE, how="left").fillna(0))
    return add_features(pd.concat(rows, ignore_index=True))


def bottom_up(history: pd.DataFrame, target: pd.DataFrame, level: str, method: str) -> np.ndarray:
    ty = int(target["year"].iloc[0])
    yrs = [ty - 5, ty - 4, ty - 3]
    detail = (
        history.groupby(ROUTE + [level, "year"], as_index=False)["tons"]
        .sum()
        .pivot_table(index=ROUTE + [level], columns="year", values="tons", fill_value=0, aggfunc="sum")
        .reindex(columns=yrs, fill_value=0)
    )
    if method == "avg3":
        pred_detail = detail.mean(axis=1)
    elif method == "median3":
        pred_detail = detail.median(axis=1)
    elif method == "avg2":
        pred_detail = detail[[yrs[1], yrs[2]]].mean(axis=1)
    elif method == "weighted631":
        pred_detail = 0.1 * detail[yrs[0]] + 0.3 * detail[yrs[1]] + 0.6 * detail[yrs[2]]
    else:
        raise ValueError(method)
    pred_route = pred_detail.groupby(level=ROUTE).sum().reset_index(name="pred")
    return target[ROUTE].merge(pred_route, on=ROUTE, how="left")["pred"].fillna(0).to_numpy(float)


def grouped_ratio(train: pd.DataFrame, samples: pd.DataFrame, group: str, base: str) -> np.ndarray:
    work = train.copy()
    work["ratio"] = (work["target"] + EPS) / (work[base] + EPS)
    ratios = work.groupby(group)["ratio"].median().clip(0.6, 1.4)
    global_ratio = float(work["ratio"].median())
    return samples[base].to_numpy(float) * samples[group].map(ratios).fillna(global_ratio).to_numpy(float)


def metrics(y, p) -> dict[str, float]:
    y = np.asarray(y, float)
    p = np.maximum(np.asarray(p, float), 0)
    denom = np.sum(np.abs(y))
    return {
        "rmse": float(np.sqrt(np.mean((y - p) ** 2))),
        "mae": float(mean_absolute_error(y, p)),
        "wmape": float(np.sum(np.abs(y - p)) / denom) if denom else np.nan,
        "r2": float(r2_score(y, p)),
    }


def model(kind: str):
    if kind == "ExtraTrees":
        return Pipeline([("imp", SimpleImputer(strategy="constant", fill_value=0)), ("m", ExtraTreesRegressor(n_estimators=300, min_samples_leaf=8, random_state=SEED, n_jobs=1))])
    if kind == "XGB":
        return XGBRegressor(objective="reg:squarederror", n_estimators=300, max_depth=2, learning_rate=0.02, min_child_weight=20, reg_lambda=50, random_state=SEED, n_jobs=1)
    if kind == "LGBM":
        return LGBMRegressor(objective="regression", n_estimators=300, max_depth=2, num_leaves=5, learning_rate=0.02, min_child_samples=80, reg_lambda=50, random_state=SEED, n_jobs=1, verbose=-1)
    raise ValueError(kind)


def target_y(train: pd.DataFrame, mode: str) -> np.ndarray:
    if mode == "delta_avg3":
        return train["target"].to_numpy(float) - train["avg3"].to_numpy(float)
    if mode == "ratio_avg3":
        return (train["target"].to_numpy(float) + EPS) / (train["avg3"].to_numpy(float) + EPS)
    raise ValueError(mode)


def invert(raw, samples: pd.DataFrame, mode: str) -> np.ndarray:
    if mode == "delta_avg3":
        return samples["avg3"].to_numpy(float) + raw
    if mode == "ratio_avg3":
        return samples["avg3"].to_numpy(float) * raw
    raise ValueError(mode)


def leaderboard(df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    rows = []
    for exp, g in df[df["dataset"] == dataset].groupby("experiment"):
        row = {"experiment": exp, "dataset": dataset}
        for m in ["rmse", "mae", "wmape", "r2"]:
            row[f"weighted_{m}"] = float(sum(WEIGHTS[s] * v for s, v in zip(g["split"], g[m])))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("weighted_rmse").reset_index(drop=True)


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    rows = []
    cols = ["lag3", "lag2", "lag1", "avg2", "avg3", "median3", "delta12", "delta23", "slope", "std3", "range3", "cv3", "log_lag1", "target_year"]
    for split in SPLITS:
        raw = load(split)
        for policy in ["none", "logical_unit"]:
            train_detail = clean(raw["train"], policy)
            context_detail = clean(raw["context"], policy)
            train = make_train(train_detail)
            val = make_eval(train_detail, raw["val"])
            test = make_eval(pd.concat([train_detail, context_detail], ignore_index=True), raw["test"])

            fixed = {
                "NaiveLag1": lambda s: s["lag1"].to_numpy(float),
                "Avg2": lambda s: s["avg2"].to_numpy(float),
                "Avg3": lambda s: s["avg3"].to_numpy(float),
                "Median3": lambda s: s["median3"].to_numpy(float),
                "OriginRatioAvg3": lambda s: grouped_ratio(train, s, "origin", "avg3"),
                "DestRatioAvg3": lambda s: grouped_ratio(train, s, "destination", "avg3"),
            }
            for name, fn in fixed.items():
                for ds, samples in [("val", val), ("test", test)]:
                    rows.append({"experiment": f"{policy}_{name}", "split": split, "dataset": ds, **metrics(samples["target"], fn(samples))})

            for level in ["commodity", "distance_band"]:
                for method in ["avg2", "avg3", "median3", "weighted631"]:
                    for ds, target, hist in [("val", raw["val"], train_detail), ("test", raw["test"], pd.concat([train_detail, context_detail], ignore_index=True))]:
                        pred = bottom_up(hist, target, level, method)
                        rows.append({"experiment": f"{policy}_bottomup_{level}_{method}", "split": split, "dataset": ds, **metrics(target["tons"], pred)})

            for kind in ["ExtraTrees", "XGB", "LGBM"]:
                for mode in ["delta_avg3", "ratio_avg3"]:
                    est = model(kind)
                    est.fit(train[cols], target_y(train, mode))
                    for shrink in [0.1, 0.25, 0.5]:
                        for ds, samples in [("val", val), ("test", test)]:
                            pred_model = invert(est.predict(samples[cols]), samples, mode)
                            pred = samples["avg3"].to_numpy(float) + shrink * (pred_model - samples["avg3"].to_numpy(float))
                            rows.append({"experiment": f"{policy}_{kind}_{mode}_shrink{shrink}", "split": split, "dataset": ds, **metrics(samples["target"], pred)})
    df = pd.DataFrame(rows)
    df.to_csv(RESULT_ROOT / "split_metrics.csv", index=False)
    for ds in ["val", "test"]:
        b = leaderboard(df, ds)
        b.to_csv(RESULT_ROOT / f"{ds}_weighted_leaderboard.csv", index=False)
        print(f"\n{ds}")
        print(b.head(30).to_string(index=False))


if __name__ == "__main__":
    run()
