from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPLIT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_fixed_year_splits"
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round6_faf4_adjust"
SPLITS = ["split_1", "split_2", "split_3"]
WEIGHTS = {"split_1": 0.2, "split_2": 0.3, "split_3": 0.5}
ROUTE = ["origin", "destination"]


# Approximate state centroids, sufficient for stable state-to-state distance bands.
STATE_CENTROIDS = {
    "Alabama": (32.806671, -86.791130),
    "Alaska": (61.370716, -152.404419),
    "Arizona": (33.729759, -111.431221),
    "Arkansas": (34.969704, -92.373123),
    "California": (36.116203, -119.681564),
    "Colorado": (39.059811, -105.311104),
    "Connecticut": (41.597782, -72.755371),
    "Delaware": (39.318523, -75.507141),
    "District of Columbia": (38.897438, -77.026817),
    "Florida": (27.766279, -81.686783),
    "Georgia": (33.040619, -83.643074),
    "Hawaii": (21.094318, -157.498337),
    "Idaho": (44.240459, -114.478828),
    "Illinois": (40.349457, -88.986137),
    "Indiana": (39.849426, -86.258278),
    "Iowa": (42.011539, -93.210526),
    "Kansas": (38.526600, -96.726486),
    "Kentucky": (37.668140, -84.670067),
    "Louisiana": (31.169546, -91.867805),
    "Maine": (44.693947, -69.381927),
    "Maryland": (39.063946, -76.802101),
    "Massachusetts": (42.230171, -71.530106),
    "Michigan": (43.326618, -84.536095),
    "Minnesota": (45.694454, -93.900192),
    "Mississippi": (32.741646, -89.678696),
    "Missouri": (38.456085, -92.288368),
    "Montana": (46.921925, -110.454353),
    "Nebraska": (41.125370, -98.268082),
    "Nevada": (38.313515, -117.055374),
    "New Hampshire": (43.452492, -71.563896),
    "New Jersey": (40.298904, -74.521011),
    "New Mexico": (34.840515, -106.248482),
    "New York": (42.165726, -74.948051),
    "North Carolina": (35.630066, -79.806419),
    "North Dakota": (47.528912, -99.784012),
    "Ohio": (40.388783, -82.764915),
    "Oklahoma": (35.565342, -96.928917),
    "Oregon": (44.572021, -122.070938),
    "Pennsylvania": (40.590752, -77.209755),
    "Rhode Island": (41.680893, -71.511780),
    "South Carolina": (33.856892, -80.945007),
    "South Dakota": (44.299782, -99.438828),
    "Tennessee": (35.747845, -86.692345),
    "Texas": (31.054487, -97.563461),
    "Utah": (40.150032, -111.862434),
    "Vermont": (44.045876, -72.710686),
    "Virginia": (37.769337, -78.169968),
    "Washington": (47.400902, -121.490494),
    "West Virginia": (38.491226, -80.954453),
    "Wisconsin": (44.268543, -89.616508),
    "Wyoming": (42.755966, -107.302490),
}


def load(split: str) -> dict[str, pd.DataFrame]:
    root = SPLIT_ROOT / split
    return {part: pd.read_csv(root / f"{part}.csv") for part in ["train", "context", "val", "test"]}


def haversine_miles(lat1, lon1, lat2, lon2) -> float:
    r = 3958.8
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlambda / 2) ** 2
    return float(2 * r * np.arcsin(np.sqrt(a)))


def band_for_distance(distance: float) -> str:
    if distance < 100:
        return "Below 100 mi"
    if distance < 250:
        return "100-249 mi"
    if distance < 500:
        return "250-499 mi"
    if distance < 750:
        return "500-749 mi"
    if distance < 1000:
        return "750-999 mi"
    if distance < 1500:
        return "1000-1499 mi"
    if distance <= 2000:
        return "1500-2000 mi"
    return "Over 2000 mi"


def route_band(origin: str, destination: str) -> str:
    if origin not in STATE_CENTROIDS or destination not in STATE_CENTROIDS:
        return "unknown"
    lat1, lon1 = STATE_CENTROIDS[origin]
    lat2, lon2 = STATE_CENTROIDS[destination]
    return band_for_distance(haversine_miles(lat1, lon1, lat2, lon2))


def adjust_distance_band_faf4(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    mask = out["year"] < 2017
    route_to_band = {
        route: route_band(route[0], route[1])
        for route in out.loc[mask, ROUTE].drop_duplicates().itertuples(index=False, name=None)
    }
    out.loc[mask, "distance_band"] = out.loc[mask, ROUTE].apply(lambda row: route_to_band[(row["origin"], row["destination"])], axis=1)
    return out


def fit_commodity_shares(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    post = train[train["year"] >= 2017].copy()
    route_comm = post.groupby(ROUTE + ["commodity"], as_index=False)["tons"].sum()
    route_total = route_comm.groupby(ROUTE, as_index=False)["tons"].sum().rename(columns={"tons": "route_total"})
    route_share = route_comm.merge(route_total, on=ROUTE, how="left")
    route_share["share"] = route_share["tons"] / route_share["route_total"].replace(0, np.nan)
    route_share = route_share[ROUTE + ["commodity", "share"]].dropna()

    origin_comm = post.groupby(["origin", "commodity"], as_index=False)["tons"].sum()
    origin_total = origin_comm.groupby("origin", as_index=False)["tons"].sum().rename(columns={"tons": "origin_total"})
    origin_share = origin_comm.merge(origin_total, on="origin", how="left")
    origin_share["share"] = origin_share["tons"] / origin_share["origin_total"].replace(0, np.nan)
    origin_share = origin_share[["origin", "commodity", "share"]].dropna()

    global_share = post.groupby("commodity", as_index=False)["tons"].sum()
    global_share["share"] = global_share["tons"] / global_share["tons"].sum()
    return route_share, origin_share, global_share[["commodity", "share"]]


def redistribute_faf4_commodity(train: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    route_share, origin_share, global_share = fit_commodity_shares(train)
    keep = history[history["year"] >= 2017].copy()
    faf4 = history[history["year"] < 2017].copy()
    if faf4.empty:
        return history.copy()
    route_year_total = faf4.groupby(ROUTE + ["distance_band", "year"], as_index=False)["tons"].sum()

    expanded = route_year_total.merge(route_share, on=ROUTE, how="left")
    missing = expanded["share"].isna()
    if missing.any():
        fallback = route_year_total.loc[missing, ROUTE + ["distance_band", "year", "tons"]].merge(origin_share, on="origin", how="left")
        expanded = pd.concat([expanded.loc[~missing], fallback], ignore_index=True)
    missing = expanded["share"].isna()
    if missing.any():
        fallback = route_year_total.loc[missing, ROUTE + ["distance_band", "year", "tons"]].merge(global_share, how="cross")
        expanded = pd.concat([expanded.loc[~missing], fallback], ignore_index=True)

    expanded["tons"] = expanded["tons"] * expanded["share"]
    # Value/tmiles are not used by current best models; keep placeholders stable.
    expanded["value"] = 0.0
    expanded["tmiles"] = 0.0
    return pd.concat([expanded[history.columns], keep], ignore_index=True)


def metrics(y, p) -> dict[str, float]:
    y = np.asarray(y, float)
    p = np.maximum(np.asarray(p, float), 0)
    den = np.sum(np.abs(y))
    return {
        "rmse": float(np.sqrt(np.mean((y - p) ** 2))),
        "mae": float(mean_absolute_error(y, p)),
        "wmape": float(np.sum(np.abs(y - p)) / den) if den else np.nan,
        "r2": float(r2_score(y, p)),
    }


def predict(history: pd.DataFrame, target: pd.DataFrame, level: str, method: str, post2017: bool) -> np.ndarray:
    ty = int(target["year"].iloc[0])
    years = [ty - 5, ty - 4, ty - 3]
    if post2017:
        years = [y for y in years if y >= 2017]
    index = ROUTE if level == "route" else ROUTE + [level]
    tab = (
        history.groupby(index + ["year"], as_index=False)["tons"]
        .sum()
        .pivot_table(index=index, columns="year", values="tons", fill_value=0, aggfunc="sum")
        .reindex(columns=years, fill_value=0)
    )
    if method == "median":
        pred_unit = tab.median(axis=1)
    elif method == "mean":
        pred_unit = tab.mean(axis=1)
    elif method == "avg2":
        pred_unit = tab.iloc[:, -2:].mean(axis=1)
    elif method == "last":
        pred_unit = tab.iloc[:, -1]
    else:
        raise ValueError(method)
    if level == "route":
        pred = pred_unit.reset_index(name="pred")
    else:
        pred = pred_unit.groupby(level=ROUTE).sum().reset_index(name="pred")
    return target[ROUTE].merge(pred, on=ROUTE, how="left")["pred"].fillna(0).to_numpy(float)


def leaderboard(df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    rows = []
    for exp, group in df[df["dataset"] == dataset].groupby("experiment"):
        row = {"experiment": exp, "dataset": dataset}
        for metric in ["rmse", "mae", "wmape", "r2"]:
            row[f"weighted_{metric}"] = float(sum(WEIGHTS[s] * v for s, v in zip(group["split"], group[metric])))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("weighted_rmse").reset_index(drop=True)


def apply_adjustment(train: pd.DataFrame, history: pd.DataFrame, adjustment: str) -> pd.DataFrame:
    out = history.copy()
    if adjustment in {"distance", "distance_commodity"}:
        out = adjust_distance_band_faf4(out)
    if adjustment in {"commodity", "distance_commodity"}:
        out = redistribute_faf4_commodity(train, out)
    return out


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    rows = []
    for split in SPLITS:
        raw = load(split)
        for adjustment in ["none", "distance", "commodity", "distance_commodity"]:
            adj_train = apply_adjustment(raw["train"], raw["train"], adjustment)
            adj_context = apply_adjustment(raw["train"], raw["context"], adjustment)
            test_history = pd.concat([adj_train, adj_context], ignore_index=True)
            for level in ["route", "commodity", "distance_band"]:
                for method in ["median", "mean", "avg2", "last"]:
                    for post2017 in [False, True]:
                        for dataset, history, target in [
                            ("val", adj_train, raw["val"]),
                            ("test", test_history, raw["test"]),
                        ]:
                            pred = predict(history, target, level, method, post2017)
                            exp = f"{adjustment}_{level}_{method}_{'post2017' if post2017 else 'allhistory'}"
                            rows.append({"experiment": exp, "split": split, "dataset": dataset, **metrics(target["tons"], pred)})
    df = pd.DataFrame(rows)
    df.to_csv(RESULT_ROOT / "split_metrics.csv", index=False)
    for dataset in ["val", "test"]:
        board = leaderboard(df, dataset)
        board.to_csv(RESULT_ROOT / f"{dataset}_weighted_leaderboard.csv", index=False)
        print(f"\n{dataset} top 30")
        print(board.head(30).to_string(index=False))


if __name__ == "__main__":
    run()
