from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLIT_ROOT_CANDIDATES = [
    PROJECT_ROOT / "output" / "faf4_faf5_fixed_year_splits",
    PROJECT_ROOT / "data" / "faf4_faf5_fixed_year_splits",
]
RESULT_ROOT = PROJECT_ROOT / "output" / "median3_standalone"

ENTITY = ["origin", "destination", "commodity"]
ROUTE = ["origin", "destination"]
SPLITS = ["split_1", "split_2", "split_3"]
WEIGHTS = {"split_1": 0.2, "split_2": 0.3, "split_3": 0.5}


def r4(value: float) -> float:
    return float(round(value, 4))


def resolve_split_root(path: str | None) -> Path:
    if path:
        root = Path(path)
        if not root.exists():
            raise FileNotFoundError(f"Split root does not exist: {root}")
        return root
    for root in SPLIT_ROOT_CANDIDATES:
        if (root / "split_1" / "train.csv").exists():
            return root
    candidates = ", ".join(str(p) for p in SPLIT_ROOT_CANDIDATES)
    raise FileNotFoundError(f"Could not find split data under: {candidates}")


def load_split(split_root: Path, split: str) -> dict[str, pd.DataFrame]:
    root = split_root / split
    return {
        "train": pd.read_csv(root / "train.csv"),
        "context": pd.read_csv(root / "context.csv"),
        "val": pd.read_csv(root / "val.csv"),
        "test": pd.read_csv(root / "test.csv"),
        "val_commodity": pd.read_csv(root / "val_commodity.csv"),
        "test_commodity": pd.read_csv(root / "test_commodity.csv"),
    }


def target_year(target: pd.DataFrame) -> int:
    years = sorted(target["year"].dropna().astype(int).unique())
    if len(years) != 1:
        raise ValueError(f"Expected one target year, got {years}")
    return years[0]


def commodity_median3(history: pd.DataFrame, target_entities: pd.DataFrame, year: int) -> tuple[pd.DataFrame, list[int]]:
    years = [year - 5, year - 4, year - 3]
    hist = (
        history[history["year"].isin(years)]
        .groupby(ENTITY + ["year"], as_index=False)["tons"]
        .sum()
        .pivot_table(index=ENTITY, columns="year", values="tons", aggfunc="sum")
        .reindex(columns=years)
    )
    base = target_entities[ENTITY].drop_duplicates().merge(hist.reset_index(), on=ENTITY, how="left")
    base["prediction"] = base[years].median(axis=1, skipna=True).fillna(0.0).clip(lower=0.0)
    out = base[ENTITY + ["prediction"]].copy()
    return out, years


def route_sum(commodity_pred: pd.DataFrame, target_routes: pd.DataFrame, year: int) -> pd.DataFrame:
    pred = commodity_pred.groupby(ROUTE, as_index=False)["prediction"].sum()
    out = target_routes[ROUTE].drop_duplicates().merge(pred, on=ROUTE, how="left")
    out["year"] = year
    out["prediction"] = out["prediction"].fillna(0.0).clip(lower=0.0)
    return out[ROUTE + ["year", "prediction"]]


def metrics(actual: pd.DataFrame, pred: pd.DataFrame) -> dict[str, float]:
    joined = actual[ROUTE + ["tons"]].merge(pred, on=ROUTE, how="left").fillna({"prediction": 0.0})
    err = joined["tons"].to_numpy(float) - joined["prediction"].to_numpy(float)
    rmse = float(np.sqrt(np.mean(np.square(err))))
    mae = float(np.mean(np.abs(err)))
    return {"rmse": r4(rmse), "mae": r4(mae)}


def weighted_board(rows: list[dict[str, object]]) -> pd.DataFrame:
    board_rows: list[dict[str, object]] = []
    frame = pd.DataFrame(rows)
    for dataset in ["val", "test"]:
        subset = frame[frame["dataset"].eq(dataset)]
        if subset.empty:
            continue
        board_rows.append(
            {
                "dataset": dataset,
                "experiment": "median3",
                "weighted_rmse": r4(sum(WEIGHTS[row["split"]] * float(row["rmse"]) for _, row in subset.iterrows())),
                "weighted_mae": r4(sum(WEIGHTS[row["split"]] * float(row["mae"]) for _, row in subset.iterrows())),
            }
        )
    return pd.DataFrame(board_rows)


def run(split_root: Path, result_root: Path) -> None:
    result_root.mkdir(parents=True, exist_ok=True)
    metric_rows: list[dict[str, object]] = []
    year_rows: list[dict[str, object]] = []
    route_predictions: list[pd.DataFrame] = []
    commodity_predictions: list[pd.DataFrame] = []

    for split in SPLITS:
        raw = load_split(split_root, split)
        for dataset, history, route_target, commodity_target in [
            ("val", raw["train"], raw["val"], raw["val_commodity"]),
            ("test", pd.concat([raw["train"], raw["context"]], ignore_index=True), raw["test"], raw["test_commodity"]),
        ]:
            year = target_year(route_target)
            comm_pred, years_used = commodity_median3(history, commodity_target[ENTITY], year)
            route_pred = route_sum(comm_pred, route_target, year)

            comm_out = comm_pred.copy()
            comm_out.insert(0, "split", split)
            comm_out.insert(1, "dataset", dataset)
            comm_out["year"] = year
            commodity_predictions.append(comm_out[["split", "dataset"] + ENTITY + ["year", "prediction"]])

            route_out = route_pred.copy()
            route_out.insert(0, "split", split)
            route_out.insert(1, "dataset", dataset)
            route_predictions.append(route_out)

            metric_rows.append({"split": split, "dataset": dataset, "experiment": "median3", **metrics(route_target, route_pred)})
            year_rows.append(
                {
                    "split": split,
                    "dataset": dataset,
                    "target_year": year,
                    "years_used": ",".join(str(y) for y in years_used),
                    "history_max_year": int(history["year"].max()),
                }
            )

    split_metrics = pd.DataFrame(metric_rows)
    board = weighted_board(metric_rows)

    pd.concat(route_predictions, ignore_index=True).to_csv(result_root / "median3_route_predictions.csv", index=False)
    pd.concat(commodity_predictions, ignore_index=True).to_csv(result_root / "median3_commodity_predictions.csv", index=False)
    split_metrics.to_csv(result_root / "median3_split_metrics.csv", index=False)
    board.to_csv(result_root / "median3_weighted_metrics.csv", index=False)
    pd.DataFrame(year_rows).to_csv(result_root / "median3_years_used.csv", index=False)

    print(f"split_root: {split_root}")
    print(f"result_root: {result_root}")
    print(split_metrics.to_string(index=False))
    print(board.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run standalone commodity median3 baseline.")
    parser.add_argument("--split-root", default=None, help="Directory containing split_1/split_2/split_3 CSV folders.")
    parser.add_argument("--output-dir", default=str(RESULT_ROOT), help="Directory for prediction and metric CSVs.")
    args = parser.parse_args()

    run(resolve_split_root(args.split_root), Path(args.output_dir))


if __name__ == "__main__":
    main()
