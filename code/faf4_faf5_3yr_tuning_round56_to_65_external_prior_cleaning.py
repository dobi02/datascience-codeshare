from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_log_error, r2_score

from faf4_faf5_3yr_tuning_round14_external_residual import load_external_state_year, load_split
from faf4_faf5_3yr_tuning_round41_to_55_external_rule_priors import (
    ROUTE,
    SPLITS,
    WEIGHTS,
    apply_rule_combo,
    combo_rules,
    factor_frame,
    group_base,
    route_sum,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round56_to_65_external_prior_cleaning"
UNIT = ROUTE + ["commodity"]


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


def clean_none(history: pd.DataFrame, target_year: int) -> pd.DataFrame:
    return history.copy()


def clean_logical_drop(history: pd.DataFrame, target_year: int) -> pd.DataFrame:
    out = history.copy()
    mask = ((out["tons"] <= 0) & (out["value"] > 0)) | ((out["tons"] > 0) & (out["value"] <= 0))
    out.loc[mask, "tons"] = np.nan
    return out


def clean_unit_value_drop(history: pd.DataFrame, target_year: int, upper: float) -> pd.DataFrame:
    out = history.copy()
    unit_value = out["value"] / out["tons"].replace(0.0, np.nan)
    mask = out["tons"].gt(0) & out["value"].gt(0) & unit_value.gt(upper)
    out.loc[mask, "tons"] = np.nan
    return out


def clean_unit_value_commodity_rule(history: pd.DataFrame, target_year: int, multiplier: float, min_cap: float = 1000.0) -> pd.DataFrame:
    out = history.copy()
    out["_unit_value"] = out["value"] / out["tons"].replace(0.0, np.nan)
    valid = out["tons"].gt(0) & out["value"].gt(0) & np.isfinite(out["_unit_value"])
    stats = out[valid].groupby("commodity")["_unit_value"].agg(
        uv_median="median",
        uv_mean="mean",
        uv_q75=lambda s: s.quantile(0.75),
        uv_q25=lambda s: s.quantile(0.25),
        uv_q99=lambda s: s.quantile(0.99),
    )
    stats["uv_iqr"] = stats["uv_q75"] - stats["uv_q25"]
    stats["uv_cap"] = np.maximum.reduce(
        [
            (stats["uv_median"] * multiplier).to_numpy(float),
            (stats["uv_q75"] + 6.0 * stats["uv_iqr"]).to_numpy(float),
            stats["uv_q99"].to_numpy(float),
            np.full(len(stats), min_cap, dtype=float),
        ]
    )
    out = out.merge(stats[["uv_mean", "uv_median", "uv_cap"]].reset_index(), on="commodity", how="left")
    mask = valid & out["_unit_value"].gt(out["uv_cap"])
    out.loc[mask, "tons"] = np.nan
    return out.drop(columns=["_unit_value", "uv_mean", "uv_median", "uv_cap"])


def clean_unit_value_commodity_winsor_rule(history: pd.DataFrame, target_year: int, multiplier: float, min_cap: float = 1000.0) -> pd.DataFrame:
    out = history.copy()
    out["_unit_value"] = out["value"] / out["tons"].replace(0.0, np.nan)
    valid = out["tons"].gt(0) & out["value"].gt(0) & np.isfinite(out["_unit_value"])
    stats = out[valid].groupby("commodity")["_unit_value"].agg(
        uv_median="median",
        uv_q75=lambda s: s.quantile(0.75),
        uv_q25=lambda s: s.quantile(0.25),
        uv_q99=lambda s: s.quantile(0.99),
    )
    stats["uv_iqr"] = stats["uv_q75"] - stats["uv_q25"]
    stats["uv_cap"] = np.maximum.reduce(
        [
            (stats["uv_median"] * multiplier).to_numpy(float),
            (stats["uv_q75"] + 6.0 * stats["uv_iqr"]).to_numpy(float),
            stats["uv_q99"].to_numpy(float),
            np.full(len(stats), min_cap, dtype=float),
        ]
    )
    out = out.merge(stats[["uv_cap"]].reset_index(), on="commodity", how="left")
    mask = valid & out["_unit_value"].gt(out["uv_cap"])
    out.loc[mask, "tons"] = out.loc[mask, "value"] / out.loc[mask, "uv_cap"]
    return out.drop(columns=["_unit_value", "uv_cap"])


def clean_unit_value_winsor_by_commodity(history: pd.DataFrame, target_year: int, q: float) -> pd.DataFrame:
    out = history.copy()
    uv = out["value"] / out["tons"].replace(0.0, np.nan)
    out["_unit_value"] = uv
    caps = out[out["tons"].gt(0) & out["value"].gt(0)].groupby("commodity")["_unit_value"].quantile(q).rename("_cap")
    out = out.merge(caps.reset_index(), on="commodity", how="left")
    mask = out["tons"].gt(0) & out["value"].gt(0) & out["_unit_value"].gt(out["_cap"])
    # Preserve value signal by reducing tons only for implausibly high value-per-ton rows.
    out.loc[mask, "tons"] = out.loc[mask, "value"] / out.loc[mask, "_cap"]
    return out.drop(columns=["_unit_value", "_cap"])


def clean_yoy_drop(history: pd.DataFrame, target_year: int, lower: float, upper: float) -> pd.DataFrame:
    out = history.sort_values(UNIT + ["year"]).copy()
    unit_year = out.groupby(UNIT + ["year"], as_index=False)["tons"].sum(min_count=1).sort_values(UNIT + ["year"])
    unit_year["prev"] = unit_year.groupby(UNIT)["tons"].shift(1)
    ratio = unit_year["tons"] / unit_year["prev"]
    flags = unit_year[unit_year["year"].ge(2017) & unit_year["prev"].gt(0) & ((ratio < lower) | (ratio > upper))][UNIT + ["year"]]
    if flags.empty:
        return out
    out = out.merge(flags.assign(_drop=True), on=UNIT + ["year"], how="left")
    out.loc[out["_drop"].fillna(False), "tons"] = np.nan
    return out.drop(columns=["_drop"])


def clean_combo(history: pd.DataFrame, target_year: int, parts: list[str]) -> pd.DataFrame:
    out = history.copy()
    for part in parts:
        out = CLEANERS[part](out, target_year)
    return out


def cleaner_dict() -> dict[str, object]:
    return {
        "none": clean_none,
        "logical_drop": clean_logical_drop,
        "uv_drop_gt_10000": lambda h, y: clean_unit_value_drop(h, y, 10000.0),
        "uv_drop_gt_50000": lambda h, y: clean_unit_value_drop(h, y, 50000.0),
        "uv_drop_gt_320000": lambda h, y: clean_unit_value_drop(h, y, 320000.0),
        "uv_winsor_commodity_q999": lambda h, y: clean_unit_value_winsor_by_commodity(h, y, 0.999),
        "uv_winsor_commodity_q9999": lambda h, y: clean_unit_value_winsor_by_commodity(h, y, 0.9999),
        "uv_commodity_drop_median_x50": lambda h, y: clean_unit_value_commodity_rule(h, y, 50.0),
        "uv_commodity_drop_median_x100": lambda h, y: clean_unit_value_commodity_rule(h, y, 100.0),
        "uv_commodity_winsor_median_x50": lambda h, y: clean_unit_value_commodity_winsor_rule(h, y, 50.0),
        "uv_commodity_winsor_median_x100": lambda h, y: clean_unit_value_commodity_winsor_rule(h, y, 100.0),
        "yoy_drop_0_2_5": lambda h, y: clean_yoy_drop(h, y, 0.2, 5.0),
        "yoy_drop_0_33_3": lambda h, y: clean_yoy_drop(h, y, 0.33, 3.0),
    }


CLEANERS = cleaner_dict()


def weighted_board(metric_df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    rows = []
    for exp, group in metric_df[metric_df["dataset"].eq(dataset)].groupby("experiment"):
        if set(group["split"]) != set(SPLITS):
            continue
        row = {"experiment": exp, "dataset": dataset}
        for metric in ["rmse", "mae", "wmape", "rmsle", "r2"]:
            row[f"weighted_{metric}"] = float(sum(WEIGHTS[s] * group.loc[group["split"].eq(s), metric].iloc[0] for s in SPLITS))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("weighted_rmse").reset_index(drop=True)


def diagnostic_rows(history: pd.DataFrame, split: str, dataset: str, cleaning: str) -> dict[str, object]:
    uv = history["value"] / history["tons"].replace(0.0, np.nan)
    return {
        "split": split,
        "dataset": dataset,
        "cleaning": cleaning,
        "rows": len(history),
        "tons_le0_value_gt0": int(((history["tons"] <= 0) & (history["value"] > 0)).sum()),
        "value_le0_tons_gt0": int(((history["value"] <= 0) & (history["tons"] > 0)).sum()),
        "unit_value_gt_10000": int((uv > 10000).sum()),
        "unit_value_gt_320000": int((uv > 320000).sum()),
    }


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    metric_rows = []
    diag_rows = []
    leakage_rows = []
    combos = combo_rules()
    policies = {
        "none": ["none"],
        "logical_drop": ["logical_drop"],
        "uv_drop_gt_10000": ["uv_drop_gt_10000"],
        "uv_drop_gt_50000": ["uv_drop_gt_50000"],
        "uv_drop_gt_320000": ["uv_drop_gt_320000"],
        "uv_winsor_commodity_q999": ["uv_winsor_commodity_q999"],
        "uv_winsor_commodity_q9999": ["uv_winsor_commodity_q9999"],
        "logical_uv10000": ["logical_drop", "uv_drop_gt_10000"],
        "logical_uv50000": ["logical_drop", "uv_drop_gt_50000"],
        "logical_uv320000": ["logical_drop", "uv_drop_gt_320000"],
        "logical_uv10000_yoy025": ["logical_drop", "uv_drop_gt_10000", "yoy_drop_0_2_5"],
        "logical_uv10000_yoy033": ["logical_drop", "uv_drop_gt_10000", "yoy_drop_0_33_3"],
        "logical_winsor999": ["logical_drop", "uv_winsor_commodity_q999"],
        "logical_winsor9999": ["logical_drop", "uv_winsor_commodity_q9999"],
        "uv_commodity_drop_x50": ["uv_commodity_drop_median_x50"],
        "uv_commodity_drop_x100": ["uv_commodity_drop_median_x100"],
        "uv_commodity_winsor_x50": ["uv_commodity_winsor_median_x50"],
        "uv_commodity_winsor_x100": ["uv_commodity_winsor_median_x100"],
        "logical_uv_commodity_drop_x50": ["logical_drop", "uv_commodity_drop_median_x50"],
        "logical_uv_commodity_drop_x100": ["logical_drop", "uv_commodity_drop_median_x100"],
        "logical_uv_commodity_winsor_x50": ["logical_drop", "uv_commodity_winsor_median_x50"],
        "logical_uv_commodity_winsor_x100": ["logical_drop", "uv_commodity_winsor_median_x100"],
    }

    for split in SPLITS:
        raw = load_split(split)
        for dataset, history, target in [
            ("val", raw["train"], raw["val"].rename(columns={"tons": "target"})),
            ("test", pd.concat([raw["train"], raw["context"]], ignore_index=True), raw["test"].rename(columns={"tons": "target"})),
        ]:
            target_year = int(target["year"].iloc[0])
            factors = factor_frame(target, target_year, state_year, national)
            leakage_rows.append({"split": split, "dataset": dataset, "target_year": target_year, "max_feature_year": int(factors["available_through_year"].max())})
            for policy, parts in policies.items():
                cleaned = clean_combo(history, target_year, parts)
                diag_rows.append(diagnostic_rows(cleaned, split, dataset, policy))
                base = group_base(cleaned, target, target_year)
                base_route = route_sum(base.rename(columns={"base_group_pred": "pred_group"}))
                merged = target.merge(base_route, on=ROUTE, how="left")
                metric_rows.append({"experiment": f"{policy}__baseline", "split": split, "dataset": dataset, **metrics(merged["target"], merged["pred"])})
                for combo_name in ["combo_all_top5", "combo_fuel_mfg_fert", "combo_demand_side"]:
                    pred_group = apply_rule_combo(base, factors, combos[combo_name])
                    pred = route_sum(pred_group)
                    merged = target.merge(pred, on=ROUTE, how="left")
                    metric_rows.append({"experiment": f"{policy}__{combo_name}", "split": split, "dataset": dataset, **metrics(merged["target"], merged["pred"])})

    metric_df = pd.DataFrame(metric_rows)
    metric_df.to_csv(RESULT_ROOT / "split_metrics.csv", index=False)
    pd.DataFrame(diag_rows).to_csv(RESULT_ROOT / "cleaning_diagnostics.csv", index=False)
    pd.DataFrame(leakage_rows).to_csv(RESULT_ROOT / "leakage_audit.csv", index=False)
    for dataset in ["val", "test"]:
        board = weighted_board(metric_df, dataset)
        board.to_csv(RESULT_ROOT / f"{dataset}_weighted_leaderboard.csv", index=False)
        print(f"\n{dataset} leaderboard")
        print(board.head(50).to_string(index=False))


if __name__ == "__main__":
    run()
