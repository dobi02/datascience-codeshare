from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from faf4_faf5_3yr_tuning_round41_to_55_external_rule_priors import ROUTE, SPLITS, WEIGHTS, metrics, route_sum
from faf4_faf5_3yr_tuning_round471_to_500_commodity_error_guided import ENTITY, commodity_median_base, load_split
from faf4_faf5_3yr_tuning_round571_to_620_route_total_sources_scalar import scalar_normalize
from faf4_faf5_3yr_tuning_round661_to_720_structure_search import (
    load_external_state_year,
    numeric_columns,
    route_model_frame,
    training_frame,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round721_to_780_instability_residual"
RANDOM_STATE = 20260514

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)


def weighted_board(metric_df: pd.DataFrame, dataset: str, level: str) -> pd.DataFrame:
    rows = []
    scoped = metric_df[metric_df["dataset"].eq(dataset) & metric_df["level"].eq(level)]
    for exp, group in scoped.groupby("experiment"):
        if set(group["split"]) != set(SPLITS):
            continue
        row = {"experiment": exp, "dataset": dataset, "level": level}
        for metric in ["rmse", "mae", "wmape", "rmsle", "r2"]:
            row[f"weighted_{metric}"] = float(sum(WEIGHTS[s] * group.loc[group["split"].eq(s), metric].iloc[0] for s in SPLITS))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("weighted_rmse").reset_index(drop=True)


def add_residual_target(frame: pd.DataFrame, anchor_col: str) -> pd.DataFrame:
    out = frame.copy()
    out["anchor_pred"] = out[anchor_col].fillna(0.0).clip(lower=0.0)
    out["log_residual"] = np.log1p(out["target"].clip(lower=0.0)) - np.log1p(out["anchor_pred"])
    out["abs_log_residual"] = out["log_residual"].abs()
    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def instability_scores(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["gate_volatility"] = np.clip(out["route_volatility"].fillna(0.0) / 0.40, 0.0, 1.0)
    out["gate_shock"] = np.clip(out["shock_commodity_count"].fillna(0.0) / 3.0, 0.0, 1.0)
    out["gate_repair"] = np.clip(np.abs(np.log(out["robust_repair_ratio"].fillna(1.0).clip(0.50, 1.80))) / 0.20, 0.0, 1.0)
    out["gate_external"] = np.clip(out["external_abs_move_max"].fillna(0.0) / 0.20, 0.0, 1.0)
    out["gate_route_size"] = np.clip((out["base_rank_pct"].fillna(0.0) - 0.70) / 0.25, 0.0, 1.0)
    out["instability_gate"] = np.maximum.reduce([
        out["gate_volatility"].to_numpy(float),
        out["gate_shock"].to_numpy(float),
        out["gate_repair"].to_numpy(float),
        0.75 * out["gate_external"].to_numpy(float),
    ])
    out["large_instability_gate"] = out["instability_gate"] * out["gate_route_size"]
    out["commodity_instability_gate"] = np.maximum(out["gate_shock"], out["gate_repair"])
    out["external_instability_gate"] = np.maximum(out["gate_external"], out["commodity_instability_gate"]) * out["gate_route_size"]
    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def fit_residual_models(train: pd.DataFrame, pred_frame: pd.DataFrame) -> dict[str, np.ndarray]:
    cols = numeric_columns(train)
    blocked = {"log_residual", "abs_log_residual", "anchor_pred"}
    cols = [c for c in cols if c not in blocked]
    X_train = train[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    X_pred = pred_frame[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y = train["log_residual"].clip(-0.65, 0.65).to_numpy(float)

    # Make unstable/high-volume examples visible without letting tiny volatile routes dominate.
    weights = np.power(np.maximum(train["target"].to_numpy(float), 1.0), 0.55) * (1.0 + 0.8 * train["instability_gate"].to_numpy(float))

    models = {
        "hgb_instability_resid": HistGradientBoostingRegressor(
            loss="squared_error",
            learning_rate=0.035,
            max_iter=180,
            max_leaf_nodes=15,
            l2_regularization=0.35,
            min_samples_leaf=30,
            random_state=RANDOM_STATE,
        ),
        "rf_instability_resid": RandomForestRegressor(
            n_estimators=120,
            max_depth=8,
            min_samples_leaf=10,
            max_features=0.70,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "extra_instability_resid": ExtraTreesRegressor(
            n_estimators=140,
            max_depth=8,
            min_samples_leaf=8,
            max_features=0.75,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "ridge_instability_resid": make_pipeline(StandardScaler(), Ridge(alpha=25.0)),
    }

    out: dict[str, np.ndarray] = {}
    for name, model in models.items():
        if name == "ridge_instability_resid":
            model.fit(X_train, y)
        else:
            model.fit(X_train, y, sample_weight=weights)
        out[name] = np.clip(model.predict(X_pred), -0.55, 0.55)
    out["ens_tree_instability_resid"] = np.mean(
        [out["hgb_instability_resid"], out["rf_instability_resid"], out["extra_instability_resid"]],
        axis=0,
    )
    return out


def apply_log_residual(frame: pd.DataFrame, raw_resid: np.ndarray, gate_col: str, shrink: float, anchor_col: str = "prior_shrink075") -> pd.DataFrame:
    gate = frame[gate_col].to_numpy(float).clip(0.0, 1.0)
    anchor = frame[anchor_col].to_numpy(float).clip(min=0.0)
    pred = np.expm1(np.log1p(anchor) + shrink * raw_resid * gate)
    out = frame[ROUTE].copy()
    out["pred"] = np.maximum(np.nan_to_num(pred, nan=0.0, posinf=1e12, neginf=0.0), 0.0)
    return out


def add_metric_rows(
    rows: list[dict[str, object]],
    experiment: str,
    split: str,
    dataset: str,
    route_target: pd.DataFrame,
    commodity_target: pd.DataFrame,
    route_pred: pd.DataFrame,
    commodity_pred: pd.DataFrame,
) -> None:
    route = route_target.rename(columns={"tons": "target"}).merge(route_pred, on=ROUTE, how="left").fillna({"pred": 0.0})
    rows.append({"experiment": experiment, "split": split, "dataset": dataset, "level": "route", **metrics(route["target"], route["pred"])})

    comm = commodity_target.merge(commodity_pred[ENTITY + ["pred"]], on=ENTITY, how="left").fillna({"pred": 0.0})
    rows.append({"experiment": experiment, "split": split, "dataset": dataset, "level": "commodity", **metrics(comm["tons"], comm["pred"])})


def route_pred_to_target(route_pred: pd.DataFrame) -> pd.DataFrame:
    return route_pred.rename(columns={"pred": "route_target_pred"})[ROUTE + ["route_target_pred"]]


def run() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    state_year, national = load_external_state_year()
    metric_rows: list[dict[str, object]] = []
    leakage_rows: list[dict[str, object]] = []

    shrinks = [0.04, 0.07, 0.10, 0.13]
    gate_cols = ["instability_gate", "large_instability_gate", "commodity_instability_gate", "external_instability_gate"]

    for split in SPLITS:
        raw = load_split(split)
        cases = [
            ("val", raw["train"], raw["val"], raw["val_commodity"]),
            ("test", pd.concat([raw["train"], raw["context"]], ignore_index=True), raw["test"], raw["test_commodity"]),
        ]
        for dataset, history, route_target, commodity_target in cases:
            target_year = int(route_target["year"].iloc[0])
            train = instability_scores(add_residual_target(training_frame(history, state_year, national), "prior_shrink075"))
            pred_frame = instability_scores(route_model_frame(history, route_target[ROUTE], target_year, state_year, national))
            leakage_rows.append({
                "split": split,
                "dataset": dataset,
                "target_year": target_year,
                "max_available_through_year": int(pred_frame["available_through_year"].max()),
                "allowed_feature_year": target_year - 3,
            })

            commodity_base = commodity_median_base(history, commodity_target, target_year).rename(columns={"median3": "pred"})[
                ENTITY + ["commodity_group", "pred"]
            ]

            for anchor_col in ["base_pred", "prior_shrink075", "prior_current"]:
                route_pred = pred_frame[ROUTE + [anchor_col]].rename(columns={anchor_col: "pred"})
                comm_pred = scalar_normalize(commodity_base, route_pred_to_target(route_pred), strength=1.0, cap=(0.85, 1.15))
                add_metric_rows(metric_rows, anchor_col, split, dataset, route_target, commodity_target, route_pred, comm_pred)

            raw_resids = fit_residual_models(train, pred_frame)
            for model_name, raw_resid in raw_resids.items():
                for gate_col in gate_cols:
                    for shrink in shrinks:
                        route_pred = apply_log_residual(pred_frame, raw_resid, gate_col, shrink)
                        comm_pred = scalar_normalize(commodity_base, route_pred_to_target(route_pred), strength=1.0, cap=(0.85, 1.15))
                        add_metric_rows(
                            metric_rows,
                            f"{model_name}__{gate_col}__shrink_{shrink:.2f}",
                            split,
                            dataset,
                            route_target,
                            commodity_target,
                            route_pred,
                            comm_pred,
                        )

    metric_df = pd.DataFrame(metric_rows)
    metric_df.to_csv(RESULT_ROOT / "split_metrics.csv", index=False)
    pd.DataFrame(leakage_rows).to_csv(RESULT_ROOT / "leakage_audit.csv", index=False)
    for dataset in ["val", "test"]:
        for level in ["route", "commodity"]:
            board = weighted_board(metric_df, dataset, level)
            board.to_csv(RESULT_ROOT / f"{dataset}_{level}_weighted_leaderboard.csv", index=False)
            print(f"\n{dataset} {level} leaderboard")
            print(board.head(40).to_string(index=False))


if __name__ == "__main__":
    run()
