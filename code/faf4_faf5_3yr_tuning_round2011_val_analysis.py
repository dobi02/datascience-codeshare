"""Quick residual analysis of R2011 val predictions."""
from pathlib import Path
import pandas as pd, numpy as np
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "baselines"))
from faf4_faf5_3yr_tuning_round1801_to_1860_commodity_feature_search import ROUTE, SPLITS, load_split

RESULT_ROOT = PROJECT_ROOT / "output" / "faf4_faf5_3yr_tuning_round2011_route_alloc"

for split in SPLITS:
    raw = load_split(split)
    val = raw["val"]
    pred = pd.read_csv(RESULT_ROOT / f"val_pred_{split}.csv")
    rp = pred.groupby(ROUTE, as_index=False)["pred"].sum()
    m = val[ROUTE + ["tons"]].merge(rp, on=ROUTE, how="left").fillna({"pred": 0.0})
    m["err"] = m["tons"] - m["pred"]
    m["abs_err"] = m["err"].abs()
    m["sse"] = m["err"] ** 2
    print(f"\n=== {split} VAL top 15 routes by |error| ===")
    print(m.nlargest(15, "abs_err")[ROUTE + ["tons", "pred", "err"]].to_string(index=False))

    # Commodity-level breakdown for top routes
    top_routes = m.nlargest(15, "abs_err")[ROUTE].copy()
    val_comm = raw["val_commodity"]
    pred_comm = pred.rename(columns={"commodity_group": "commodity"})
    merged_comm = val_comm.merge(pred_comm[ENTITY + ["pred"]], on=ENTITY, how="left").fillna({"pred": 0.0})
    merged_comm["err"] = merged_comm["tons"] - merged_comm["pred"]
    merged_comm["abs_err"] = merged_comm["err"].abs()
    print(f"\n--- {split} commodity breakdown for top 5 error routes ---")
    for _, r in top_routes.head(5).iterrows():
        o, d = r["origin"], r["destination"]
        sub = merged_comm[(merged_comm["origin"]==o)&(merged_comm["destination"]==d)].sort_values("abs_err", ascending=False)
        print(f"\n{o} -> {d}:")
        print(sub[["commodity", "tons", "pred", "err", "abs_err"]].head(5).to_string(index=False))

ENTITY = ["origin", "destination", "commodity"]
