"""Step 2a (robustness) - Is the severity model learning the police reporting process?

Desk reports (filed later at a police station) are mostly no-injury crashes, and fields such as
driver vision or cyclist action are more often "UNKNOWN" in them. If the model's skill came from
recognising desk reports, it would collapse when only on-scene reports are used.
Uses the tuned parameters from 07_severity_model.py.
"""
from __future__ import annotations

import importlib
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from config import OUTPUTS, PROCESSED, log

sev = importlib.import_module("07_severity_model")
OUT = OUTPUTS / "step2"


def main() -> None:
    rows = []
    base = sev.prepare(pd.read_parquet(PROCESSED / "crash_level.parquet"))
    for target in ("y_ka", "y_injury"):
        params = json.loads((OUT / f"severity_{target}_params.json").read_text())
        d0 = base[base[target].notna() & (base.location_type != "unmatched")].reset_index(drop=True)
        X0 = sev.design_matrix(d0, sev.POLICE_NUM + sev.GIS_NUM, sev.POLICE_CAT + sev.GIS_CAT)
        for sample, mask in (("all reports", np.ones(len(d0), bool)),
                             ("on-scene only", (d0.report_type == "ON SCENE").values)):
            d, X = d0[mask].reset_index(drop=True), X0[mask].reset_index(drop=True)
            y = d[target].astype(int)
            sp = list(GroupKFold(5).split(X, y, d.block_r7))
            p = sev.oof_predict(lambda: sev.xgb_model(params), X, y, sp)
            r = {"outcome": target, "sample": sample, **sev.metrics(y, p, n_boot=500)}
            rows.append(r)
            log(f"{target:8s} {sample:14s} n={r['n']:,} prev={r['prevalence']:.3f} "
                f"ROC {r['roc_auc']:.3f} [{r['roc_auc_lo']:.3f}-{r['roc_auc_hi']:.3f}] PR {r['pr_auc']:.3f}")
    pd.DataFrame(rows).to_csv(OUT / "severity_robustness_onscene.csv", index=False)


if __name__ == "__main__":
    main()
