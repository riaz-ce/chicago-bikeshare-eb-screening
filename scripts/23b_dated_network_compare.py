"""Compare the dated-network rerun (outputs/dated2023, script 23) with the primary run (outputs/step5).

Writes outputs/dated2023/dated_vs_primary.csv (every ranking and contrast, both networks side by side)
and outputs/dated2023/dated_vs_primary_meta.json (sites, miles, crashes, budgets, model fit, crash flow).
"""
from __future__ import annotations

import json

import pandas as pd

from config import OUTPUTS, log

P, D = OUTPUTS / "step5", OUTPUTS / "dated2023"
KEYS = ["site", "endpoint", "budget", "ranking"]


def main() -> None:
    a = pd.read_csv(P / "validation_historical.csv")
    b = pd.read_csv(D / "validation_historical.csv")
    a, b = a[a.design == "historical"], b[b.design == "historical"]
    cols = ["capture", "lo", "hi", "test_events", "captured_events", "sites_or_miles_in_budget"]
    m = a[KEYS + cols].merge(b[KEYS + cols], on=KEYS, suffixes=("_2026", "_2023"), validate="one_to_one")
    assert len(m) == len(a) == len(b)
    m.to_csv(D / "dated_vs_primary.csv", index=False)

    ma, mb = (json.loads((x / "step5_meta.json").read_text()) for x in (P, D))
    out = {"flow_2026": ma["flow"], "flow_2023": mb["flow"]}
    for site in ("intersections", "segments"):
        for tag, mm in (("2026", ma), ("2023", mb)):
            s = mm["models"][f"{site}:historical"]
            prim = m[(m.site == site) & (m.endpoint == "all") & (m.budget == 0.05) & (m.ranking == "eb_div")].iloc[0]
            out[f"{site}_{tag}"] = {
                "n_sites": s["n_sites"], "miles": s["miles"], "events_train": s["events_tr"],
                "events_holdout": s["events_te"], "budget_5pct_units": prim[f"sites_or_miles_in_budget_{tag}"],
                "aic_div": s["div"]["aic"], "aic_nodiv": s["nodiv"]["aic"],
                "converged": [s["div"]["converged"], s["nodiv"]["converged"]],
                "share_sites_zero_exposure": s["share_sites_zero_exposure"]}
        p = m[(m.site == site) & (m.endpoint == "all") & (m.budget == 0.05) & (m.ranking == "eb_div - eb_nodiv")].iloc[0]
        log(f"   {site}: primary contrast 2026 {100 * p.capture_2026:+.1f} [{100 * p.lo_2026:+.1f}, {100 * p.hi_2026:+.1f}]"
            f"  ->  2023 {100 * p.capture_2023:+.1f} [{100 * p.lo_2023:+.1f}, {100 * p.hi_2023:+.1f}]")
    (D / "dated_vs_primary_meta.json").write_text(json.dumps(out, indent=2, default=float))
    log("done")


if __name__ == "__main__":
    main()
