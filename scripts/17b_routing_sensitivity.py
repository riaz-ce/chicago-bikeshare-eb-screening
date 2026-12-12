"""Step 5b - Routing-choice sensitivity for the historical-cutoff validation.

Re-routes the 2023 Divvy trips by plain shortest path (no facility, arterial or path-type costs),
refits the matched SPF/EB models of the historical design, and scores them on 2024-2025 crashes.
Facility covariates stay as in the primary design (archived 2022 snapshot), so only the exposure
proxy changes. Reported against the primary (preference-routed) design: capture, the primary
contrast and overlap of the top-5% lists.

Outputs: outputs/step5/routing_sensitivity.csv, outputs/log_17b.txt
"""
import importlib
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

h = importlib.import_module("17_historical_validation")
log = h.log


def main() -> None:
    cr = pd.read_parquet(h.PROCESSED / "crash_level.parquet")
    raw = pd.read_parquet(h.RAW / "crashes.parquet", columns=["crash_record_id", "date_police_notified"])
    cr["notified"] = cr.crash_record_id.map(raw.set_index("crash_record_id").date_police_notified.pipe(pd.to_datetime))

    # primary (preference-routed) exposure saved by script 17; facility layer recomputed the same way
    edges = h.gpd.read_file(h.INTERIM / "network.gpkg", layer="edges", ignore_geometry=True)
    pref = pd.read_parquet(h.INTERIM / "divvy_edge_exposure_hist2023.parquet").set_index("edge_id").trips_yr
    fac_hist = h.facility_hist(edges, "fac_2022").set_axis(edges.edge_id.values)

    log("shortest-path routing of 2023 trips")
    h.FACILITY_COST = {k: 1.0 for k in h.FACILITY_COST}
    h.ARTERIAL_PENALTY = 1.0
    h.HIGHWAY_COST = {}
    sp, meta, _ = h.route_exposure(h.HIST_YEARS, "fac_2022")
    sp = sp.set_index("edge_id").trips_yr
    both = (pref > 0) | (sp > 0)
    rho = float(spearmanr(pref[both], sp.reindex(pref.index)[both]).correlation)
    log(f"   Spearman preference vs shortest (edges with trips under either): {rho:.3f}")

    rows = []
    for site in ("intersections", "segments"):
        out = {}
        for label, ex in (("preference (primary)", pref), ("shortest path", sp)):
            gdf, X = h.sites(site, cr, ex, fac_hist)
            h.counts(gdf, site, cr)
            S, m = h.fit_scores(site, gdf, X, with_secondary=False)
            r, _ = h.evaluate(site, gdf, S, h.PRIMARY, label, n_boot=500)
            units = gdf.length_ft.values / 5280 if site == "segments" else np.ones(len(gdf))
            out[label] = (S, units)
            for _, x in r[(r.budget == 0.05)].iterrows():
                if x.ranking in ("eb_div", "eb_nodiv", "eb_div - eb_nodiv", "spf_div - spf_nodiv"):
                    rows.append({"site": site, "routing": label, "endpoint": x.endpoint, "quantity": x.ranking,
                                 "value": x.capture, "lo": x.lo, "hi": x.hi,
                                 "aic_div": m["div"]["aic"], "alpha_div": m["div"]["alpha"]})
        (Sa, u), (Sb, _) = out["preference (primary)"], out["shortest path"]
        a = h.inclusion(Sa.eb_div.values, u, 0.05)[0] > 0
        b = h.inclusion(Sb.eb_div.values, u, 0.05)[0] > 0
        jac = float((a & b).sum() / (a | b).sum())
        rows.append({"site": site, "routing": "shortest path", "endpoint": "list", "quantity": "jaccard_top5_eb_div_vs_primary",
                     "value": jac, "lo": np.nan, "hi": np.nan, "aic_div": np.nan, "alpha_div": np.nan})
        log(f"   {site}: Jaccard of EB-with-Divvy top 5% lists = {jac:.3f}")
    res = pd.DataFrame(rows)
    res["spearman_edges"] = rho
    res.to_csv(h.OUT / "routing_sensitivity.csv", index=False)
    log(res.to_string())
    log("done")


if __name__ == "__main__":
    main()
