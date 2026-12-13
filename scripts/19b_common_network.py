"""Common-network comparison for the identifier-based link-removal sensitivity (run after 19_revision_checks.py).

The link-removal sensitivity in script 19 changes three things at once: the eligible sites, the routed
exposure and the evaluation conditions (holdout crashes and the absolute mileage budget). This script holds the
evaluation conditions fixed. Both specifications are scored on the SAME sites (those eligible in both), the SAME
holdout crashes and the SAME absolute budget (5% / 1% of the common sites or common miles):
  original      models fitted on the full 2026 network with exposure routed on the full graph (script 17)
  link-removed  models refitted on the retained network with exposure rerouted on the retained graph (script 19)
Crashes are not reassigned: a crash keeps the site it was assigned to in the primary analysis; crashes at removed
sites are outside the common evaluation set for both specifications. Rankings from each fitted model are restricted
to the common sites before the budget is applied.
Also writes the six-class coverage table used by Table S2 and Fig. S1a.
Outputs: outputs/step5/revision_common_network.csv, revision_common_network_meta.json,
         revision_coverage_by_class.csv
"""
from __future__ import annotations

import importlib
import json

import geopandas as gpd
import numpy as np
import pandas as pd

from config import INTERIM, OUTPUTS, PROCESSED, RAW, log

r19 = importlib.import_module("19_revision_checks")
h = r19.h
OUT = OUTPUTS / "step5"
RANKS = ["eb_div", "eb_nodiv", "count"]


def scores(site, cr, expo, fac, edge_ok=None, node_ok=None):
    if edge_ok is None:
        gdf, X = h.sites(site, cr, expo, fac)
    else:
        gdf, X = r19.sites_masked(site, cr, expo, fac, edge_ok, node_ok)
    h.counts(gdf, site, cr)
    S, m = h.fit_scores(site, gdf, X, with_secondary=False)
    key = "edge_id" if site == "segments" else "node_id"
    S.index = gdf[key].values
    return gdf.set_index(key), S, m


def score_common(site, base, So, Sl, n_boot=h.N_BOOT):
    units = base.length_ft.values / 5280 if site == "segments" else np.ones(len(base))
    ub, inv = np.unique(base.block.values, return_inverse=True)
    rng = np.random.default_rng(h.SEED)
    mult = np.stack([np.bincount(d, minlength=len(ub)) for d in rng.integers(0, len(ub), (n_boot, len(ub)))])
    rows = []
    for share in h.BUDGETS:
        W = {f"{r}_orig": h.inclusion(So[r].values, units, share)[0] for r in RANKS}
        W.update({f"{r}_lr": h.inclusion(Sl[r].values, units, share)[0] for r in RANKS})
        for tgt in ("y_te", "ka_te"):
            y = base[tgt].values
            tot = mult @ np.bincount(inv, weights=y, minlength=len(ub))
            boot = {k: (mult @ np.bincount(inv, weights=w * y, minlength=len(ub))) / tot for k, w in W.items()}
            pt = {k: (w * y).sum() / y.sum() for k, w in W.items()}
            ep = "all" if tgt == "y_te" else "KA"
            for k in W:
                lo, hi = np.percentile(boot[k], [2.5, 97.5])
                rows.append({"site": site, "budget": share, "endpoint": ep, "ranking": k, "capture": pt[k], "lo": lo,
                             "hi": hi, "captured": (W[k] * y).sum(), "test_events": y.sum(),
                             "budget_units": share * units.sum()})
            for a, b in (("eb_div_orig", "eb_nodiv_orig"), ("eb_div_lr", "eb_nodiv_lr"), ("eb_div_lr", "eb_div_orig"),
                         ("eb_nodiv_lr", "eb_nodiv_orig")):
                d = boot[a] - boot[b]
                lo, hi = np.percentile(d, [2.5, 97.5])
                rows.append({"site": site, "budget": share, "endpoint": ep, "ranking": f"{a} - {b}",
                             "capture": pt[a] - pt[b], "lo": lo, "hi": hi, "test_events": y.sum()})
            # difference-in-differences: Divvy contrast under link removal minus under the original specification
            dd = (boot["eb_div_lr"] - boot["eb_nodiv_lr"]) - (boot["eb_div_orig"] - boot["eb_nodiv_orig"])
            lo, hi = np.percentile(dd, [2.5, 97.5])
            rows.append({"site": site, "budget": share, "endpoint": ep, "ranking": "contrast_lr - contrast_orig",
                         "capture": (pt["eb_div_lr"] - pt["eb_nodiv_lr"]) - (pt["eb_div_orig"] - pt["eb_nodiv_orig"]),
                         "lo": lo, "hi": hi, "test_events": y.sum()})
    return rows


def coverage_by_class(cr):
    sc = pd.read_parquet(PROCESSED / "step5_scores_segments.parquet")[["edge_id", "y_tr", "y_te", "trips_2023"]]
    e = gpd.read_file(INTERIM / "network.gpkg", layer="edges", ignore_geometry=True)[["edge_id", "highway", "length_ft"]]
    cur = pd.read_parquet(INTERIM / "divvy_edge_exposure.parquet").set_index("edge_id").divvy_trips_yr
    s = sc.merge(e, on="edge_id")
    hw = s.highway.str.replace("_link", "")
    s["grp"] = np.select([hw.isin(["primary", "trunk"]), hw.eq("secondary"), hw.eq("tertiary"),
                          hw.isin(["residential", "living_street"]), hw.eq("unclassified")],
                         ["primary", "secondary", "tertiary", "residential", "unclassified"], "other (paths, service, other)")
    s["mi"], s["cur"] = s.length_ft / 5280, s.edge_id.map(cur).fillna(0)
    rows = [{"group": k, "segments": len(d), "miles": d.mi.sum(), "share_miles_hist_gt0": d.mi[d.trips_2023 > 0].sum() / d.mi.sum(),
             "share_miles_cur_gt0": d.mi[d.cur > 0].sum() / d.mi.sum(), "bike_mi_yr_hist": (d.trips_2023 * d.mi).sum(),
             "crashes_2018_23": d.y_tr.sum(), "crashes_2024_25": d.y_te.sum()} for k, d in s.groupby("grp")]
    pd.DataFrame(rows).to_csv(OUT / "revision_coverage_by_class.csv", index=False)


def main() -> None:
    cr = pd.read_parquet(PROCESSED / "crash_level.parquet")
    raw = pd.read_parquet(RAW / "crashes.parquet", columns=["crash_record_id", "date_police_notified"])
    cr["notified"] = cr.crash_record_id.map(raw.set_index("crash_record_id").date_police_notified.pipe(pd.to_datetime))
    coverage_by_class(cr)
    edges = gpd.read_file(INTERIM / "network.gpkg", layer="edges", ignore_geometry=True)
    expo = pd.read_parquet(INTERIM / "divvy_edge_exposure_hist2023.parquet").set_index("edge_id").trips_yr
    fac = h.facility_hist(edges, "fac_2022").set_axis(edges.edge_id.values)
    way_max = r19.osm_way_ids(edges)
    edge_ok = ~((way_max.values > r19.WAY_MAX) &
                ((edges.u.values > r19.NODE_MAX) | (edges.v.values > r19.NODE_MAX)))
    exL, metaL, facL = r19.route(list(range(1, 13)), edge_ok)
    node_ok = set(edges.u[edge_ok]) | set(edges.v[edge_ok])
    rows, meta = [], {"edges_retained": int(edge_ok.sum()), "exposure_link_removed": metaL}
    for site in ("intersections", "segments"):
        go, So, mo = scores(site, cr, expo, fac)
        gl, Sl, ml = scores(site, cr, exL, facL, edge_ok, node_ok)
        common = go.index.intersection(gl.index)
        base = go.loc[common]
        # crashes are not reassigned: per-site counts must agree between the two site tables
        same = bool((gl.loc[common, ["y_tr", "y_te", "ka_te"]].values == base[["y_tr", "y_te", "ka_te"]].values).all())
        units = base.length_ft.values / 5280 if site == "segments" else np.ones(len(base))
        meta[site] = {"sites_original": int(len(go)), "sites_link_removed": int(len(gl)), "sites_common": int(len(common)),
                      "units_common": float(units.sum()), "holdout_all_common": float(base.y_te.sum()),
                      "holdout_ka_common": float(base.ka_te.sum()), "holdout_all_original": float(go.y_te.sum()),
                      "crash_counts_identical_on_common_sites": same,
                      "budget_5pct_units": float(0.05 * units.sum()), "budget_1pct_units": float(0.01 * units.sum()),
                      "aic_original": [mo["div"]["aic"], mo["nodiv"]["aic"]], "aic_link_removed": [ml["div"]["aic"], ml["nodiv"]["aic"]]}
        rows += score_common(site, base, So.loc[common], Sl.loc[common])
        log(f"{site}: {meta[site]}")
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "revision_common_network.csv", index=False)
    (OUT / "revision_common_network_meta.json").write_text(json.dumps(meta, indent=2, default=float))
    p = res[(res.budget == 0.05) & (res.endpoint == "all") & res.ranking.str.contains(" - ")]
    for _, x in p.iterrows():
        log(f"   {x.site} {x.ranking}: {x.capture * 100:+.2f} [{x.lo * 100:+.2f}, {x.hi * 100:+.2f}]")
    log("done")


if __name__ == "__main__":
    main()
