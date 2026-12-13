"""Routing-fallback audit (final pre-submission check).

facility_hist() in script 17 gives street edges (street == 1, the screening network) the archived City
facility snapshot (fac_2022, valid 15 Nov 2021 - 15 Dec 2022). Routing edges outside the screening network
(street == 0: alleys, sidewalks, footways, service roads...) fall back to fac_current, which script 03 builds
as the better of the post-cutoff City layer (fac_2023plus, hvv9-38ut) and OSM tags (fac_osm, Dec 2026 extract).
Finally any edge tagged off-street in OSM is raised to off_street.

Alternative ("archived-only") rule: identical, except that non-street edges use the better of the archived
snapshot fac_2022 and fac_osm, so no post-cutoff City layer enters routing. OSM tags (12 Dec 2026 extract for the
primary network; 31 Dec 2023 attic extract for the dated rerun) are retained under both rules. The graph, trips, station snapping, OD matrix and every other cost term are
held fixed.

Outputs (outputs/step5/):
  routing_fallback_edges.csv   edges whose facility class or numerical cost differs, by class change
  routing_fallback_audit.json  edge counts and miles, trip-weighted path comparison, exposure changes
  routing_fallback_sensitivity.csv  matched screening rerun with the alternative exposure (if exposure changes)
  data/interim/divvy_edge_exposure_hist2023_archived_only.parquet
"""
from __future__ import annotations

import importlib
import json
import zipfile

import geopandas as gpd
import igraph as ig
import numpy as np
import pandas as pd

from config import (ARTERIAL_PENALTY, CRS, CRS_WGS84, FACILITY_COST, FACILITY_RANK, HIGHWAY_COST, INTERIM,
                    OUTPUTS, PROCESSED, RAW, log)

h = importlib.import_module("17_historical_validation")
OUT = OUTPUTS / "step5"
SNAP = "fac_2022"


def facility_archived_only(edges: pd.DataFrame, snap: str = SNAP) -> pd.Series:
    """As 17.facility_hist, but non-street edges use the archived snapshot (not fac_2023plus) with OSM tags."""
    ra = edges[snap].fillna("none").map(FACILITY_RANK).fillna(0)
    rb = edges.fac_osm.fillna("none").map(FACILITY_RANK).fillna(0)
    nonstreet = edges[snap].fillna("none").where(ra >= rb, edges.fac_osm.fillna("none"))
    fac = edges[snap].where(edges.street == 1, nonstreet).fillna("none")
    off = edges.fac_osm.eq("off_street") & (fac.map(FACILITY_RANK).fillna(0) < FACILITY_RANK["off_street"])
    return fac.mask(off, "off_street")


def cost_of(edges: pd.DataFrame, fac: pd.Series) -> np.ndarray:
    """Exactly the cost used in 17.route_exposure."""
    cost = edges.length_ft * fac.map(FACILITY_COST).fillna(1.0)
    cost = cost * np.where((edges.arterial == 1) & (fac == "none"), ARTERIAL_PENALTY, 1.0)
    cost = cost * edges.highway.map(HIGHWAY_COST).fillna(1.0)
    return cost.clip(lower=1).values


def od_matrix(nodes: gpd.GeoDataFrame) -> pd.DataFrame:
    """2023 station-to-station OD counts, built exactly as in 17.route_exposure."""
    frames = []
    for m in range(1, 13):
        with zipfile.ZipFile(RAW / "divvy" / f"2023{m:02d}-divvy-tripdata.zip") as z:
            name = next(n for n in z.namelist() if n.endswith(".csv") and not n.startswith("__MACOSX"))
            frames.append(pd.read_csv(z.open(name), usecols=["started_at", "ended_at", "start_station_id",
                                                              "end_station_id", "start_lat", "start_lng",
                                                              "end_lat", "end_lng"],
                                      dtype={"start_station_id": str, "end_station_id": str}))
    t = pd.concat(frames, ignore_index=True)
    t["started_at"] = pd.to_datetime(t.started_at, format="mixed")
    t["ended_at"] = pd.to_datetime(t.ended_at, format="mixed")
    dur = (t.ended_at - t.started_at).dt.total_seconds() / 60
    t = t[t.start_station_id.notna() & t.end_station_id.notna() & dur.between(1, 180)].copy()
    s = pd.concat([t[["start_station_id", "start_lat", "start_lng"]].set_axis(["sid", "lat", "lng"], axis=1),
                   t[["end_station_id", "end_lat", "end_lng"]].set_axis(["sid", "lat", "lng"], axis=1)])
    st = s.dropna().groupby("sid").median()
    st = gpd.GeoDataFrame(st, geometry=gpd.points_from_xy(st.lng, st.lat), crs=CRS_WGS84).to_crs(CRS)
    st = gpd.sjoin_nearest(st, nodes[["node_id", "geometry"]], max_distance=500, how="inner")
    st = st[~st.index.duplicated()]
    t["o"], t["d"] = t.start_station_id.map(st.node_id), t.end_station_id.map(st.node_id)
    t = t.dropna(subset=["o", "d"])
    return t[t.o != t.d].groupby(["o", "d"]).size().rename("n").reset_index()


def main() -> None:
    nodes = gpd.read_file(INTERIM / "network.gpkg", layer="nodes")
    edges = gpd.read_file(INTERIM / "network.gpkg", layer="edges", ignore_geometry=True)
    fa, fb = h.facility_hist(edges, SNAP), facility_archived_only(edges)
    ca, cb = cost_of(edges, fa), cost_of(edges, fb)
    mi = edges.length_ft.values / 5280
    street = edges.street.values == 1
    fac_diff, cost_diff = (fa != fb).values, ~np.isclose(ca, cb, rtol=0, atol=1e-9)
    assert not (fac_diff & street).any(), "street edges must be unaffected"
    log(f"facility differs on {fac_diff.sum():,} edges ({mi[fac_diff].sum():.1f} mi); "
        f"cost differs on {cost_diff.sum():,} edges ({mi[cost_diff].sum():.1f} mi)")
    chg = pd.DataFrame({"fac_actual": fa[fac_diff].values, "fac_archived_only": fb[fac_diff].values,
                        "fac_2023plus": edges.fac_2023plus[fac_diff].values, "fac_2022": edges[SNAP][fac_diff].values,
                        "fac_osm": edges.fac_osm[fac_diff].values, "highway": edges.highway[fac_diff].values,
                        "miles": mi[fac_diff], "cost_actual": ca[fac_diff], "cost_archived_only": cb[fac_diff]})
    by = (chg.groupby(["fac_actual", "fac_archived_only", "highway"])
          .agg(edges=("miles", "size"), miles=("miles", "sum"),
               cost_actual=("cost_actual", "sum"), cost_archived_only=("cost_archived_only", "sum")).reset_index())
    by.to_csv(OUT / "routing_fallback_edges.csv", index=False)
    log("\n" + by.to_string())

    log("OD matrix (2023, docked both ends, 1-180 min)")
    od = od_matrix(nodes)
    vid = {nid: i for i, nid in enumerate(nodes.node_id)}
    pairs = list(zip(edges.u.map(vid), edges.v.map(vid)))
    ga = ig.Graph(n=len(vid), edges=pairs, directed=False)
    gb = ig.Graph(n=len(vid), edges=pairs, directed=False)
    ga.es["w"], gb.es["w"] = ca, cb
    od["ov"], od["dv"] = od.o.map(vid), od.d.map(vid)
    la, lb = np.zeros(len(edges)), np.zeros(len(edges))
    s = {"od_pairs": int(len(od)), "trips": int(od.n.sum()), "unrouted_actual": 0, "unrouted_alt": 0,
         "od_pairs_path_changed": 0, "trips_path_changed": 0,
         "trips_using_cost_changed_edges_actual": 0, "trips_using_cost_changed_edges_alt": 0,
         "trips_using_cost_changed_edges_either": 0, "trip_miles_actual": 0.0, "trip_miles_alt": 0.0,
         "trip_miles_on_changed_paths_actual": 0.0, "trip_miles_on_changed_paths_alt": 0.0}
    for ov, grp in od.groupby("ov"):
        tgt = grp.dv.astype(int).tolist()
        pa = ga.get_shortest_paths(int(ov), to=tgt, weights="w", output="epath")
        pb = gb.get_shortest_paths(int(ov), to=tgt, weights="w", output="epath")
        for p, q, c in zip(pa, pb, grp.n.values):
            if p:
                la[p] += c
            else:
                s["unrouted_actual"] += int(c)
            if q:
                lb[q] += c
            else:
                s["unrouted_alt"] += int(c)
            ua, ub = bool(cost_diff[p].any()) if p else False, bool(cost_diff[q].any()) if q else False
            s["trips_using_cost_changed_edges_actual"] += int(c) * ua
            s["trips_using_cost_changed_edges_alt"] += int(c) * ub
            s["trips_using_cost_changed_edges_either"] += int(c) * (ua or ub)
            ma, mb = mi[p].sum() if p else 0.0, mi[q].sum() if q else 0.0
            s["trip_miles_actual"] += c * ma
            s["trip_miles_alt"] += c * mb
            if p != q:
                s["od_pairs_path_changed"] += 1
                s["trips_path_changed"] += int(c)
                s["trip_miles_on_changed_paths_actual"] += c * ma
                s["trip_miles_on_changed_paths_alt"] += c * mb

    # the actual rule must reproduce the exposure saved by script 17 exactly
    saved = pd.read_parquet(INTERIM / "divvy_edge_exposure_hist2023.parquet").set_index("edge_id").trips_yr
    assert np.array_equal(saved.reindex(edges.edge_id).values, la), "actual rule does not reproduce saved exposure"
    log("actual rule reproduces divvy_edge_exposure_hist2023.parquet exactly")
    expo_a = pd.Series(la, index=edges.edge_id.values)
    expo_b = pd.Series(lb, index=edges.edge_id.values)
    pd.DataFrame({"edge_id": edges.edge_id.values, "trips_yr": lb}).to_parquet(
        INTERIM / "divvy_edge_exposure_hist2023_archived_only.parquet", index=False)
    d = lb - la
    s.update({"edges_total": int(len(edges)), "edges_street": int(street.sum()),
              "edges_facility_changed": int(fac_diff.sum()), "miles_facility_changed": float(mi[fac_diff].sum()),
              "edges_cost_changed": int(cost_diff.sum()), "miles_cost_changed": float(mi[cost_diff].sum()),
              "edges_load_changed": int((d != 0).sum()), "street_edges_load_changed": int(((d != 0) & street).sum()),
              "abs_load_change_street_trips": float(np.abs(d[street]).sum()),
              "osm_extract": (("Overpass attic query dated 31 Dec 2023 (script 02d)" if (INTERIM / "osm_cache_2023").exists()
                               else "Overpass data timestamp 12 Dec 2026 (INPUT_MANIFEST.csv)")
                              + "; fac_osm uses tags highway, bicycle, cycleway, cycleway:left/right/both"),
              "city_layers": {"fac_2022": "9saw-v2cz, valid 15 Nov 2021 - 15 Dec 2022",
                              "fac_2023plus": "hvv9-38ut, current layer from 15 Dec 2022, downloaded Dec 2026 (post-cutoff)"}})

    cr = pd.read_parquet(PROCESSED / "crash_level.parquet")
    raw = pd.read_parquet(RAW / "crashes.parquet", columns=["crash_record_id", "date_police_notified"])
    cr["notified"] = cr.crash_record_id.map(raw.set_index("crash_record_id").date_police_notified.pipe(pd.to_datetime))
    fac_hist = fa.set_axis(edges.edge_id.values)
    rows, changed = [], {}
    for site in ("intersections", "segments"):
        ga_, _ = h.sites(site, cr, expo_a, fac_hist)
        gb_, Xb = h.sites(site, cr, expo_b, fac_hist)
        dt = gb_.trips_model.values - ga_.trips_model.values
        changed[site] = {"sites": int(len(ga_)), "sites_exposure_changed": int((dt != 0).sum()),
                         "sites_zero_to_positive": int(((ga_.trips_model == 0) & (gb_.trips_model > 0)).sum()),
                         "sites_positive_to_zero": int(((ga_.trips_model > 0) & (gb_.trips_model == 0)).sum()),
                         "max_abs_change_trips": float(np.abs(dt).max()),
                         "sum_abs_change_trips": float(np.abs(dt).sum()),
                         "sum_trips_actual": float(ga_.trips_model.sum())}
        log(f"   {site}: {changed[site]}")
        if (dt != 0).any():
            h.counts(gb_, site, cr)
            S, m = h.fit_scores(site, gb_, Xb, with_secondary=False)
            r, _ = h.evaluate(site, gb_, S, h.PRIMARY, "archived_only_fallback", n_boot=h.N_BOOT)
            r["aic_div"], r["aic_nodiv"] = m["div"]["aic"], m["nodiv"]["aic"]
            r["converged"] = bool(m["div"]["converged"] and m["nodiv"]["converged"])
            rows.append(r)
            p = r[(r.ranking == "eb_div - eb_nodiv") & (r.endpoint == "all")]
            for _, x in p.iterrows():
                log(f"   {site} {x.budget:.0%}: {100 * x.capture:+.1f} [{100 * x.lo:+.1f}, {100 * x.hi:+.1f}]")
    s["eligible_site_exposure"] = changed
    if rows:
        pd.concat(rows).to_csv(OUT / "routing_fallback_sensitivity.csv", index=False)
    (OUT / "routing_fallback_audit.json").write_text(json.dumps(s, indent=2, default=float))
    log(json.dumps({k: v for k, v in s.items() if k != "eligible_site_exposure"}, default=float))
    log("done")


if __name__ == "__main__":
    main()
