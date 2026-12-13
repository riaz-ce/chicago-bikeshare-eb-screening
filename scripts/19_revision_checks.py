"""Revision checks for the AAP manuscript (run after 17_historical_validation.py).

Adds, without changing the primary specification of script 17:
  A. exposure reconciliation: routing graph versus eligible screening network
  B. primary contrast by holdout year (2024, 2025) with the same fixed rankings
  C. list churn at the 5% budget (sites/miles entering and leaving after Divvy is added)
  D. paired block-bootstrap interval for capture among zero-history sites
  E. sensitivity: January-November 2023 Divvy trips only
  F. sensitivity: drop links with evidence of post-cutoff creation, i.e. whose OSM way id AND at least one
     end-node id exceed the last ids created by 31 Dec 2023 (way 1,235,937,500; node 11,474,218,750;
     bracketed from OSM API v0.6
     version-1 timestamps on 13 Dec 2026), with Divvy rerouted on that subgraph
  G. ledger of headline numbers with unrounded values, numerators and denominators
Outputs: outputs/step5/revision_*.csv and revision_meta.json
"""
from __future__ import annotations

import importlib
import json
import zipfile

import geopandas as gpd
import igraph as ig
import numpy as np
import osmnx as ox
import pandas as pd

from config import (ARTERIAL_PENALTY, CRS, CRS_WGS84, FACILITY_COST, FACILITY_RANK, HIGHWAY_COST, INTERIM, OUTPUTS,
                    PROCESSED, RAW, log)

h = importlib.import_module("17_historical_validation")
freq = h.freq
OUT = OUTPUTS / "step5"
WAY_MAX, NODE_MAX = 1_235_937_500, 11_474_218_750
NB_SENS = 500


def route(months: list[int], edge_ok: np.ndarray | None = None):
    """2023 Divvy trips routed on the cyclist-preference cost (as script 17), optionally on a subgraph."""
    frames = []
    for m in months:
        p = RAW / "divvy" / f"2023{m:02d}-divvy-tripdata.zip"
        with zipfile.ZipFile(p) as z:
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
    nodes = gpd.read_file(INTERIM / "network.gpkg", layer="nodes")
    edges = gpd.read_file(INTERIM / "network.gpkg", layer="edges", ignore_geometry=True)
    ok = np.ones(len(edges), bool) if edge_ok is None else edge_ok
    live = set(edges.u[ok]) | set(edges.v[ok])
    snap_nodes = nodes[nodes.node_id.isin(live)]
    st = gpd.sjoin_nearest(st, snap_nodes[["node_id", "geometry"]], max_distance=500, how="inner")
    st = st[~st.index.duplicated()]
    t["o"], t["d"] = t.start_station_id.map(st.node_id), t.end_station_id.map(st.node_id)
    t = t.dropna(subset=["o", "d"])
    od = t[t.o != t.d].groupby(["o", "d"]).size().rename("n").reset_index()
    fac = h.facility_hist(edges, "fac_2022")
    cost = edges.length_ft * fac.map(FACILITY_COST).fillna(1.0)
    cost = cost * np.where((edges.arterial == 1) & (fac == "none"), ARTERIAL_PENALTY, 1.0)
    cost = cost * edges.highway.map(HIGHWAY_COST).fillna(1.0)
    vid = {nid: i for i, nid in enumerate(nodes.node_id)}
    sub = np.flatnonzero(ok)
    g = ig.Graph(n=len(vid), edges=list(zip(edges.u.iloc[sub].map(vid), edges.v.iloc[sub].map(vid))), directed=False)
    g.es["w"] = cost.iloc[sub].clip(lower=1).values
    load_sub = np.zeros(len(sub))
    od["ov"], od["dv"] = od.o.map(vid), od.d.map(vid)
    unrouted = 0
    for ov, grp in od.groupby("ov"):
        paths = g.get_shortest_paths(int(ov), to=grp.dv.astype(int).tolist(), weights="w", output="epath")
        for path, c in zip(paths, grp.n.values):
            if path:
                load_sub[path] += c
            else:
                unrouted += c
    load = np.zeros(len(edges))
    load[sub] = load_sub
    scale = 12 / len(months)  # annualise
    meta = {"months": months, "trips_routed": int(od.n.sum() - unrouted), "trips_unrouted": int(unrouted),
            "stations": int(len(st)), "edges_in_graph": int(ok.sum()),
            "bike_miles_yr": float((load * scale * edges.length_ft.values).sum() / 5280)}
    log(f"   routed {meta}")
    return pd.Series(load * scale, index=edges.edge_id.values), meta, fac.set_axis(edges.edge_id.values)


def sites_masked(site, cr, expo, fac_edge, edge_ok=None, node_ok=None):
    """As 17.sites, but junction legs restricted to retained edges; returns gdf, X filtered to retained sites."""
    gdf, X, _ = (freq.load_segments if site == "segments" else freq.load_intersections)(cr)
    e = gpd.read_file(INTERIM / "network.gpkg", layer="edges", ignore_geometry=True)[["edge_id", "u", "v", "street"]]
    keep_e = np.ones(len(e), bool) if edge_ok is None else edge_ok
    if site == "segments":
        trips = gdf.edge_id.map(expo).fillna(0).values
        gdf["fac_model"] = gdf.edge_id.map(fac_edge).fillna("none").values
        fac = pd.get_dummies(gdf.fac_model, prefix="fac", dtype=float).drop(columns="fac_none")
        X = pd.concat([X.drop(columns=[c for c in X if c.startswith("fac_")]), fac], axis=1)
        keep = gdf.edge_id.isin(set(e.edge_id[keep_e])).values
    else:
        e = e[keep_e]
        e = e.assign(trips=e.edge_id.map(expo).fillna(0), rank=e.edge_id.map(fac_edge).map(FACILITY_RANK).fillna(0))
        legs = pd.concat([e[["u", "trips", "rank", "street"]].rename(columns={"u": "node_id"}),
                          e[["v", "trips", "rank", "street"]].rename(columns={"v": "node_id"})])
        trips = gdf.node_id.map(legs.groupby("node_id").trips.sum().div(2)).fillna(0).values
        X["max_fac_rank"] = gdf.node_id.map(legs[legs.street == 1].groupby("node_id")["rank"].max()).fillna(0).values
        keep = np.ones(len(gdf), bool) if node_ok is None else np.array(gdf.node_id.isin(node_ok).values)
        keep = keep & np.array(gdf.node_id.isin(set(legs.node_id[legs.street == 1])).values)
    X["log_divvy"], X["no_divvy"] = np.log1p(trips), (trips == 0).astype(float)
    gdf["trips_model"] = trips
    gdf, X = gdf[keep].reset_index(drop=True), X[keep].reset_index(drop=True)
    X = X.loc[:, X.std() > 0]
    return gdf, X


def run_design(label, cr, expo, fac, edge_ok=None, node_ok=None, n_boot=NB_SENS):
    rows, models = [], {}
    for site in ("intersections", "segments"):
        gdf, X = sites_masked(site, cr, expo, fac, edge_ok, node_ok)
        h.counts(gdf, site, cr)
        S, m = h.fit_scores(site, gdf, X, with_secondary=False)
        r, _ = h.evaluate(site, gdf, S, h.PRIMARY, label, n_boot=n_boot)
        rows.append(r)
        units = gdf.length_ft.values / 5280 if site == "segments" else np.ones(len(gdf))
        models[site] = {"n_sites": int(len(gdf)), "units": float(units.sum()), "test_all": float(gdf.y_te.sum()),
                        "test_ka": float(gdf.ka_te.sum()), "aic_div": m["div"]["aic"], "aic_nodiv": m["nodiv"]["aic"],
                        "alpha_div": m["div"]["alpha"], "alpha_nodiv": m["nodiv"]["alpha"],
                        "converged": [m["div"]["converged"], m["nodiv"]["converged"]]}
        p = r[(r.ranking == "eb_div - eb_nodiv") & (r.budget == 0.05) & (r.endpoint == "all")].iloc[0]
        log(f"   {label} {site}: primary {p.capture * 100:+.2f} [{p.lo * 100:+.2f}, {p.hi * 100:+.2f}]; "
            f"dAIC {m['div']['aic'] - m['nodiv']['aic']:.0f}")
    return pd.concat(rows), models


def osm_way_ids(edges: pd.DataFrame) -> pd.Series:
    G = ox.load_graphml(INTERIM / "osm_bike.graphml")
    Gu = ox.convert.to_undirected(G)
    _, e = ox.convert.graph_to_gdfs(Gu)
    e = e.reset_index()
    assert (e.u.values == edges.u.values).all() and (e.v.values == edges.v.values).all()
    mx = e.osmid.map(lambda x: max(int(i) for i in x) if isinstance(x, list) else int(x))
    return pd.Series(mx.values, index=edges.edge_id.values)


def main() -> None:
    cr = pd.read_parquet(PROCESSED / "crash_level.parquet")
    raw = pd.read_parquet(RAW / "crashes.parquet", columns=["crash_record_id", "date_police_notified"])
    cr["notified"] = cr.crash_record_id.map(raw.set_index("crash_record_id").date_police_notified.pipe(pd.to_datetime))
    edges = gpd.read_file(INTERIM / "network.gpkg", layer="edges", ignore_geometry=True)
    meta = {}

    # --- primary design rebuilt (identical to script 17 "historical")
    expo = pd.read_parquet(INTERIM / "divvy_edge_exposure_hist2023.parquet").set_index("edge_id").trips_yr
    fac = h.facility_hist(edges, "fac_2022").set_axis(edges.edge_id.values)
    tabs, S, W = {}, {}, {}
    for site in ("intersections", "segments"):
        gdf, X = h.sites(site, cr, expo, fac)
        h.counts(gdf, site, cr)
        Ss, _ = h.fit_scores(site, gdf, X, with_secondary=False)
        key = "edge_id" if site == "segments" else "node_id"
        c = cr[cr.location_type == ("segment" if site == "segments" else "intersection")]
        for y in h.TEST:
            g = c[c.year == y].groupby(key).agg(n=("crash_record_id", "size"), ka=("y_ka", "sum"))
            gdf[f"y_{y}"], gdf[f"ka_{y}"] = gdf[key].map(g.n).fillna(0).values, gdf[key].map(g.ka).fillna(0).values
        tabs[site], S[site] = gdf, Ss

    # --- A. exposure reconciliation
    seg = tabs["segments"]
    st = edges.street == 1
    rec = {
        "routing_graph_edges": int(len(edges)), "routing_graph_miles": float(edges.length_ft.sum() / 5280),
        "routing_edges_with_trips": int((edges.edge_id.map(expo).fillna(0) > 0).sum()),
        "routing_bike_miles_yr": float((edges.edge_id.map(expo).fillna(0) * edges.length_ft).sum() / 5280),
        "street_edges": int(st.sum()), "street_miles": float(edges.length_ft[st].sum() / 5280),
        "eligible_segments": int(len(seg)), "eligible_miles": float(seg.length_ft.sum() / 5280),
        "eligible_with_trips": int((seg.trips_model > 0).sum()),
        "eligible_miles_with_trips": float(seg.length_ft[seg.trips_model > 0].sum() / 5280),
        "eligible_bike_miles_yr": float((seg.trips_model * seg.length_ft).sum() / 5280),
        "junctions": int(len(tabs["intersections"])),
        "junctions_with_trips": int((tabs["intersections"].trips_model > 0).sum()),
    }
    rec["routing_share_edges_with_trips"] = rec["routing_edges_with_trips"] / rec["routing_graph_edges"]
    rec["eligible_share_with_trips"] = rec["eligible_with_trips"] / rec["eligible_segments"]
    rec["eligible_share_miles_with_trips"] = rec["eligible_miles_with_trips"] / rec["eligible_miles"]
    rec["non_eligible_bike_miles_yr"] = rec["routing_bike_miles_yr"] - rec["eligible_bike_miles_yr"]
    by_hw = edges.assign(t=edges.edge_id.map(expo).fillna(0), mi=edges.length_ft / 5280,
                         elig=edges.edge_id.isin(set(seg.edge_id)))
    by_hw["bm"] = by_hw.t * by_hw.mi
    hw = by_hw.groupby(["elig", "highway"]).agg(edges=("edge_id", "size"), miles=("mi", "sum"),
                                                 with_trips=("t", lambda x: int((x > 0).sum())), bike_miles=("bm", "sum"))
    hw.reset_index().to_csv(OUT / "revision_exposure_by_highway.csv", index=False)
    meta["exposure_reconciliation"] = rec
    log(f"A. {rec}")

    # --- B. per-year contrasts and D. zero-history paired interval, C. churn
    yr_rows, zh_rows, churn_rows = [], [], []
    for site, gdf in tabs.items():
        units = gdf.length_ft.values / 5280 if site == "segments" else np.ones(len(gdf))
        for y in h.TEST:
            g2 = gdf.copy()
            g2["y_te"], g2["ka_te"] = g2[f"y_{y}"], g2[f"ka_{y}"]
            r, _ = h.evaluate(site, g2, S[site], ["count", "eb_nodiv", "eb_div"], f"year_{y}", n_boot=h.N_BOOT)
            yr_rows.append(r.assign(year=y))
        ub, inv = np.unique(gdf.block.values, return_inverse=True)
        rng = np.random.default_rng(h.SEED)
        mult = np.stack([np.bincount(d, minlength=len(ub)) for d in rng.integers(0, len(ub), (h.N_BOOT, len(ub)))])
        zero = gdf.y_tr.values == 0
        for share in h.BUDGETS:
            w = {r: h.inclusion(S[site][r].values, units, share)[0] for r in ("count", "eb_nodiv", "eb_div", "spf_div")}
            y = gdf.y_te.values * zero
            tot = mult @ np.bincount(inv, weights=y, minlength=len(ub))
            cap = {r: (mult @ np.bincount(inv, weights=w[r] * y, minlength=len(ub))) / tot for r in w}
            for r in w:
                zh_rows.append({"site": site, "budget": share, "ranking": r, "zero_history_test_crashes": y.sum(),
                                "captured": (w[r] * y).sum(), "capture_share": (w[r] * y).sum() / y.sum(),
                                "lo": np.percentile(cap[r], 2.5), "hi": np.percentile(cap[r], 97.5),
                                "zero_history_units_selected": (w[r] * units * zero).sum()})
            d = cap["eb_div"] - cap["eb_nodiv"]
            zh_rows.append({"site": site, "budget": share, "ranking": "eb_div - eb_nodiv",
                            "captured": ((w["eb_div"] - w["eb_nodiv"]) * y).sum(),
                            "capture_share": ((w["eb_div"] - w["eb_nodiv"]) * y).sum() / y.sum(),
                            "lo": np.percentile(d, 2.5), "hi": np.percentile(d, 97.5),
                            "zero_history_test_crashes": y.sum()})
            a, b = w["eb_div"], w["eb_nodiv"]
            enter, leave = np.clip(a - b, 0, None), np.clip(b - a, 0, None)
            churn_rows.append({
                "site": site, "budget": share,
                "jaccard_ids": float(((a > 0) & (b > 0)).sum() / ((a > 0) | (b > 0)).sum()),
                "weighted_jaccard_units": float(np.minimum(a, b) @ units / (np.maximum(a, b) @ units)),
                "units_in_list": float(a @ units), "units_entering": float(enter @ units),
                "units_leaving": float(leave @ units), "sites_entering": float(((a > 0) & (b == 0)).sum()),
                "sites_leaving": float(((b > 0) & (a == 0)).sum()),
                "test_crashes_entering": float(enter @ gdf.y_te.values),
                "test_crashes_leaving": float(leave @ gdf.y_te.values),
                "ka_entering": float(enter @ gdf.ka_te.values), "ka_leaving": float(leave @ gdf.ka_te.values),
                "entering_zero_history_units": float(enter @ (units * zero)),
                "leaving_zero_history_units": float(leave @ (units * zero))})
    pd.concat(yr_rows).to_csv(OUT / "revision_by_year.csv", index=False)
    pd.DataFrame(zh_rows).to_csv(OUT / "revision_zero_history.csv", index=False)
    pd.DataFrame(churn_rows).to_csv(OUT / "revision_churn.csv", index=False)
    for r in churn_rows:
        log(f"C. {r}")

    # --- E. Jan-Nov 2023 Divvy
    log("E. January-November 2023 trips")
    ex11, meta["jan_nov_exposure"], fac11 = route(list(range(1, 12)))
    r11, m11 = run_design("divvy_jan_nov_2023", cr, ex11, fac11)
    meta["models_jan_nov"] = m11
    meta["spearman_janNov_vs_full_eligible"] = float(
        pd.Series(seg.edge_id.map(ex11).values).rank().corr(pd.Series(seg.trips_model.values).rank()))

    # --- F. pre-cutoff OSM links
    log("F. OSM links created on or before 31 Dec 2023")
    way_max = osm_way_ids(edges)
    way_new = way_max.values > WAY_MAX
    node_new = (edges.u.values > NODE_MAX) | (edges.v.values > NODE_MAX)
    edge_ok = ~(way_new & node_new)  # drop links with both a post-cutoff way and a post-cutoff end node
    meta["precutoff_network"] = {"edges_total": int(len(edges)), "edges_retained": int(edge_ok.sum()),
                                 "miles_total": float(edges.length_ft.sum() / 5280),
                                 "miles_retained": float(edges.length_ft[edge_ok].sum() / 5280),
                                 "street_miles_retained": float(edges.length_ft[edge_ok & st.values].sum() / 5280),
                                 "edges_way_new": int(way_new.sum()), "edges_node_new": int(node_new.sum()),
                                 "street_edges_dropped": int((~edge_ok & st.values).sum()),
                                 "way_id_max": WAY_MAX, "node_id_max": NODE_MAX}
    exP, meta["precutoff_exposure"], facP = route(list(range(1, 13)), edge_ok)
    node_ok = set(edges.u[edge_ok]) | set(edges.v[edge_ok])
    rP, mP = run_design("precutoff_osm_links", cr, exP, facP, edge_ok, node_ok)
    meta["models_precutoff"] = mP
    pd.concat([r11, rP]).to_csv(OUT / "revision_sensitivity.csv", index=False)

    # --- G. ledger (primary design from script 17 outputs, unrounded)
    v = pd.read_csv(OUT / "validation_historical.csv")
    v = v[v.design == "historical"]
    led = []
    for _, x in v.iterrows():
        led.append({"run": "17 historical (1,000 reps)", "site": x.site, "endpoint": x.endpoint, "budget": x.budget,
                    "ranking": x.ranking, "numerator_weighted": x.get("captured_events"),
                    "denominator": x.test_events, "point": x.capture, "lo": x.lo, "hi": x.hi,
                    "bootstrap": "H3 r7 blocks, 1000, seed 42, rankings fixed",
                    "source": "outputs/step5/validation_historical.csv"})
    pd.DataFrame(led).to_csv(OUT / "revision_ledger.csv", index=False)
    (OUT / "revision_meta.json").write_text(json.dumps(meta, indent=2, default=float))
    log("done")


if __name__ == "__main__":
    main()
