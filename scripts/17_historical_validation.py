"""Step 5 - Historical-cutoff (retrospective temporal) validation of bicycle network screening.

Question: at a fixed screening budget, does routed Divvy exposure improve the identification of
street segments and junctions with later police-reported bicycle crashes, beyond a model with the
same road data and crash history?

ANALYSIS PLAN FOR THE REVISED RUN
  This comparison was specified before the revised run. Related rankings had already been evaluated
  on the same 2024-2025 crash records in an earlier version of this work, so the holdout is not a
  previously unseen confirmatory test set; the plan is pre-specified relative to the revised run only
  (manuscript Section 4.1, Supplementary Appendix C).
  Cutoff        31 Dec 2023. Training outcomes 2018-2023 (crashes notified to police by the cutoff);
                holdout outcomes 2024-2025.
  Eligible      all street segments >= 10 ft and all street junctions of the network, including
                sites with zero prior crashes.
  Exposure      2023 Divvy trips (station-based, 1-180 min) routed on the cyclist-preference cost
                using the last City bike-route inventory archived before the cutoff (snapshot valid
                2021-11-15 to 2022-12-15) plus OSM off-street paths.
  Primary endpoint     share of 2024-2025 police-reported bicycle crashes (all severities) captured.
  Primary budget       top 5% of junctions (by site count); top 5% of segment network miles.
  Primary contrast     EB with Divvy minus EB without Divvy (same covariates otherwise, same
                       eligible sites, same windows), separately for junctions and segments.
  Secondary            KA (fatal or serious) capture; 1% budget; capture curves; historical counts
                       (junctions) and counts per mile (segments); unshrunk SPFs; composite
                       severity-weighted index; 4,000 ft grid (training crashes notified by the cutoff,
                       as for the primary rankings); Vision Zero deaths (descriptive).
  Uncertainty   rankings fixed (models not refit); 1,000 bootstrap resamples of H3 resolution-7
                blocks; percentile 95% intervals; paired differences in percentage points. Intervals
                are conditional on the fixed rankings and omit model-estimation and input uncertainty.
  Ties          sites tied at the budget boundary are included fractionally (expected capture under
                random tie-breaking), so results do not depend on an arbitrary order.
Robustness: junction radius 50/100/150 ft; current-input sensitivity (2024-25 Divvy, current
facilities), labelled as such; alternative pre-cutoff facility snapshot (City layer valid from
2022-12-15 as downloaded in 2026).

Approximations that remain: the OSM network geometry, transit stops and points of interest are
December 2026 extracts, and the release date of the IDOT 2023 AADT layer is unverified; none is
reconstructed to the cutoff.
"""
from __future__ import annotations

import importlib
import json
import platform
import sys
import warnings
import zipfile

import geopandas as gpd
import igraph as ig
import matplotlib
import numpy as np
import pandas as pd
import statsmodels

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import (ARTERIAL_PENALTY, CRS, CRS_WGS84, FACILITY_COST, FACILITY_RANK, GPKG, HIGHWAY_COST, INTERIM,
                    OUTPUTS, PROCESSED, RAW, log)

warnings.filterwarnings("ignore")
freq = importlib.import_module("08_frequency_model")
sens = importlib.import_module("13_sensitivity")
OUT = OUTPUTS / "step5"
OUT.mkdir(exist_ok=True)
CUTOFF = pd.Timestamp("2023-12-31 23:59:59")
TRAIN, TEST = list(range(2018, 2024)), [2024, 2025]
HIST_YEARS = [2023]
BUDGETS = (0.01, 0.05)
CURVE = [0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20]
N_BOOT, SEED = 1000, 42
PRIMARY = ["count", "spf_nodiv", "eb_nodiv", "spf_div", "eb_div"]
SECONDARY = ["composite_div", "grid4000"]
CONTRASTS = [("eb_div", "eb_nodiv", "primary: Divvy added to EB"),
             ("spf_div", "spf_nodiv", "Divvy added to SPF"),
             ("eb_nodiv", "count", "EB without Divvy vs counts"),
             ("eb_div", "count", "EB with Divvy vs counts"),
             ("eb_div", "spf_div", "shrinkage (EB vs SPF, with Divvy)"),
             ("composite_div", "eb_div", "severity weighting"),
             ("eb_div", "grid4000", "EB with Divvy vs 4,000 ft grid")]
VARS_DIVVY = ["log_divvy", "no_divvy"]


# ----------------------------------------------------------------------------- 1. historical exposure
def facility_hist(edges: pd.DataFrame, snap: str) -> pd.Series:
    fac = edges[snap].where(edges.street == 1, edges.fac_current).fillna("none")
    off = edges.fac_osm.eq("off_street") & (fac.map(FACILITY_RANK).fillna(0) < FACILITY_RANK["off_street"])
    return fac.mask(off, "off_street")


def route_exposure(years: list, snap: str) -> pd.DataFrame:
    frames = []
    for y in years:
        for m in range(1, 13):
            p = RAW / "divvy" / f"{y}{m:02d}-divvy-tripdata.zip"
            with zipfile.ZipFile(p) as z:
                name = next(n for n in z.namelist() if n.endswith(".csv") and not n.startswith("__MACOSX"))
                frames.append(pd.read_csv(z.open(name), usecols=["started_at", "ended_at", "start_station_id",
                                                                  "end_station_id", "start_lat", "start_lng",
                                                                  "end_lat", "end_lng"],
                                          dtype={"start_station_id": str, "end_station_id": str}))
    t = pd.concat(frames, ignore_index=True)
    n_all = len(t)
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
    st = gpd.sjoin_nearest(st, nodes[["node_id", "geometry"]], max_distance=500, how="inner")
    st = st[~st.index.duplicated()]
    t["o"], t["d"] = t.start_station_id.map(st.node_id), t.end_station_id.map(st.node_id)
    n_station = len(t)
    t = t.dropna(subset=["o", "d"])
    od = t[t.o != t.d].groupby(["o", "d"]).size().rename("n").reset_index()
    fac = facility_hist(edges, snap)
    cost = edges.length_ft * fac.map(FACILITY_COST).fillna(1.0)
    cost = cost * np.where((edges.arterial == 1) & (fac == "none"), ARTERIAL_PENALTY, 1.0)
    cost = cost * edges.highway.map(HIGHWAY_COST).fillna(1.0)
    vid = {nid: i for i, nid in enumerate(nodes.node_id)}
    g = ig.Graph(n=len(vid), edges=list(zip(edges.u.map(vid), edges.v.map(vid))), directed=False)
    g.es["w"] = cost.clip(lower=1).values
    load = np.zeros(len(edges))
    od["ov"], od["dv"] = od.o.map(vid), od.d.map(vid)
    unrouted = 0
    for ov, grp in od.groupby("ov"):
        paths = g.get_shortest_paths(int(ov), to=grp.dv.astype(int).tolist(), weights="w", output="epath")
        for path, c in zip(paths, grp.n.values):
            if path:
                load[path] += c
            else:
                unrouted += c
    out = pd.DataFrame({"edge_id": edges.edge_id.values, "trips_yr": load / len(years)})
    meta = {"years": years, "facility_snapshot": snap, "trips_all": int(n_all), "trips_station_1_180": int(n_station),
            "trips_snapped": int(len(t)), "round_trips_not_routed": int((t.o == t.d).sum()),
            "trips_routed": int(od.n.sum() - unrouted), "trips_unrouted": int(unrouted), "stations": int(len(st)),
            "bike_miles_yr": float((load / len(years) * edges.length_ft.values).sum() / 5280),
            "share_edges_with_trips": float((load > 0).mean())}
    log(f"   exposure {years} / {snap}: {meta['trips_routed']:,} trips routed, {meta['stations']} stations, "
        f"{meta['bike_miles_yr']:,.0f} bike-mi/yr")
    return out, meta, fac.set_axis(edges.edge_id.values)


# ----------------------------------------------------------------------------- 2. site tables
def sites(site: str, cr: pd.DataFrame, expo: pd.Series, fac_edge: pd.Series):
    gdf, X, _ = (freq.load_segments if site == "segments" else freq.load_intersections)(cr)
    if site == "segments":
        trips = gdf.edge_id.map(expo).fillna(0).values
        gdf["fac_model"] = gdf.edge_id.map(fac_edge).fillna("none").values
        fac = pd.get_dummies(gdf.fac_model, prefix="fac", dtype=float).drop(columns="fac_none")
        X = pd.concat([X.drop(columns=[c for c in X if c.startswith("fac_")]), fac], axis=1)
    else:
        e = gpd.read_file(INTERIM / "network.gpkg", layer="edges", ignore_geometry=True)[["edge_id", "u", "v", "street"]]
        e["trips"], e["rank"] = e.edge_id.map(expo).fillna(0), e.edge_id.map(fac_edge).map(FACILITY_RANK).fillna(0)
        legs = pd.concat([e[["u", "trips", "rank", "street"]].rename(columns={"u": "node_id"}),
                          e[["v", "trips", "rank", "street"]].rename(columns={"v": "node_id"})])
        trips = gdf.node_id.map(legs.groupby("node_id").trips.sum().div(2)).fillna(0).values
        X["max_fac_rank"] = gdf.node_id.map(legs[legs.street == 1].groupby("node_id")["rank"].max()).fillna(0).values
    X["log_divvy"], X["no_divvy"] = np.log1p(trips), (trips == 0).astype(float)
    gdf["trips_model"] = trips
    return gdf, X


def counts(gdf, site, cr) -> None:
    key = "edge_id" if site == "segments" else "node_id"
    c = cr[cr.location_type == ("segment" if site == "segments" else "intersection")]
    tr = c[c.year.isin(TRAIN) & (c.notified <= CUTOFF)]
    te = c[c.year.isin(TEST)]
    for tag, d in (("tr", tr), ("te", te)):
        g = d.groupby(key).agg(y=("crash_record_id", "size"), ka=("y_ka", "sum"))
        gdf[f"y_{tag}"] = gdf[key].map(g.y).fillna(0).values
        gdf[f"ka_{tag}"] = gdf[key].map(g.ka).fillna(0).values


# ----------------------------------------------------------------------------- 3. scores
def fit_scores(site, gdf, X, with_secondary=True) -> tuple[pd.DataFrame, dict]:
    yrs = len(TRAIN)
    off = gdf.log_len_mi.values + np.log(yrs)
    y = gdf.y_tr.values
    res = {}
    S = pd.DataFrame(index=gdf.index)
    for tag, cols in (("div", list(X.columns)), ("nodiv", [c for c in X.columns if c not in VARS_DIVVY])):
        r = freq.fit_nb(X[cols], y, off)
        mu = freq.predict_nb(r, X[cols], off)
        a = float(r.params.iloc[-1])
        S[f"spf_{tag}"], S[f"eb_{tag}"] = mu / yrs, freq.eb(y, mu, a) / yrs
        ci = r.conf_int()
        res[tag] = {"alpha": a, "llf": float(r.llf), "aic": float(r.aic), "converged": bool(r.mle_retvals.get("converged")),
                    "irr": {k: [float(np.exp(r.params[k])), float(np.exp(ci.loc[k, 0])), float(np.exp(ci.loc[k, 1]))]
                            for k in r.params.index if k not in ("const", "alpha")}}
    S["count"] = y.astype(float)
    if with_secondary:
        # attribute-based KA share (beta-binomial EB), as in Step 4, on the Divvy model's covariates
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        n, ka = y.astype(int), gdf.ka_tr.values.astype(int)
        rows = np.repeat(np.arange(len(gdf)), n)
        yk = np.concatenate([np.r_[np.ones(k), np.zeros(m - k)] for k, m in zip(ka, n) if m > 0])
        sc = StandardScaler().fit(X.values[rows])
        lr = LogisticRegression(C=0.5, max_iter=2000).fit(sc.transform(X.values[rows]), yk)
        p = lr.predict_proba(sc.transform(X.values))[:, 1]
        st4 = importlib.import_module("15_composite_risk")
        k = st4.beta_binomial_k(ka, n, p)
        S["composite_div"] = S.eb_div * (ka + k * p) / (n + k)
        res["ka_prior_strength_k"] = k
        S["grid4000"] = gdf.grid4000_count.values
    if site == "segments":
        mi = gdf.length_ft.values / 5280
        for c in S.columns:
            if c != "grid4000":
                S[c] = S[c] / mi
    return S, res


def inclusion(score: np.ndarray, units: np.ndarray, share: float) -> tuple[np.ndarray, dict]:
    """Fractional inclusion weights for a budget of `share` of total units (sites or miles)."""
    s = np.round(score.astype(float), 12)
    order = np.argsort(-s, kind="stable")
    budget = share * units.sum()
    w = np.zeros(len(s))
    u_sorted, s_sorted = units[order], s[order]
    # group boundaries of equal scores
    starts = np.r_[0, np.flatnonzero(np.diff(s_sorted) != 0) + 1]
    ends = np.r_[starts[1:], len(s_sorted)]
    used = 0.0
    tie = {"tied_sites_at_boundary": 0, "boundary_fraction": 1.0}
    for a, b in zip(starts, ends):
        gu = u_sorted[a:b].sum()
        if used + gu <= budget + 1e-9:
            w[order[a:b]] = 1.0
            used += gu
        else:
            f = max(budget - used, 0) / gu
            w[order[a:b]] = f
            tie = {"tied_sites_at_boundary": int(b - a), "boundary_fraction": float(f),
                   "boundary_units": float(gu)}
            break
    return w, tie


def evaluate(site, gdf, S, rankings, label, n_boot=N_BOOT):
    units = gdf.length_ft.values / 5280 if site == "segments" else np.ones(len(gdf))
    blocks = gdf.block.values
    ub, inv = np.unique(blocks, return_inverse=True)
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(ub), size=(n_boot, len(ub)))
    mult = np.stack([np.bincount(d, minlength=len(ub)) for d in draws])  # block multiplicities
    rows, ties = [], []
    for share in BUDGETS:
        W = {}
        for r in rankings:
            W[r], t = inclusion(S[r].values, units, share)
            ties.append({"site": site, "design": label, "budget": share, "ranking": r, **t,
                         "sites_selected": float(W[r].sum())})
        for target in ("y_te", "ka_te"):
            y = gdf[target].values
            tot_b = np.bincount(inv, weights=y, minlength=len(ub))
            cap_b = {r: np.bincount(inv, weights=W[r] * y, minlength=len(ub)) for r in rankings}
            den = mult @ tot_b
            boot = {r: (mult @ cap_b[r]) / den for r in rankings}
            point = {r: cap_b[r].sum() / tot_b.sum() for r in rankings}
            zero = gdf.y_tr.values == 0
            for r in rankings:
                lo, hi = np.percentile(boot[r], [2.5, 97.5])
                rows.append({"site": site, "design": label, "endpoint": "all" if target == "y_te" else "KA",
                             "budget": share, "ranking": r, "capture": point[r], "lo": lo, "hi": hi,
                             "test_events": float(y.sum()), "captured_events": float((W[r] * y).sum()),
                             "zero_prior_events": float(y[zero].sum()),
                             "zero_prior_captured": float((W[r] * y)[zero].sum()),
                             "sites_or_miles_in_budget": float((W[r] * units).sum())})
            for a, b, name in CONTRASTS:
                if a in rankings and b in rankings:
                    d = boot[a] - boot[b]
                    lo, hi = np.percentile(d, [2.5, 97.5])
                    rows.append({"site": site, "design": label, "endpoint": "all" if target == "y_te" else "KA",
                                 "budget": share, "ranking": f"{a} - {b}", "contrast": name,
                                 "capture": point[a] - point[b], "lo": lo, "hi": hi,
                                 "test_events": float(y.sum()), "p_boot_le0": float((d <= 0).mean())})
    return pd.DataFrame(rows), pd.DataFrame(ties)


def curves(site, gdf, S, rankings, label) -> pd.DataFrame:
    units = gdf.length_ft.values / 5280 if site == "segments" else np.ones(len(gdf))
    rows = []
    for share in CURVE:
        for r in rankings:
            w, _ = inclusion(S[r].values, units, share)
            for target in ("y_te", "ka_te"):
                y = gdf[target].values
                rows.append({"site": site, "design": label, "budget": share, "ranking": r,
                             "endpoint": "all" if target == "y_te" else "KA", "capture": (w * y).sum() / y.sum()})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- 4. audits
def coverage(gdf_seg, expo_hist, expo_cur) -> pd.DataFrame:
    s = gdf_seg.copy()
    s["e_hist"], s["e_cur"] = s.edge_id.map(expo_hist).fillna(0), s.edge_id.map(expo_cur).fillna(0)
    c = s.geometry.representative_point()
    loop = gpd.GeoSeries(gpd.points_from_xy([-87.6278], [41.8819]), crs=CRS_WGS84).to_crs(CRS).iloc[0]
    dx, dy = (c.x - loop.x) / 5280, (c.y - loop.y) / 5280
    s["sector"] = np.select([np.hypot(dx, dy) <= 2, dy > 2, dy < -2], ["Central (within 2 mi of Loop)",
                            "North (> 2 mi north)", "South (> 2 mi south)"], "West (within 2 mi N-S, > 2 mi west)")
    s["mi"] = s.length_ft / 5280
    rows = []
    for by in ("cls", "sector"):
        for k, d in s.groupby(by):
            rows.append({"by": by, "group": k, "miles": d.mi.sum(), "segments": len(d),
                         "share_miles_hist_gt0": d.mi[d.e_hist > 0].sum() / d.mi.sum(),
                         "share_miles_cur_gt0": d.mi[d.e_cur > 0].sum() / d.mi.sum(),
                         "bike_mi_yr_hist": (d.e_hist * d.mi).sum(), "bike_mi_yr_cur": (d.e_cur * d.mi).sum(),
                         "crashes_2018_23": d.y_tr.sum(), "crashes_2024_25": d.y_te.sum()})
    both = (s.e_hist > 0) | (s.e_cur > 0)
    rho = s.e_hist[both].rank().corr(s.e_cur[both].rank())
    return pd.DataFrame(rows), float(rho)


def old_table_audit() -> dict:
    """Why raw count and raw KA count gave identical segment rows in the Step 4 table."""
    seg = pd.read_parquet(PROCESSED / "risk_index_segments.parquet")
    mi = seg.length_ft.values / 5280
    rng = np.random.default_rng(SEED)
    tiny = rng.random(len(seg)) * 1e-9
    sa = (seg.y_tr.values + tiny) / mi
    sk = (seg.ka_tr.values + seg.y_tr.values * 1e-3 + tiny) / mi
    L = seg.length_ft.values

    def top(s):
        o = np.argsort(-s, kind="stable")
        m = np.zeros(len(s), bool)
        m[o[np.cumsum(L[o]) <= 0.05 * L.sum()]] = True
        return m
    ta, tk = top(sa), top(sk)
    pos = seg.y_tr.values > 0
    return {"segments_with_prior_crash": int(pos.sum()),
            "miles_with_prior_crash": float(mi[pos].sum()), "budget_miles_5pct": float(0.05 * mi.sum()),
            "top5_count_all_sites": int(ta.sum()), "top5_count_ka_sites": int(tk.sum()),
            "jaccard_count_all_vs_count_ka": float((ta & tk).sum() / (ta | tk).sum()),
            "test_crashes_identical": bool(seg.y_te.values[ta].sum() == seg.y_te.values[tk].sum()),
            "share_of_budget_filled_by_crash_sites_count_all": float(mi[ta & pos].sum() / (0.05 * mi.sum()))}


def vz_descriptive(tabs, S) -> pd.DataFrame:
    vz = gpd.read_file(GPKG, layer="vz_cyclist_fatalities")
    vz = vz[pd.to_datetime(vz.crash_date) >= "2024-01-01"]
    rows = []
    for r in PRIMARY:
        hit = 0.0
        for site, key in (("intersections", "node_id"), ("segments", "edge_id")):
            g = tabs[site]
            units = g.length_ft.values / 5280 if site == "segments" else np.ones(len(g))
            w, _ = inclusion(S[site][r].values, units, 0.05)
            wid = pd.Series(w, index=g[key].values)
            hit += vz[key].map(wid).fillna(0).sum()
        rows.append({"ranking": r, "deaths_since_2024": int(len(vz)), "expected_in_top5": hit})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- main
def main() -> None:
    cr = pd.read_parquet(PROCESSED / "crash_level.parquet")
    raw = pd.read_parquet(RAW / "crashes.parquet", columns=["crash_record_id", "date_police_notified"])
    cr["notified"] = cr.crash_record_id.map(raw.set_index("crash_record_id").date_police_notified.pipe(pd.to_datetime))
    flow = {"crash_records_2018_2025": int(len(raw)), "geocoded": int(len(cr)),
            "assigned_junction": int((cr.location_type == "intersection").sum()),
            "assigned_segment": int((cr.location_type == "segment").sum()),
            "unmatched": int((cr.location_type == "unmatched").sum()),
            "known_severity": int(cr.y_ka.notna().sum()), "ka_known": int(cr.y_ka.sum()),
            "train_notified_after_cutoff_excluded": int((cr.year.isin(TRAIN) & (cr.notified > CUTOFF)).sum())}
    log(f"crash flow: {flow}")

    meta = {"python": sys.version.split()[0], "platform": platform.platform(), "numpy": np.__version__,
            "pandas": pd.__version__, "statsmodels": statsmodels.__version__, "igraph": ig.__version__,
            "geopandas": gpd.__version__, "seed": SEED, "n_boot": N_BOOT, "cutoff": str(CUTOFF.date()), "flow": flow}

    log("1. historical exposure (2023 trips, pre-cutoff facility snapshot)")
    eh, meta["exposure_hist"], fac_hist = route_exposure(HIST_YEARS, "fac_2022")
    eh.to_parquet(INTERIM / "divvy_edge_exposure_hist2023.parquet", index=False)
    expo_hist = eh.set_index("edge_id").trips_yr
    edges = gpd.read_file(INTERIM / "network.gpkg", layer="edges", ignore_geometry=True)
    expo_cur = pd.read_parquet(INTERIM / "divvy_edge_exposure.parquet").set_index("edge_id").divvy_trips_yr
    fac_cur = edges.set_index("edge_id").fac_current.fillna("none")
    fac_alt = facility_hist(edges, "fac_2023plus").set_axis(edges.edge_id.values)

    allres, allties, allcurves, models = [], [], [], {}
    tabs, Sh = {}, {}
    for site in ("intersections", "segments"):
        log(f"===== {site}")
        designs = {"historical": (expo_hist, fac_hist), "current_inputs": (expo_cur, fac_cur),
                   "historical_alt_facility": (expo_hist, fac_alt)}
        for label, (ex, fc) in designs.items():
            gdf, X = sites(site, cr, ex, fc)
            counts(gdf, site, cr)
            st4 = importlib.import_module("15_composite_risk")
            g2, _ = st4.site_tables(site, cr, notified_cutoff=CUTOFF)  # 4,000 ft grid count, same notification rule
            gdf["grid4000_count"] = g2.grid4000_count.values
            S, m = fit_scores(site, gdf, X, with_secondary=(label == "historical"))
            models[f"{site}:{label}"] = m
            rk = PRIMARY + (SECONDARY if label == "historical" else [])
            r, t = evaluate(site, gdf, S, rk, label, n_boot=N_BOOT if label == "historical" else 500)
            allres.append(r), allties.append(t)
            if label == "historical":
                allcurves.append(curves(site, gdf, S, ["count", "eb_nodiv", "eb_div"], label))
                tabs[site], Sh[site] = gdf, S
                prim = r[(r.ranking == "eb_div - eb_nodiv") & (r.budget == 0.05)]
                for _, p in prim.iterrows():
                    log(f"   PRIMARY {p.endpoint}: {p.capture * 100:+.1f} pts [{p.lo * 100:+.1f}, {p.hi * 100:+.1f}]")
                # list overlap Divvy vs no-Divvy at 5%
                units = gdf.length_ft.values / 5280 if site == "segments" else np.ones(len(gdf))
                a = inclusion(S.eb_div.values, units, 0.05)[0] > 0
                b = inclusion(S.eb_nodiv.values, units, 0.05)[0] > 0
                models[f"{site}:{label}"]["jaccard_top5_div_vs_nodiv"] = float((a & b).sum() / (a | b).sum())
                models[f"{site}:{label}"]["n_sites"] = int(len(gdf))
                models[f"{site}:{label}"]["miles"] = float(units.sum()) if site == "segments" else None
                models[f"{site}:{label}"]["share_sites_zero_prior"] = float((gdf.y_tr == 0).mean())
                models[f"{site}:{label}"]["share_sites_zero_exposure"] = float((gdf.trips_model == 0).mean())
                for tag in ("tr", "te"):
                    models[f"{site}:{label}"][f"events_{tag}"] = [float(gdf[f"y_{tag}"].sum()), float(gdf[f"ka_{tag}"].sum())]

    log("radius sensitivity")
    rad_rows = []
    for radius in (50, 75, 100, 150):
        crr = sens.assign_locations(radius)
        crr = crr.merge(cr[["crash_record_id", "notified"]], on="crash_record_id", how="left")
        for site in ("intersections", "segments"):
            gdf, X = sites(site, crr, expo_hist, fac_hist)
            counts(gdf, site, crr)
            S, _ = fit_scores(site, gdf, X, with_secondary=False)
            units = gdf.length_ft.values / 5280 if site == "segments" else np.ones(len(gdf))
            base = tabs[site]
            for r in ("count", "eb_nodiv", "eb_div"):
                w, _ = inclusion(S[r].values, units, 0.05)
                key = "edge_id" if site == "segments" else "node_id"
                wb = inclusion(Sh[site][r].values, units, 0.05)[0]
                jac = ((w > 0) & (wb > 0)).sum() / ((w > 0) | (wb > 0)).sum()
                rad_rows.append({"radius_ft": radius, "site": site, "ranking": r,
                                 "test_events": float(gdf.y_te.sum()),
                                 "capture_all_5pct": float((w * gdf.y_te.values).sum() / gdf.y_te.sum()),
                                 "capture_ka_5pct": float((w * gdf.ka_te.values).sum() / gdf.ka_te.sum()),
                                 "jaccard_top5_vs_75ft": float(jac)})
            log(f"   {radius} ft {site}: " + "  ".join(f"{d['ranking']} {d['capture_all_5pct']:.3f}"
                                                        for d in rad_rows[-3:]))

    cov, rho = coverage(tabs["segments"], expo_hist, expo_cur)
    meta["spearman_hist_vs_current_exposure_segments"] = rho
    # both audits need Step 4 layers; the dated-network rerun (script 23) does not rebuild them
    meta["old_table_audit"] = old_table_audit() if (PROCESSED / "risk_index_segments.parquet").exists() else None
    meta["models"] = models
    res = pd.concat(allres)
    res.to_csv(OUT / "validation_historical.csv", index=False)
    pd.concat(allties).to_csv(OUT / "tie_audit.csv", index=False)
    cur = pd.concat(allcurves)
    cur.to_csv(OUT / "capture_curves.csv", index=False)
    pd.DataFrame(rad_rows).to_csv(OUT / "radius_sensitivity.csv", index=False)
    cov.to_csv(OUT / "exposure_coverage.csv", index=False)
    if "vz_cyclist_fatalities" in gpd.list_layers(GPKG).name.values:
        vz_descriptive(tabs, Sh).to_csv(OUT / "vision_zero_descriptive.csv", index=False)
    (OUT / "step5_meta.json").write_text(json.dumps(meta, indent=2, default=float))
    for site in ("intersections", "segments"):
        key = "edge_id" if site == "segments" else "node_id"
        g = tabs[site]
        out = pd.DataFrame({key: g[key].values, "y_tr": g.y_tr.values, "ka_tr": g.ka_tr.values, "y_te": g.y_te.values,
                            "ka_te": g.ka_te.values, "trips_2023": g.trips_model.values, **{c: Sh[site][c].values for c in Sh[site]}})
        out.to_parquet(PROCESSED / f"step5_scores_{site}.parquet", index=False)
    log("done")


if __name__ == "__main__":
    main()
