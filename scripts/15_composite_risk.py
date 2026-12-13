"""Step 4 - Composite severe-crash risk index and its out-of-time validation.

Index (per site and year):  expected KA crashes = EB crash frequency x EB share of crashes that are KA
  frequency  NB (design + exposure) fitted on 2018-2023 all bicycle crashes, Empirical-Bayes combined
             with the site's own count (HSM method)
  severity   site KA share shrunk toward a site-attribute prior (logistic model on the same site
             variables) with a beta-binomial prior whose strength k is estimated by marginal likelihood

Validation: everything fitted on 2018-2023 only; rankings scored on 2024-2025 crashes (KA and all).
Rankings compared (top 1% / 5% of sites):
  count_all      raw crash count 2018-23 (the logic of count hotspot maps)
  count_ka       raw KA count 2018-23
  grid4000       crash count of the site's 4,000 ft grid cell (the term paper's unit), ties by site count
  nb_mu          design + exposure prediction only
  eb_freq        EB crash frequency
  eb_ka_direct   EB on KA counts with its own NB model
  composite      EB frequency x EB KA share
95% intervals: bootstrap over H3 r7 blocks (spatially clustered resampling).
External check: City of Chicago Vision Zero cyclist fatalities (gzaz-isa6) dated 2024 onward - an
independently curated list the models never saw - snapped to the nearest site.

GIS outputs: GeoPackage layers risk_index_segments, risk_index_intersections, vz_cyclist_fatalities.
"""
from __future__ import annotations

import importlib
import json
import warnings

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import betaln
from scipy.stats import beta as beta_dist
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from config import CRS, GPKG, INTERSECTION_RADIUS_FT, OUTPUTS, PROCESSED, SEGMENT_MAX_SNAP_FT, log, socrata_csv

warnings.filterwarnings("ignore")
freq = importlib.import_module("08_frequency_model")
OUT = OUTPUTS / "step4"
MAPS = OUT / "maps"
MAPS.mkdir(parents=True, exist_ok=True)
TRAIN = list(range(2018, 2024))
TEST = [2024, 2025]
SHARES = (0.01, 0.05)
N_BOOT = 500
SEED = 42
RANKINGS = ["count_all", "count_ka", "grid4000", "nb_mu", "eb_freq", "eb_ka_direct", "composite"]


def beta_binomial_k(ka: np.ndarray, n: np.ndarray, p: np.ndarray) -> float:
    """Prior strength k of Beta(k p, k (1-p)) maximising the beta-binomial marginal likelihood."""
    m = n > 0
    ka, n, p = ka[m], n[m], np.clip(p[m], 1e-4, 1 - 1e-4)

    def nll(logk):
        k = np.exp(logk)
        a, b = k * p, k * (1 - p)
        return -np.sum(betaln(ka + a, n - ka + b) - betaln(a, b))

    logk = minimize_scalar(nll, bounds=(-3, 14), method="bounded").x
    # likelihood-ratio check against k -> infinity (no extra-binomial variation between sites)
    lr = 2 * (nll(14.0) - nll(logk))
    log(f"   beta-binomial: log k = {logk:.2f}; LR vs no site heterogeneity = {lr:.2f}")
    return float(np.exp(logk))


def site_tables(site: str, cr: pd.DataFrame, notified_cutoff: pd.Timestamp | None = None) -> tuple[gpd.GeoDataFrame, pd.DataFrame]:
    """Site tables for Step 4. With notified_cutoff (used by script 17), the 4,000 ft grid count keeps only
    training crashes notified to police by the cutoff, as the primary rankings do; without it (Step 4's own
    exploratory run) the count is unchanged."""
    key = "edge_id" if site == "segments" else "node_id"
    loc = "segment" if site == "segments" else "intersection"
    gdf, X, _ = (freq.load_segments if site == "segments" else freq.load_intersections)(cr)
    c = cr[cr.location_type == loc]
    for tag, yrs in (("tr", TRAIN), ("te", TEST)):
        cc = freq.crash_counts(c, key, yrs).reindex(gdf[key].values).fillna(0)
        gdf[f"y_{tag}"], gdf[f"ka_{tag}"] = cc.y.values, cc.y_ka.values
    # term-paper unit: the 4,000 ft cell of the site, scored by its training-period crash count
    pts = gpd.GeoDataFrame(geometry=gdf.geometry.representative_point(), crs=gdf.crs)
    grid = gpd.read_file(GPKG, layer="grid_4000ft")[["cell_id", "geometry"]]
    cell = gpd.sjoin(pts, grid, predicate="within", how="left")
    gdf["grid4000"] = cell[~cell.index.duplicated()].cell_id.values
    tr = cr[cr.year.isin(TRAIN)]
    if notified_cutoff is not None:
        tr = tr[tr.notified <= notified_cutoff]
    cell_count = tr.groupby("grid_4000ft").size()
    gdf["grid4000_count"] = gdf.grid4000.map(cell_count).fillna(0).values
    return gdf, X


def scores(site: str, gdf: gpd.GeoDataFrame, X: pd.DataFrame) -> pd.DataFrame:
    yrs = len(TRAIN)
    offset = gdf.log_len_mi.values + np.log(yrs)
    res = freq.fit_nb(X, gdf.y_tr.values, offset)
    mu = freq.predict_nb(res, X, offset)
    alpha = float(res.params.iloc[-1])
    eb_freq = freq.eb(gdf.y_tr.values, mu, alpha) / yrs

    # severity: logistic prior from site attributes, trained on training-period crashes (one row per crash)
    n, ka = gdf.y_tr.values.astype(int), gdf.ka_tr.values.astype(int)
    rows = np.repeat(np.arange(len(gdf)), n)
    yk = np.concatenate([np.r_[np.ones(k), np.zeros(m - k)] for k, m in zip(ka, n) if m > 0])
    sc = StandardScaler().fit(X.values[rows])
    lr = LogisticRegression(C=0.5, max_iter=2000).fit(sc.transform(X.values[rows]), yk)
    p_prior = lr.predict_proba(sc.transform(X.values))[:, 1]
    k = beta_binomial_k(ka, n, p_prior)
    p_site = (ka + k * p_prior) / (n + k)

    # direct EB on KA counts
    res_ka = freq.fit_nb(X, ka.astype(float), offset)
    mu_ka = freq.predict_nb(res_ka, X, offset)
    eb_ka = freq.eb(ka.astype(float), mu_ka, float(res_ka.params.iloc[-1])) / yrs

    rng = np.random.default_rng(SEED)
    tiny = rng.random(len(gdf)) * 1e-9  # random tie-breaking for the raw counts
    out = pd.DataFrame({
        "count_all": gdf.y_tr.values + tiny,
        "count_ka": ka + gdf.y_tr.values * 1e-3 + tiny,
        "grid4000": gdf.grid4000_count.values + gdf.y_tr.values * 1e-4 + tiny,
        "nb_mu": mu / yrs,
        "eb_freq": eb_freq,
        "eb_ka_direct": eb_ka,
        "composite": eb_freq * p_site,
    })
    if site == "segments":  # per-mile scores (the grid score is a cell property and stays as is)
        mi = gdf.length_ft.values / 5280
        for r in ("count_all", "count_ka", "nb_mu", "eb_freq", "eb_ka_direct", "composite"):
            out[r] = out[r] / mi
    meta = {"nb_alpha": alpha, "ka_prior_strength_k": k, "ka_share_train": float(ka.sum() / n.sum()),
            "ka_prior_range_p5_p95": [float(np.percentile(p_prior, 5)), float(np.percentile(p_prior, 95))],
            "ka_nb_alpha": float(res_ka.params.iloc[-1])}
    log(f"   NB alpha {alpha:.2f}; KA prior strength k = {k:.1f} crashes "
        f"(prior KA share 5-95%: {meta['ka_prior_range_p5_p95'][0]:.3f}-{meta['ka_prior_range_p5_p95'][1]:.3f})")
    gdf["p_ka_prior"], gdf["p_ka_site"], gdf["eb_freq_yr"] = p_prior, p_site, eb_freq
    gdf["mu_nb_yr"], gdf["eb_ka_direct_yr"], gdf["composite_ka_yr"] = mu / yrs, eb_ka, eb_freq * p_site
    return out, meta


def top_mask(gdf: pd.DataFrame, score: np.ndarray, share: float) -> np.ndarray:
    """Intersections: top share of sites. Segments: walk down the (per-mile) ranking until the share of
    network miles is used - the HSM way to compare segments of unequal length."""
    order = np.argsort(-score, kind="stable")
    m = np.zeros(len(gdf), bool)
    if "length_ft" in gdf:
        L = gdf.length_ft.values
        m[order[np.cumsum(L[order]) <= share * L.sum()]] = True
    else:
        m[order[: int(round(share * len(gdf)))]] = True
    return m


def capture_table(site: str, gdf: gpd.GeoDataFrame, S: pd.DataFrame) -> pd.DataFrame:
    blocks = gdf.block.values
    ub = np.unique(blocks)
    bidx = {b: np.where(blocks == b)[0] for b in ub}
    rng = np.random.default_rng(SEED)
    rows = []
    for target in ("ka_te", "y_te"):
        y = gdf[target].values
        for share in SHARES:
            top = {r: top_mask(gdf, S[r].values, share) for r in RANKINGS}
            point = {r: y[top[r]].sum() / y.sum() for r in RANKINGS}
            boot = {r: [] for r in RANKINGS}
            diff = {r: [] for r in RANKINGS}
            for _ in range(N_BOOT):
                ii = np.concatenate([bidx[b] for b in rng.choice(ub, len(ub))])
                tot = y[ii].sum()
                vals = {r: y[ii][top[r][ii]].sum() / tot for r in RANKINGS}
                for r in RANKINGS:
                    boot[r].append(vals[r])
                    diff[r].append(vals["eb_freq"] - vals[r])
            for r in RANKINGS:
                lo, hi = np.percentile(boot[r], [2.5, 97.5])
                dlo, dhi = np.percentile(diff[r], [2.5, 97.5])
                rows.append({"site": site, "target": "KA" if target == "ka_te" else "all", "top_share": share,
                             "budget": "share of network miles" if "length_ft" in gdf else "share of sites",
                             "ranking": r, "capture": point[r], "lo": lo, "hi": hi,
                             "eb_freq_minus_this": point["eb_freq"] - point[r], "diff_lo": dlo, "diff_hi": dhi,
                             "test_crashes": int(y.sum()), "sites_in_top": int(top[r].sum())})
    t = pd.DataFrame(rows)
    for (tg, sh), d in t.groupby(["target", "top_share"]):
        log(f"   {site} {tg:3s} top {sh:.0%} ({int(d.test_crashes.iloc[0])} test crashes): " +
            "  ".join(f"{r} {c:.1%}" for r, c in zip(d.ranking, d.capture)))
    return t


def vz_fatalities() -> gpd.GeoDataFrame:
    df = socrata_csv("gzaz-isa6", where="victim='CYCLIST'")
    df = df.dropna(subset=["latitude", "longitude"])
    df["crash_date"] = pd.to_datetime(df.crash_date)
    g = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.longitude.astype(float), df.latitude.astype(float)),
                         crs="EPSG:4326").to_crs(CRS)
    return g[["person_id", "crash_date", "crash_location", "crash_circumstances", "geometry"]]


def vz_check(vz: gpd.GeoDataFrame, tabs: dict, S: dict) -> pd.DataFrame:
    vz = vz[vz.crash_date >= f"{TEST[0]}-01-01"].copy()
    inter, seg = tabs["intersections"], tabs["segments"]
    jn = gpd.sjoin_nearest(vz, inter[["node_id", "geometry"]], how="left", max_distance=INTERSECTION_RADIUS_FT)
    jn = jn[~jn.index.duplicated()]
    js = gpd.sjoin_nearest(vz, seg[["edge_id", "geometry"]], how="left", max_distance=SEGMENT_MAX_SNAP_FT)
    js = js[~js.index.duplicated()]
    vz["node_id"], vz["edge_id"] = jn.node_id.values, js.edge_id.values
    vz.loc[vz.node_id.notna(), "edge_id"] = np.nan
    rows = []
    for share in SHARES:
        for r in RANKINGS:
            hit = 0
            for site, key in (("intersections", "node_id"), ("segments", "edge_id")):
                t = tabs[site]
                top_ids = set(t[key].values[top_mask(t, S[site][r].values, share)])
                hit += vz[key].isin(top_ids).sum()
            n = int(vz.node_id.notna().sum() + vz.edge_id.notna().sum())
            lo, hi = (beta_dist.ppf(0.025, hit, n - hit + 1) if hit > 0 else 0.0,
                      beta_dist.ppf(0.975, hit + 1, n - hit) if hit < n else 1.0)
            rows.append({"top_share": share, "ranking": r, "fatalities_matched": n, "in_top": int(hit),
                         "share": hit / max(n, 1), "lo_exact": lo, "hi_exact": hi})
    t = pd.DataFrame(rows)
    log(f"   Vision Zero cyclist fatalities since {TEST[0]}: {len(vz)} ({t.fatalities_matched.iloc[0]} matched to a site)")
    for sh, d in t.groupby("top_share"):
        log(f"   top {sh:.0%} (sites / network miles): " + "  ".join(f"{r} {h}" for r, h in zip(d.ranking, d.in_top)))
    vz.to_file(GPKG, layer="vz_cyclist_fatalities", driver="GPKG")
    return t


def plot(cap: pd.DataFrame) -> None:
    labels = {"count_all": "raw count", "count_ka": "raw KA count", "grid4000": "4,000 ft grid (term paper)",
              "nb_mu": "design + exposure", "eb_freq": "EB frequency", "eb_ka_direct": "EB on KA",
              "composite": "composite (EB freq x EB KA share)"}
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for i, site in enumerate(("intersections", "segments")):
        for j, tg in enumerate(("KA", "all")):
            ax = axes[i, j]
            d = cap[(cap.site == site) & (cap.target == tg) & (cap.top_share.astype(str) == "0.05")].set_index("ranking").loc[RANKINGS]
            colors = ["#bbbbbb"] * 3 + ["#9ecae1", "#4292c6", "#4292c6", "#08519c"]
            ax.barh(range(len(d)), d.capture * 100, xerr=[(d.capture - d.lo) * 100, (d.hi - d.capture) * 100],
                    color=colors, capsize=2)
            ax.set_yticks(range(len(d)), [labels[r] for r in d.index] if j == 0 else [""] * len(d), fontsize=8)
            ax.set_title(f"{site}: share of 2024-25 {'KA' if tg == 'KA' else 'all'} crashes in top 5% of {'miles' if site == 'segments' else 'sites'}",
                         fontsize=9)
            ax.set_xlabel("% captured (95% block-bootstrap CI)")
    fig.tight_layout()
    fig.savefig(MAPS / "v1_out_of_time_capture.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def risk_map(tabs: dict) -> None:
    boundary = gpd.read_file(GPKG, layer="boundary")
    vz = gpd.read_file(GPKG, layer="vz_cyclist_fatalities")
    fig, ax = plt.subplots(figsize=(8, 11))
    boundary.boundary.plot(ax=ax, color="#555", lw=0.6)
    seg, inter = tabs["segments"], tabs["intersections"]
    seg.plot(ax=ax, color="#e5e5e5", lw=0.15)
    s5 = seg[seg.risk_top5]
    s5.plot(ax=ax, column="composite_ka_yr", cmap="OrRd", lw=1.0, vmin=0, vmax=s5.composite_ka_yr.quantile(0.95))
    i5 = inter[inter.risk_top5]
    i5.plot(ax=ax, column="composite_ka_yr", cmap="OrRd", markersize=4, vmin=0,
            vmax=i5.composite_ka_yr.quantile(0.95))
    vz.plot(ax=ax, marker="x", color="#000000", markersize=18, lw=1)
    ax.set_title("Composite severe-crash risk (expected KA crashes/yr, fitted 2018-23): top 5% of segments\n"
                 f"(per mile for segments); x = Vision Zero cyclist fatalities {TEST[0]} onward (not used in fitting)", fontsize=9)
    ax.set_axis_off()
    fig.savefig(MAPS / "r1_composite_risk_top5.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    cr = pd.read_parquet(PROCESSED / "crash_level.parquet")
    tabs, S, caps, meta = {}, {}, [], {}
    for site in ("intersections", "segments"):
        log(f"===== {site}")
        gdf, X = site_tables(site, cr)
        S[site], meta[site] = scores(site, gdf, X)
        caps.append(capture_table(site, gdf, S[site]))
        gdf["composite_ka_yr_per_mi"] = (gdf.composite_ka_yr / (gdf.length_ft / 5280)) if site == "segments" \
            else np.nan
        gdf["risk_rank"] = pd.Series(S[site]["composite"].values).rank(ascending=False, method="first").astype(int).values
        gdf["risk_top5"] = top_mask(gdf, S[site]["composite"].values, 0.05)
        gdf["risk_top1"] = top_mask(gdf, S[site]["composite"].values, 0.01)
        if site == "intersections":  # label each junction with the streets that meet there
            e = gpd.read_file(GPKG, layer="segments", ignore_geometry=True)[["u", "v", "name"]].dropna()
            ends = pd.concat([e[["u", "name"]].rename(columns={"u": "node_id"}),
                              e[["v", "name"]].rename(columns={"v": "node_id"})])
            nm = ends.groupby("node_id").name.agg(lambda x: " & ".join(list(dict.fromkeys(x))[:3]))
            gdf["name"] = gdf.node_id.map(nm)
        tabs[site] = gdf
        key = "edge_id" if site == "segments" else "node_id"
        keep = [key, "name"] if "name" in gdf else [key]
        keep += [c for c in ("cls", "fac_current", "length_ft", "legs", "signal") if c in gdf]
        keep += ["y_tr", "ka_tr", "y_te", "ka_te", "mu_nb_yr", "eb_freq_yr", "p_ka_prior", "p_ka_site",
                 "eb_ka_direct_yr", "composite_ka_yr", "composite_ka_yr_per_mi", "risk_rank", "risk_top5", "risk_top1", "geometry"]
        gdf[keep].to_file(GPKG, layer=f"risk_index_{site}", driver="GPKG")
        gdf[keep].drop(columns="geometry").to_parquet(PROCESSED / f"risk_index_{site}.parquet", index=False)
    # segment corridors: touching top-5%-of-miles segments on the same street, ranked by total expected KA
    seg = tabs["segments"]
    hot = seg[seg.risk_top5].reset_index(drop=True)  # segments layer already carries its end nodes u, v
    hot["street"] = hot["name"].fillna("unnamed").str.replace(" Bikeway", "", regex=False)
    e2 = pd.concat([hot[["u", "street"]].rename(columns={"u": "n"}).assign(i=hot.index),
                    hot[["v", "street"]].rename(columns={"v": "n"}).assign(i=hot.index)])
    pr = e2.merge(e2, on=["n", "street"])
    pr = pr[pr.i_x != pr.i_y]
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    A = coo_matrix((np.ones(len(pr)), (pr.i_x, pr.i_y)), shape=(len(hot), len(hot)))
    hot["corridor"] = connected_components(A, directed=False)[1]
    cor = hot.dissolve("corridor", aggfunc={"street": "first", "length_ft": "sum", "y_tr": "sum", "ka_tr": "sum",
                                            "y_te": "sum", "ka_te": "sum", "composite_ka_yr": "sum"}).reset_index()
    cor["length_mi"] = cor.length_ft / 5280
    cor = cor.sort_values("composite_ka_yr", ascending=False).reset_index(drop=True)
    cor["rank"] = np.arange(1, len(cor) + 1)
    cor.to_file(GPKG, layer="risk_corridors", driver="GPKG")
    log(f"   {len(cor):,} risk corridors from the top 5% of segment miles; top 10 hold "
        f"{cor.head(10).composite_ka_yr.sum() / seg.composite_ka_yr.sum():.1%} of expected segment KA "
        f"on {cor.head(10).length_mi.sum():.1f} mi")

    # field-audit priority list: top 25 intersections and top 25 corridors by the composite index
    pl = []
    for site, key in (("intersections", "node_id"),):
        t = tabs[site].sort_values("risk_rank").head(25)
        pl.append(pd.DataFrame({"site_type": site, "rank": t.risk_rank.values, "id": t[key].values,
                                "name": t["name"].values, "crashes_2018_23": t.y_tr.values.astype(int),
                                "ka_2018_23": t.ka_tr.values.astype(int),
                                "expected_ka_per_yr": t.composite_ka_yr.round(3).values,
                                "length_mi": (t.length_ft / 5280).round(2).values if "length_ft" in t else np.nan,
                                "crashes_2024_25": t.y_te.values.astype(int), "ka_2024_25": t.ka_te.values.astype(int)}))
    c = cor.head(25)
    pl.append(pd.DataFrame({"site_type": "segment corridor", "rank": c["rank"].values, "id": c.corridor.values,
                            "name": c.street.values, "crashes_2018_23": c.y_tr.values.astype(int),
                            "ka_2018_23": c.ka_tr.values.astype(int),
                            "expected_ka_per_yr": c.composite_ka_yr.round(3).values,
                            "length_mi": c.length_mi.round(2).values,
                            "crashes_2024_25": c.y_te.values.astype(int), "ka_2024_25": c.ka_te.values.astype(int)}))
    pd.concat(pl).to_csv(OUT / "priority_list_top25.csv", index=False)
    cap = pd.concat(caps)
    cap.round(4).to_csv(OUT / "validation_out_of_time.csv", index=False)
    log("===== Vision Zero fatalities")
    vzt = vz_check(vz_fatalities(), tabs, S)
    vzt.round(4).to_csv(OUT / "validation_vision_zero.csv", index=False)
    (OUT / "composite_meta.json").write_text(json.dumps(meta, indent=2))
    plot(cap)
    risk_map(tabs)
    log("done")


if __name__ == "__main__":
    main()
