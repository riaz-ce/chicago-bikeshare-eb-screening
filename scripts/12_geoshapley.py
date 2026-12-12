"""Step 3c - Do the effects on crash frequency vary across Chicago? (GeoShapley, Li 2024)

Model: XGBoost-Poisson frequency model (2023-25) with the site's coordinates added as a feature
group; distance to the Loop is dropped because the coordinates already encode it.
GeoShapley splits each prediction (log crash rate) exactly into
  primary_j        location-independent effect of feature j
  GEO              intrinsic location effect (what place adds beyond the features)
  GEO x feature_j  how the effect of feature j changes with location
The spatially varying coefficient (SVC) of j is the GWR-smoothed slope of primary_j + GEO x j on x_j.
Exact tree-path explainer (GeoShapleyTreeExplainer) on a random sample of sites.

Evidence that location matters at all: spatial-block CV deviance with vs without coordinates.
GIS outputs: geoshapley_<site> point layer (GEO effect, SVCs) + maps.
"""
from __future__ import annotations

import importlib
import json
import sys
import warnings

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from geoshapley import GeoShapleyTreeExplainer
from joblib import Parallel, delayed
from sklearn.metrics import mean_poisson_deviance
from sklearn.model_selection import GroupKFold

from config import GPKG, OUTPUTS, PROCESSED, log

warnings.filterwarnings("ignore")
freq = importlib.import_module("08_frequency_model")
OUT = OUTPUTS / "step3"
MAPS = OUT / "maps"
MAPS.mkdir(parents=True, exist_ok=True)
SEED = 42
N_EXPLAIN = 3000
BW_MIN = 100
SVC_FEATURES = ["log_divvy", "log_aadt", "log_pois", "bus_stops_250ft"]


def explain_chunk(model, X):
    r = GeoShapleyTreeExplainer(model).explain(X)
    return r.primary, r.geo, r.geo_intera, float(r.base_value)


def run(site: str) -> None:
    log(f"===== {site}")
    cr = pd.read_parquet(PROCESSED / "crash_level.parquet")
    key = "edge_id" if site == "segments" else "node_id"
    loc = "segment" if site == "segments" else "intersection"
    gdf, X, _ = (freq.load_segments if site == "segments" else freq.load_intersections)(cr)
    y = freq.crash_counts(cr[cr.location_type == loc], key, freq.YEARS).reindex(gdf[key].values).fillna(0).y.values
    offset = gdf.log_len_mi.values + np.log(len(freq.YEARS))
    pts = gdf.geometry.representative_point()
    Xn = X.drop(columns="dist_loop_mi")
    Xg = Xn.assign(x_ft=pts.x.values, y_ft=pts.y.values)  # coordinates must be the last two columns
    params = json.loads((OUTPUTS / "step2" / f"frequency_{site}_xgb_params.json").read_text())

    # Does location add predictive information beyond the features? (spatial-block CV)
    splits = list(GroupKFold(5).split(Xg, y, gdf.block.values))
    dev = {}
    for name, M in (("features_only", Xn), ("features+coordinates", Xg)):
        p = np.zeros(len(y))
        for tr, va in splits:
            m = freq.xgb_poisson(params).fit(M.iloc[tr], y[tr], base_margin=offset[tr])
            p[va] = m.predict(M.iloc[va], base_margin=offset[va])
        dev[name] = mean_poisson_deviance(y, np.clip(p, 1e-9, None))
    log(f"   spatial-CV deviance: features only {dev['features_only']:.4f}, "
        f"+ coordinates {dev['features+coordinates']:.4f}")

    model = freq.xgb_poisson(params).fit(Xg, y, base_margin=offset)
    idx = np.sort(np.random.default_rng(SEED).choice(len(Xg), size=min(N_EXPLAIN, len(Xg)), replace=False))
    Xs = Xg.iloc[idx]
    cache = OUT / f"geoshapley_{site}_values.npz"
    if cache.exists() and np.array_equal(np.load(cache)["idx"], idx):
        z = np.load(cache)
        primary, geo, inter = z["primary"], z["geo"], z["inter"]
        log(f"   GeoShapley values loaded from cache ({len(idx):,} sites)")
    else:
        log(f"   GeoShapley on {len(Xs):,} sites (exact tree-path explainer, 6 workers)")
        chunks = np.array_split(np.arange(len(Xs)), 24)
        parts = Parallel(n_jobs=6)(delayed(explain_chunk)(model, Xs.iloc[c]) for c in chunks)
        primary = np.vstack([p[0] for p in parts])
        geo = np.concatenate([p[1] for p in parts])
        inter = np.vstack([p[2] for p in parts])
        np.savez(cache, idx=idx, primary=primary, geo=geo, inter=inter)
    feats = list(Xn.columns)

    imp = pd.DataFrame({"primary": np.abs(primary).mean(0), "geo_interaction": np.abs(inter).mean(0)}, index=feats)
    imp.loc["GEO (intrinsic location)"] = [np.abs(geo).mean(), np.nan]
    imp["interaction_share"] = imp.geo_interaction / (imp.primary + imp.geo_interaction)
    imp = imp.sort_values("primary", ascending=False)
    imp.to_csv(OUT / f"geoshapley_{site}_importance.csv")
    log("   mean |effect| (log rate): GEO {:.3f}; top features: {}".format(
        np.abs(geo).mean(), ", ".join(f"{i} {r.primary:.3f} (x loc {r.geo_interaction:.3f})"
                                       for i, r in imp.drop(index="GEO (intrinsic location)").head(5).iterrows())))

    # Spatially varying coefficients: GWR-smoothed slope of (primary_j + GEO x j) on centred x_j,
    # the same computation as GeoShapleyResults.get_svc(coef_type="gwr", include_primary=True)
    from mgwr.gwr import GWR
    from mgwr.sel_bw import Sel_BW

    def svc_gwr(j):
        yj = (primary[:, j] + inter[:, j]).reshape(-1, 1)
        yj = yj - yj.mean()
        xj = (Xs.values[:, j] - Xs.values[:, j].mean()).reshape(-1, 1)
        # floor of 100 neighbours (~3% of the sample): below that the "variation" is the tree's own
        # step-function non-linearity rather than geography; a bandwidth on the floor is flagged
        bw = Sel_BW(coords, yj, xj, constant=False).search(bw_min=BW_MIN)
        return GWR(coords, yj, xj, bw, constant=False).fit().params[:, 0], bw

    coords = Xs[["x_ft", "y_ft"]].values
    out = gdf.iloc[idx][[key, "geometry"]].copy()
    out["geometry"] = out.geometry.representative_point()
    out["geo_effect"] = geo
    svc_summary = {}
    for f in [f for f in SVC_FEATURES if f in feats]:
        j = feats.index(f)
        svc, bw = svc_gwr(j)
        out[f"svc_{f}"] = svc
        out[f"primary_{f}"] = primary[:, j]
        out[f"geoint_{f}"] = inter[:, j]
        q = np.percentile(svc, [5, 50, 95])
        svc_summary[f] = {"p5": q[0], "median": q[1], "p95": q[2], "share_positive": float((svc > 0).mean()),
                          "gwr_bandwidth_neighbours": float(bw), "bandwidth_at_floor": bool(bw <= BW_MIN)}
        log(f"   SVC {f}: median {q[1]:.3f}, 5-95% range {q[0]:.3f} to {q[2]:.3f} (GWR bandwidth {bw:.0f} sites{', AT FLOOR' if bw <= BW_MIN else ''})")
    out.to_file(GPKG, layer=f"geoshapley_{site}", driver="GPKG")
    (OUT / f"geoshapley_{site}_summary.json").write_text(json.dumps({"cv_deviance": dev, "svc": svc_summary}, indent=2))

    boundary = gpd.read_file(GPKG, layer="boundary")
    cols = ["geo_effect"] + [f"svc_{f}" for f in svc_summary]
    fig, axes = plt.subplots(1, len(cols), figsize=(4 * len(cols), 6))
    for ax, c in zip(axes, cols):
        boundary.boundary.plot(ax=ax, color="#555", lw=0.6)
        v = out[c]
        lim = np.nanpercentile(np.abs(v - (0 if c == "geo_effect" else v.median())), 95)
        center = 0 if c == "geo_effect" else v.median()
        out.plot(ax=ax, column=c, cmap="RdBu_r", vmin=center - lim, vmax=center + lim, markersize=3,
                 legend=True, legend_kwds={"shrink": 0.5})
        ax.set_title(c.replace("svc_", "SVC: ").replace("geo_effect", "GEO: intrinsic location effect"), fontsize=9)
        ax.set_axis_off()
    fig.suptitle(f"GeoShapley, {site} crash frequency 2023-25 (log-rate scale; SVC colour centred on the median)")
    fig.savefig(MAPS / f"g1_geoshapley_{site}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    for s in sys.argv[1:] or ["intersections", "segments"]:
        run(s)
