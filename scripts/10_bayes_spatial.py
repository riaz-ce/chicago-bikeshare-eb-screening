"""Step 3a - Bayesian negative-binomial crash-frequency models with BYM2 spatial random effects.

For each site type (intersections, segments), 2023-2025:
  M0  NB, same covariates as 08_frequency_model NB_full (no spatial term)
  M1  NB + BYM2 random effect on the H3 resolution-8 hexagon containing the site
      b_h = sigma * (sqrt(1 - rho) * theta_h + sqrt(rho / s) * phi_h)
      theta ~ N(0, 1) (unstructured), phi ~ ICAR (structured), s = BYM2 scaling factor
      (Riebler et al. 2016), rho = share of the hexagon variance that is spatially structured.
Compared by PSIS-LOO and by Moran's I of site residuals. Sampled with nutpie (NUTS).

GIS outputs (GeoPackage)
  h3_r8_bym2_<site>   relative risk exp(b_h), posterior sd, P(RR > 1): Bayesian hotspots that already
                      account for exposure and road design (replaces count-based Gi* hotspots)
  <site>_bayes        per site: posterior expected crashes, Bayesian EB estimate, excess (PSI)
"""
from __future__ import annotations

import importlib
import json
import sys
import warnings

import arviz as az
import esda
import geopandas as gpd
import h3
import numpy as np
import pandas as pd
import pymc as pm
from libpysal.weights import KNN
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from shapely.geometry import Polygon

from config import CRS, CRS_WGS84, GPKG, OUTPUTS, PROCESSED, log

warnings.filterwarnings("ignore")
freq = importlib.import_module("08_frequency_model")
OUT = OUTPUTS / "step3"
OUT.mkdir(exist_ok=True)
SEED = 42
DRAWS = {"intersections": 750, "segments": 1000}  # per chain, 4 chains
LOO_DRAWS = 1200  # total draws kept for PSIS-LOO (pointwise log-likelihood is n_sites x draws: RAM-bound)
SPATIAL_TREND = ["dist_loop_mi"]


# ----------------------------------------------------------------------------- spatial structure
def hex_graph(cells: list[str]) -> np.ndarray:
    """Binary adjacency of H3 cells; islands are joined to their nearest cell so the graph is connected."""
    idx = {c: i for i, c in enumerate(cells)}
    n = len(cells)
    W = np.zeros((n, n))
    for c, i in idx.items():
        for nb in h3.grid_disk(c, 1):
            j = idx.get(nb)
            if j is not None and j != i:
                W[i, j] = W[j, i] = 1
    xy = np.array([h3.cell_to_latlng(c) for c in cells])
    while True:
        k, lab = connected_components(csr_matrix(W), directed=False)
        if k == 1:
            break
        main = np.bincount(lab).argmax()
        comp = next(c for c in range(k) if c != main)
        a = np.where(lab == comp)[0]
        b = np.where(lab != comp)[0]
        d = ((xy[a, None, :] - xy[None, b, :]) ** 2).sum(-1)
        i, j = np.unravel_index(d.argmin(), d.shape)
        W[a[i], b[j]] = W[b[j], a[i]] = 1
    return W


def bym2_scale(W: np.ndarray) -> float:
    """Geometric mean of the marginal variances of the ICAR precision's generalised inverse."""
    Q = np.diag(W.sum(1)) - W
    n = len(Q)
    Qp = Q + np.eye(n) * Q.diagonal().max() * np.sqrt(np.finfo(float).eps)
    Qi = np.linalg.inv(Qp)
    A = np.ones((1, n))
    Wq = Qi @ A.T
    Qc = Qi - Wq @ np.linalg.inv(A @ Wq) @ Wq.T
    return float(np.exp(np.mean(np.log(np.diag(Qc)))))


def site_hex(gdf: gpd.GeoDataFrame) -> pd.Series:
    pts = gdf.geometry.representative_point().to_crs(CRS_WGS84)
    return pd.Series([h3.latlng_to_cell(p.y, p.x, 8) for p in pts], index=gdf.index)


# ----------------------------------------------------------------------------- model
def standardise(X: pd.DataFrame):
    X = X.astype(float).copy()
    scale = {}
    for c in X:
        if X[c].nunique() > 2:
            m, s = X[c].mean(), X[c].std()
            X[c] = (X[c] - m) / s
            scale[c] = s
        else:
            scale[c] = 1.0
    return X, pd.Series(scale)


def build(X, y, offset, hex_idx, W, s, spatial: bool):
    n_hex = W.shape[0]
    with pm.Model() as m:
        b0 = pm.Normal("b0", np.log(y.sum() / np.exp(offset).sum()), 2)
        beta = pm.Normal("beta", 0, 1, shape=X.shape[1])
        alpha = pm.HalfNormal("alpha", 2)  # NB shape: var = mu + mu^2 / alpha
        eta = b0 + pm.math.dot(X.values, beta) + offset
        if spatial:
            sigma = pm.HalfNormal("sigma", 1)
            rho = pm.Beta("rho", 0.5, 0.5)
            theta = pm.ZeroSumNormal("theta", sigma=1, shape=n_hex)  # sum-to-zero: no clash with b0
            phi = pm.ICAR("phi", W=W)
            b = pm.Deterministic("b", sigma * (pm.math.sqrt(1 - rho) * theta + pm.math.sqrt(rho / s) * phi))
            eta = eta + b[hex_idx]
        pm.NegativeBinomial("y", mu=pm.math.exp(eta), alpha=alpha, observed=y)
    return m


def posterior_mu(idata, X, offset, hex_idx, spatial: bool, n_draws: int = 200) -> tuple[np.ndarray, np.ndarray]:
    post = idata.posterior
    b0 = post["b0"].values.reshape(-1)
    beta = post["beta"].values.reshape(len(b0), -1)
    alpha = post["alpha"].values.reshape(-1)
    sel = np.random.default_rng(SEED).choice(len(b0), size=min(n_draws, len(b0)), replace=False)
    eta = X.values @ beta[sel].T + b0[sel] + offset[:, None]
    if spatial:
        b = post["b"].values.reshape(len(b0), -1)[sel]
        eta = eta + b[:, hex_idx].T
    return np.exp(eta), alpha[sel]


def run(site: str) -> None:
    log(f"===== {site}")
    cr = pd.read_parquet(PROCESSED / "crash_level.parquet")
    key = "edge_id" if site == "segments" else "node_id"
    loc = "segment" if site == "segments" else "intersection"
    gdf, X, _ = (freq.load_segments if site == "segments" else freq.load_intersections)(cr)
    cnt = freq.crash_counts(cr[cr.location_type == loc], key, freq.YEARS).reindex(gdf[key].values).fillna(0)
    y = cnt.y.values.astype(int)
    offset = gdf.log_len_mi.values + np.log(len(freq.YEARS))
    Xs, scale = standardise(X)
    gdf["hex"] = site_hex(gdf)
    cells = sorted(gdf.hex.unique())
    hex_idx = gdf.hex.map({c: i for i, c in enumerate(cells)}).values
    W = hex_graph(cells)
    s = bym2_scale(W)
    log(f"   {len(gdf):,} sites in {len(cells):,} hexagons; BYM2 scaling factor {s:.3f}")

    res, idatas = {}, {}
    for name, spatial in (("M0_NB", False), ("M1_NB_BYM2", True)):
        log(f"   sampling {name}")
        # Distance to the Loop is a smooth citywide trend that the structured effect reproduces
        # (spatial confounding: it did not mix, ESS 17), so it is left to the BYM2 term in M1.
        Xm = Xs.drop(columns=SPATIAL_TREND) if spatial else Xs
        with build(Xm, y, offset, hex_idx, W, s, spatial):
            idata = pm.sample(DRAWS[site], tune=1500, chains=4, nuts_sampler="nutpie", random_seed=SEED,
                              progressbar=False)
            step = max(1, (4 * DRAWS[site]) // LOO_DRAWS)
            idata_loo = idata.isel(draw=slice(0, None, step))
            pm.compute_log_likelihood(idata_loo, extend_inferencedata=True, progressbar=False)
        summ = az.summary(idata, var_names=["b0", "beta", "alpha"] + (["sigma", "rho"] if spatial else []), ci_prob=0.95)
        log(f"   max R-hat {summ['r_hat'].max():.3f}, min bulk ESS {summ['ess_bulk'].min():.0f}")
        loo = az.loo(idata_loo)
        res[name] = {"elpd_loo": float(loo.elpd), "se": float(loo.se), "p_loo": float(loo.p),
                     "max_rhat": float(summ["r_hat"].max()), "min_ess_bulk": float(summ["ess_bulk"].min())}
        if spatial:  # the mapped quantity is the combined hexagon effect b, not its rho/sigma split
            sb = az.summary(idata, var_names=["b"], kind="diagnostics")
            res[name].update({"b_max_rhat": float(sb["r_hat"].max()), "b_min_ess_bulk": float(sb["ess_bulk"].min()),
                              "b_share_rhat_lt_1.01": float((sb["r_hat"] < 1.01).mean())})
            log(f"   hexagon effect b: max R-hat {sb['r_hat'].max():.3f}, min bulk ESS {sb['ess_bulk'].min():.0f}, "
                f"{(sb['r_hat'] < 1.01).mean():.0%} of hexagons R-hat < 1.01")
            post = idata.posterior.to_dataset()
            np.savez_compressed(OUT / f"bayes_{site}_bym2_posterior.npz",
                                **{v: post[v].values for v in ("b", "sigma", "rho")})
        coef = summ.copy()
        names = ["b0"] + [f"beta:{c}" for c in Xm.columns] + ["alpha"] + (["sigma", "rho"] if spatial else [])
        coef.index = names
        for c, sd in scale[Xm.columns].items():
            r = f"beta:{c}"
            coef.loc[r, "IRR_per_unit"] = np.exp(coef.loc[r, "mean"] / sd)
            coef.loc[r, "IRR_lo"] = np.exp(coef.loc[r, coef.columns[2]] / sd)  # hdi lower column
            coef.loc[r, "IRR_hi"] = np.exp(coef.loc[r, coef.columns[3]] / sd)
        coef.to_csv(OUT / f"bayes_{site}_{name}_posterior.csv")
        if spatial:
            log(f"   sigma {coef.loc['sigma', 'mean']:.2f}, rho (structured share) {coef.loc['rho', 'mean']:.2f}")
        mu_d, alpha_d = posterior_mu(idata, Xm, offset, hex_idx, spatial)
        mu = mu_d.mean(1)
        a = alpha_d.mean()
        pearson = (y - mu) / np.sqrt(mu + mu ** 2 / a)
        pts = gdf.geometry.representative_point()
        w = KNN.from_array(np.column_stack([pts.x, pts.y]), k=8)
        w.transform = "r"
        mi = esda.Moran(pearson, w, permutations=99)
        res[name].update({"moran_I_resid": float(mi.I), "moran_p": float(mi.p_sim)})
        log(f"   elpd_loo {loo.elpd:,.1f} (se {loo.se:.1f}); residual Moran's I {mi.I:.3f}")
        eb_d = (y[:, None] + alpha_d[None, :]) / (alpha_d[None, :] / mu_d + 1)
        gdf[f"mu_{name}"] = mu
        gdf[f"eb_{name}"] = eb_d.mean(1)
        gdf[f"psi_{name}"] = gdf[f"eb_{name}"] - mu
        if spatial:
            b = idata.posterior["b"].values.reshape(-1, len(cells))
            hexes = pd.DataFrame({"cell_id": cells, "rr_mean": np.exp(b).mean(0), "b_sd": b.std(0),
                                  "p_rr_gt1": (b > 0).mean(0)})
            hexes["class"] = np.select([hexes.p_rr_gt1 >= 0.95, hexes.p_rr_gt1 <= 0.05],
                                       ["hot (P>=0.95)", "cold (P<=0.05)"], "not distinct")
            sites_per = gdf.groupby("hex").agg(sites=(key, "size"), crashes=("hex", lambda s: y[s.index].sum()))
            hexes = hexes.merge(sites_per, left_on="cell_id", right_index=True)
            geoms = [Polygon([(lng, lat) for lat, lng in h3.cell_to_boundary(c)]) for c in hexes.cell_id]
            hg = gpd.GeoDataFrame(hexes, geometry=geoms, crs=CRS_WGS84).to_crs(CRS)
            hg.to_file(GPKG, layer=f"h3_r8_bym2_{site}", driver="GPKG")
            res[name]["hexes_hot"] = int((hexes["class"] == "hot (P>=0.95)").sum())
            res[name]["hexes_cold"] = int((hexes["class"] == "cold (P<=0.05)").sum())
            log(f"   hexagons: {res[name]['hexes_hot']} hot, {res[name]['hexes_cold']} cold of {len(hexes)}")
        idatas[name] = idata_loo  # for az.compare (needs the log-likelihood)
    try:
        cmp_ = az.compare(idatas)
        cmp_.to_csv(OUT / f"bayes_{site}_loo_compare.csv")
    except Exception as e:  # ArviZ API differences should not lose the run
        log(f"   az.compare skipped: {e}")
    gdf["crashes_2023_25"] = y
    keep = [key, "hex", "crashes_2023_25"] + [c for c in gdf if c.startswith(("mu_M", "eb_M", "psi_M"))]
    gdf["psi_rank_bym2"] = gdf["psi_M1_NB_BYM2"].rank(ascending=False, method="first").astype(int)
    out = gdf[keep + ["psi_rank_bym2", "geometry"]]
    out.to_file(GPKG, layer=f"{site}_bayes", driver="GPKG")
    out.drop(columns="geometry").to_parquet(PROCESSED / f"{site}_bayes.parquet", index=False)
    (OUT / f"bayes_{site}_summary.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    for site in sys.argv[1:] or ["intersections", "segments"]:
        run(site)
