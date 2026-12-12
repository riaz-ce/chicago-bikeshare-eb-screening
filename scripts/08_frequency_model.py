"""Step 2b - Crash-frequency models (where crashes happen) on segments and intersections.

Window 2023-2025, so crashes, the current bike-facility snapshot (valid from Dec 2022) and Divvy
exposure (2024-25) line up in time.

Models (per site type)
  NB_exposure  negative binomial (NB2): length offset + bike exposure + motor-vehicle exposure + class
  NB_full      + bike facility, lanes, one-way, transit, POIs, distance to Loop (intersections:
               legs, signal, stop sign, crossing, arterial legs, best facility on a leg)
  XGB_poisson  gradient boosting with a Poisson objective and the same offset, tuned with spatial CV
Validation
  * spatial 5-fold block CV (H3 r7) -> Poisson deviance, MAE, share of crashes captured by top 5%
  * site consistency test: rank sites with 2023-24 data (raw count, model, Empirical Bayes) and
    count how many 2025 crashes fall on the top-ranked sites
  * Moran's I of NB residuals (k = 8 nearest sites): is a spatial random effect still needed?
Network screening: Empirical Bayes (EB) expected crashes and potential for safety improvement
(PSI = EB - predicted) for every site, written to the GeoPackage.
"""
from __future__ import annotations

import json
import warnings

import esda
import geopandas as gpd
import h3
import numpy as np
import optuna
import pandas as pd
import statsmodels.api as sm
import xgboost as xgb
from libpysal.weights import KNN
from sklearn.metrics import mean_poisson_deviance
from sklearn.model_selection import GroupKFold

from config import CRS_WGS84, GPKG, INTERIM, OUTPUTS, PROCESSED, log

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
OUT = OUTPUTS / "step2"
OUT.mkdir(exist_ok=True)
SEED = 42
YEARS = [2023, 2024, 2025]
CLASS_MAP = {"primary": "primary", "primary_link": "primary", "trunk": "primary", "trunk_link": "primary",
             "secondary": "secondary", "secondary_link": "secondary", "tertiary": "tertiary",
             "tertiary_link": "tertiary", "residential": "residential", "living_street": "residential",
             "unclassified": "unclassified", "cycleway": "trail", "path": "trail"}
LOCAL_AADT = 1000.0  # assumed vehicles/day where a class has (almost) no IDOT counts


# ----------------------------------------------------------------------------- data
def block_r7(gdf: gpd.GeoDataFrame) -> pd.Series:
    pts = gdf.geometry.representative_point().to_crs(CRS_WGS84)
    return pd.Series([h3.latlng_to_cell(p.y, p.x, 7) for p in pts], index=gdf.index)


def impute_aadt(df: pd.DataFrame, cls: str, col: str) -> pd.DataFrame:
    df[f"{col}_imputed"] = df[col].isna().astype(int)
    med = df.groupby(cls)[col].median()
    n = df.groupby(cls)[col].count()
    med[n < 30] = LOCAL_AADT
    df[col] = df[col].fillna(df[cls].map(med)).fillna(LOCAL_AADT)
    return df


def crash_counts(cr: pd.DataFrame, key: str, years: list) -> pd.DataFrame:
    c = cr[cr.year.isin(years)]
    return c.groupby(key).agg(y=("crash_record_id", "size"), y_ka=("y_ka", "sum"))


def count_within(points: gpd.GeoDataFrame, target: gpd.GeoDataFrame, dist: float) -> np.ndarray:
    buf = gpd.GeoDataFrame(geometry=target.buffer(dist), crs=target.crs)
    j = gpd.sjoin(points[["geometry"]], buf, predicate="within")
    return j.groupby("index_right").size().reindex(target.index).fillna(0).values


def load_segments(cr: pd.DataFrame) -> tuple[gpd.GeoDataFrame, pd.DataFrame, list]:
    s = gpd.read_file(GPKG, layer="segments")
    s = s[s.length_ft >= 10].reset_index(drop=True)
    # trails are identified by fac_off_street (same segments), so they join the reference class here;
    # the few remaining OSM classes (e.g. busway, road) join "unclassified"
    s["cls"] = s.highway.map(CLASS_MAP).fillna("unclassified").replace({"trail": "residential"})
    s = impute_aadt(s, "cls", "aadt")
    s["log_aadt"] = np.log(s.aadt)
    s["log_divvy"] = np.log1p(s.divvy_trips_yr)
    s["no_divvy"] = (s.divvy_trips_yr == 0).astype(int)
    s["lanes_missing"] = s.lanes.isna().astype(int)
    s["lanes_f"] = s.lanes.fillna(s.groupby("cls").lanes.transform("median")).fillna(1).clip(1, 6)
    s["oneway_b"] = (s.oneway.astype(str).str.lower() == "true").astype(int)
    s["log_pois"] = np.log1p(s.pois_500ft)
    s["dist_loop_mi"] = s.dist_loop_ft / 5280
    s["log_len_mi"] = np.log(s.length_ft / 5280)
    s["block"] = block_r7(s)
    X = pd.concat([
        s[["log_divvy", "no_divvy", "log_aadt", "aadt_imputed", "lanes_f", "lanes_missing", "oneway_b",
           "bus_stops_250ft", "rail_stops_1000ft", "log_pois", "dist_loop_mi"]].astype(float),
        pd.get_dummies(s.cls, prefix="cls", dtype=float).drop(columns="cls_residential"),
        pd.get_dummies(s.fac_current, prefix="fac", dtype=float).drop(columns="fac_none"),
    ], axis=1)
    base = ["log_divvy", "no_divvy", "log_aadt", "aadt_imputed"] + [c for c in X if c.startswith("cls_")]
    return s, X, base


def load_intersections(cr: pd.DataFrame) -> tuple[gpd.GeoDataFrame, pd.DataFrame, list]:
    n = gpd.read_file(GPKG, layer="intersections").reset_index(drop=True)
    n = n.rename(columns={"max_aadt": "aadt"})
    n["cls"] = np.select([n.arterial_legs >= 3, n.arterial_legs >= 1], ["arterial_x_arterial", "arterial_x_local"],
                         "local_x_local")
    n = impute_aadt(n, "cls", "aadt")
    n["log_aadt"] = np.log(n.aadt)
    n["log_divvy"] = np.log1p(n.divvy_entering_yr.fillna(0))
    n["no_divvy"] = (n.divvy_entering_yr.fillna(0) == 0).astype(int)
    base_layers = INTERIM / "base_layers.gpkg"
    stops = gpd.read_file(base_layers, layer="transit_stops")
    n["bus_stops_250ft"] = count_within(stops[stops["mode"] == "bus"], n, 250)
    n["log_pois"] = np.log1p(count_within(gpd.read_file(base_layers, layer="osm_pois"), n, 500))
    n["dist_loop_mi"] = n.dist_loop_ft / 5280
    n["legs_4"] = (n.legs == 4).astype(int)
    n["legs_5p"] = (n.legs >= 5).astype(int)
    n["max_fac_rank"] = n.max_fac_rank.fillna(0)
    n["log_len_mi"] = 0.0  # no length offset at intersections
    n["block"] = block_r7(n)
    X = pd.concat([
        n[["log_divvy", "no_divvy", "log_aadt", "aadt_imputed", "legs_4", "legs_5p", "signal", "stop_sign",
           "marked_crossing", "max_fac_rank", "bus_stops_250ft", "log_pois", "dist_loop_mi"]].astype(float),
        pd.get_dummies(n.cls, prefix="cls", dtype=float).drop(columns="cls_local_x_local"),
    ], axis=1)
    base = ["log_divvy", "no_divvy", "log_aadt", "aadt_imputed"] + [c for c in X if c.startswith("cls_")]
    return n, X, base


# ----------------------------------------------------------------------------- models
def fit_nb(X: pd.DataFrame, y: np.ndarray, offset: np.ndarray):
    """NB2 by maximum likelihood, started from Poisson estimates; Newton first, BFGS as fallback."""
    Xc = sm.add_constant(X, has_constant="add")
    pois = sm.GLM(y, Xc, family=sm.families.Poisson(), offset=offset).fit()
    start = np.append(pois.params.values, 1.0)
    model = sm.NegativeBinomial(y, Xc, offset=offset, loglike_method="nb2")
    for method in ("newton", "bfgs"):
        res = model.fit(start_params=start, method=method, maxiter=500, disp=0)
        if res.mle_retvals.get("converged", False) and np.isfinite(res.llf) and res.params.iloc[-1] > 1e-4:
            return res
    log(f"   WARNING: NB did not converge cleanly (alpha={res.params.iloc[-1]:.4f})")
    return res


def predict_nb(res, X: pd.DataFrame, offset: np.ndarray) -> np.ndarray:
    Xc = sm.add_constant(X, has_constant="add")
    return np.exp(Xc.values @ res.params.values[:-1] + offset)  # last param is alpha


def xgb_poisson(params: dict) -> xgb.XGBRegressor:
    return xgb.XGBRegressor(**params, objective="count:poisson", tree_method="hist", n_jobs=8,
                            random_state=SEED, max_delta_step=0.7)


def tune_xgb(X, y, offset, groups, n_trials=25) -> dict:
    cv = list(GroupKFold(5).split(X, y, groups))

    def objective(trial):
        p = {"n_estimators": trial.suggest_int("n_estimators", 100, 800, step=50),
             "max_depth": trial.suggest_int("max_depth", 2, 7),
             "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
             "min_child_weight": trial.suggest_float("min_child_weight", 1, 50, log=True),
             "subsample": trial.suggest_float("subsample", 0.5, 1.0),
             "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
             "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 20, log=True)}
        dev = []
        for tr, va in cv:
            m = xgb_poisson(p).fit(X.iloc[tr], y[tr], base_margin=offset[tr])
            dev.append(mean_poisson_deviance(y[va], np.clip(m.predict(X.iloc[va], base_margin=offset[va]), 1e-9, None)))
        return float(np.mean(dev))

    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    st.optimize(objective, n_trials=n_trials)
    return st.best_params


def capture(y_obs: np.ndarray, score: np.ndarray, share: float) -> float:
    k = max(1, int(share * len(score)))
    return y_obs[np.argsort(-score, kind="stable")[:k]].sum() / max(y_obs.sum(), 1)


def eb(y: np.ndarray, mu: np.ndarray, alpha: float) -> np.ndarray:
    w = 1.0 / (1.0 + alpha * mu)
    return w * mu + (1 - w) * y


def irr_table(res, label: str) -> pd.DataFrame:
    ci = res.conf_int()
    t = pd.DataFrame({"coef": res.params, "se": res.bse, "p": res.pvalues,
                      "IRR": np.exp(res.params), "IRR_lo": np.exp(ci[0]), "IRR_hi": np.exp(ci[1])})
    t.loc["alpha", ["IRR", "IRR_lo", "IRR_hi"]] = np.nan
    t.insert(0, "model", label)
    return t.round(4)


# ----------------------------------------------------------------------------- run one site type
def run(site: str, cr: pd.DataFrame) -> None:
    log(f"===== {site}")
    key = "edge_id" if site == "segments" else "node_id"
    loc = "segment" if site == "segments" else "intersection"
    gdf, X, base = (load_segments if site == "segments" else load_intersections)(cr)
    crs = cr[cr.location_type == loc]
    cnt = crash_counts(crs, key, YEARS).reindex(gdf[key].values).fillna(0)
    y = cnt.y.values.astype(float)
    offset = gdf.log_len_mi.values + np.log(len(YEARS))
    log(f"   {len(gdf):,} sites, {int(y.sum()):,} crashes {YEARS[0]}-{YEARS[-1]}, {(y > 0).mean():.1%} sites with >=1")

    # Full-sample NB fits (inference + EB)
    res_base = fit_nb(X[base], y, offset)
    res_full = fit_nb(X, y, offset)
    alpha = float(res_full.params.iloc[-1])
    tabs = [irr_table(res_base, "NB_exposure"), irr_table(res_full, "NB_full")]
    cov = (gdf.divvy_trips_yr if site == "segments" else gdf.divvy_entering_yr.fillna(0)).values > 0
    res_cov = fit_nb(X.loc[cov].drop(columns="no_divvy"), y[cov], offset[cov])
    tabs.append(irr_table(res_cov, "NB_full_divvy_area_only"))
    pd.concat(tabs).to_csv(OUT / f"frequency_{site}_nb_coefficients.csv")
    log(f"   NB_full alpha={alpha:.2f}, AIC base {res_base.aic:,.0f} -> full {res_full.aic:,.0f}; "
        f"bike-volume elasticity {res_full.params['log_divvy']:.3f} (Divvy area {res_cov.params['log_divvy']:.3f})")

    # Spatial CV
    log("   tuning XGBoost-Poisson (spatial CV)")
    params = tune_xgb(X, y, offset, gdf.block.values)
    (OUT / f"frequency_{site}_xgb_params.json").write_text(json.dumps(params, indent=2))
    splits = list(GroupKFold(5).split(X, y, gdf.block.values))
    oof = {k: np.zeros(len(y)) for k in ("NB_exposure", "NB_full", "XGB_poisson")}
    for tr, va in splits:
        oof["NB_exposure"][va] = predict_nb(fit_nb(X[base].iloc[tr], y[tr], offset[tr]), X[base].iloc[va], offset[va])
        oof["NB_full"][va] = predict_nb(fit_nb(X.iloc[tr], y[tr], offset[tr]), X.iloc[va], offset[va])
        m = xgb_poisson(params).fit(X.iloc[tr], y[tr], base_margin=offset[tr])
        oof["XGB_poisson"][va] = m.predict(X.iloc[va], base_margin=offset[va])
    rows = []
    for name, p in oof.items():
        p = np.clip(p, 1e-9, None)
        rows.append({"site": site, "model": name, "poisson_deviance": mean_poisson_deviance(y, p),
                     "mae": np.mean(np.abs(y - p)), "rmse": np.sqrt(np.mean((y - p) ** 2)),
                     "capture_top1pct": capture(y, p, 0.01), "capture_top5pct": capture(y, p, 0.05)})
        log(f"   spatial CV {name:12s} dev {rows[-1]['poisson_deviance']:.4f}  MAE {rows[-1]['mae']:.4f}  "
            f"top5% captures {rows[-1]['capture_top5pct']:.1%} of crashes")
    pd.DataFrame(rows).to_csv(OUT / f"frequency_{site}_cv_performance.csv", index=False)

    # Site consistency test: rank with 2023-24, evaluate on 2025
    y_hist = crash_counts(crs, key, [2023, 2024]).reindex(gdf[key].values).fillna(0).y.values
    y_2025 = crash_counts(crs, key, [2025]).reindex(gdf[key].values).fillna(0).y.values
    off_h = gdf.log_len_mi.values + np.log(2)
    r_h = fit_nb(X, y_hist, off_h)
    mu_h = predict_nb(r_h, X, off_h)
    eb_h = eb(y_hist, mu_h, float(r_h.params.iloc[-1]))
    scores = {"raw_count_2023_24": y_hist + 1e-6 * mu_h, "NB_prediction": mu_h, "EB_estimate": eb_h,
              "PSI_excess": eb_h - mu_h}
    if site == "segments":
        scores["raw_count_per_mile"] = (y_hist + 1e-6 * mu_h) / np.exp(gdf.log_len_mi.values)
    sct = []
    for name, sc in scores.items():
        for share in (0.01, 0.05):
            k = int(share * len(sc))
            top = np.argsort(-sc, kind="stable")[:k]
            sct.append({"site": site, "ranking": name, "top_share": share, "n_sites": k,
                        "crashes_2025_on_top_sites": int(y_2025[top].sum()),
                        "share_of_2025_crashes": y_2025[top].sum() / y_2025.sum()})
    sct = pd.DataFrame(sct)
    sct.to_csv(OUT / f"frequency_{site}_site_consistency.csv", index=False)
    best = sct[sct.top_share == 0.05].set_index("ranking").share_of_2025_crashes
    log("   site consistency (top 5% ranked on 2023-24 -> share of 2025 crashes): "
        + ", ".join(f"{k} {v:.1%}" for k, v in best.items()))

    # Residual spatial autocorrelation
    mu = predict_nb(res_full, X, offset)
    pearson = (y - mu) / np.sqrt(mu + alpha * mu ** 2)
    pts = gdf.geometry.representative_point()
    w = KNN.from_array(np.column_stack([pts.x, pts.y]), k=8)
    w.transform = "r"
    mi = esda.Moran(pearson, w, permutations=99)
    log(f"   Moran's I of NB_full Pearson residuals: {mi.I:.3f} (pseudo-p {mi.p_sim:.2f})")

    # Network screening outputs
    gdf["crashes_2023_25"] = y.astype(int)
    gdf["ka_2023_25"] = cnt.y_ka.values.astype(int)
    gdf["mu_nb"] = mu
    gdf["mu_xgb_cv"] = oof["XGB_poisson"]
    gdf["eb"] = eb(y, mu, alpha)
    gdf["psi"] = gdf.eb - gdf.mu_nb
    gdf["pearson_resid"] = pearson
    gdf["psi_rank"] = gdf.psi.rank(ascending=False, method="first").astype(int)
    gdf["screen_top1pct"] = (gdf.psi_rank <= 0.01 * len(gdf)).astype(int)
    keep = [key, "name", "cls", "highway", "fac_current", "length_ft", "legs", "signal", "aadt", "aadt_imputed",
            "divvy_trips_yr", "divvy_entering_yr", "crashes_2023_25", "ka_2023_25", "mu_nb", "mu_xgb_cv",
            "eb", "psi", "psi_rank", "screen_top1pct", "pearson_resid", "geometry"]
    out = gdf[[c for c in keep if c in gdf]]
    out.to_file(GPKG, layer=f"{site}_screening", driver="GPKG")
    out.drop(columns="geometry").to_parquet(PROCESSED / f"{site}_screening.parquet", index=False)
    json.dump({"alpha": alpha, "moran_I_resid": mi.I, "moran_p": mi.p_sim, "n_sites": len(gdf),
               "crashes": int(y.sum()), "aic_base": res_base.aic, "aic_full": res_full.aic},
              open(OUT / f"frequency_{site}_summary.json", "w"), indent=2)


def main() -> None:
    cr = pd.read_parquet(PROCESSED / "crash_level.parquet")
    for site in ("segments", "intersections"):
        run(site, cr)


if __name__ == "__main__":
    main()
