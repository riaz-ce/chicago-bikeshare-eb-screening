"""Step 2a - Cyclist injury-severity model (crash level) with spatial validation and SHAP.

Outcome (one row per crash, cyclist's worst injury)
  y_ka      fatal or serious injury (K+A) vs B/C/O      -> primary
  y_injury  any injury (K/A/B/C) vs no indication (O)   -> secondary (the corrected term-paper target)

Validation designs (all reported, so reviewers can see the optimism of random CV)
  random   5-fold stratified CV
  spatial  5-fold GroupKFold on H3 resolution-7 blocks (~5 km2), so neighbours never leak
  temporal train 2018-2023, test 2024-2025
Hyper-parameters are tuned with Optuna on 2018-2023 data with spatial-block CV only.

Ablation: police-report features only vs police report + GIS context, to measure what GIS adds.

Outputs: outputs/step2/severity_*.csv|png, data/processed/severity_predictions.parquet
"""
from __future__ import annotations

import json
import sys
import warnings

import h3
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import shap
import xgboost as xgb
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import OUTPUTS, PROCESSED, log

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
OUT = OUTPUTS / "step2"
OUT.mkdir(exist_ok=True)
SEED = 42

# ----------------------------------------------------------------------------- features
POLICE_NUM = ["crash_hour", "crash_day_of_week", "crash_month", "posted_speed_limit", "num_units",
              "cyc_age", "drv_age", "n_cyclists", "cyc_helmet", "heavy_vehicle",
              "parked_vehicle_involved", "dooring_i", "hit_and_run_i", "work_zone_i",
              "cyc_impaired", "drv_impaired"]
POLICE_CAT = ["traffic_control_device", "device_condition", "weather_condition", "lighting_condition",
              "first_crash_type", "trafficway_type", "alignment", "roadway_surface_cond", "road_defect",
              "prim_contributory_cause", "sec_contributory_cause", "cyc_sex", "cyc_pedpedal_action",
              "cyc_pedpedal_visibility", "cyc_pedpedal_location", "drv_sex",
              "drv_driver_action", "drv_driver_vision", "veh_type",
              "veh_maneuver", "veh_first_contact"]
GIS_NUM = ["net_lanes", "net_maxspeed_mph", "net_arterial", "log_aadt", "log_aadt_hcv",
           "net_bus_stops_250ft", "net_rail_stops_1000ft", "log_pois", "dist_loop_mi",
           "log_divvy_yr", "log_divvy_period", "int_legs", "int_signal", "int_stop_sign",
           "int_marked_crossing", "int_arterial_legs", "log_int_max_aadt", "is_intersection"]
GIS_CAT = ["net_highway", "net_oneway", "bike_facility_at_crash"]
# Deliberately excluded: outcome_* / kabco / sev_rank (the answer), raw *_physical_condition (its
# code "REMOVED BY EMS" records the outcome; only impairment flags are kept), report_type (desk reports are
# filed when nobody needed an ambulance), drv_bac_result (tests are triggered by severity),
# lane_cnt (90% missing), year (handled by the temporal split), ids, coordinates.

GIS_PREFIXES = tuple(GIS_NUM + GIS_CAT)


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["log_aadt"] = np.log1p(d.net_aadt)
    d["log_aadt_hcv"] = np.log1p(d.net_aadt_hcv)
    d["log_pois"] = np.log1p(d.net_pois_500ft)
    d["dist_loop_mi"] = d.net_dist_loop_ft / 5280
    d["log_divvy_yr"] = np.log1p(d.net_divvy_trips_yr)
    d["log_divvy_period"] = np.log1p(d.net_divvy_trips_period)
    d["log_int_max_aadt"] = np.log1p(d.int_max_aadt)
    d["is_intersection"] = (d.location_type == "intersection").astype(int)
    d["block_r7"] = d.h3_r8.map(lambda c: h3.cell_to_parent(c, 7))
    for who in ("cyc", "drv"):
        cond = d[f"{who}_physical_condition"].fillna("UNKNOWN")
        d[f"{who}_impaired"] = np.select(
            [cond.str.contains("ALCOHOL|DRUGS|DRINKING|MEDICATED"),
             cond.isin(["NORMAL", "EMOTIONAL", "FATIGUED/ASLEEP", "ILLNESS/FAINTED", "OTHER"])],
            [1.0, 0.0], np.nan)  # UNKNOWN and REMOVED BY EMS -> missing
    return d


def design_matrix(d: pd.DataFrame, num: list, cat: list, min_count: int = 40) -> pd.DataFrame:
    """One-hot with rare levels lumped to OTHER (levels learned on the full table; no outcome used)."""
    parts = [d[num].astype(float)]
    for c in cat:
        s = d[c].fillna("MISSING").astype(str).str.upper()
        vc = s.value_counts()
        s = s.where(s.map(vc) >= min_count, "OTHER")
        parts.append(pd.get_dummies(s, prefix=c, dtype=float))
    X = pd.concat(parts, axis=1)
    X.columns = [c.replace("[", "(").replace("]", ")").replace("<", "lt") for c in X.columns]
    return X


def feature_group(col: str) -> str:
    for c in POLICE_CAT + GIS_CAT:
        if col.startswith(c + "_"):
            return c
    return col


# ----------------------------------------------------------------------------- models
def xgb_model(params: dict) -> xgb.XGBClassifier:
    return xgb.XGBClassifier(**params, tree_method="hist", eval_metric="logloss", n_jobs=8,
                             random_state=SEED)


def lr_model() -> object:
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))


def lr_ready(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    for c in X.columns[X.isna().any()]:
        X[c + "_na"] = X[c].isna().astype(float)
        X[c] = X[c].fillna(X[c].median())
    return X


def tune(X: pd.DataFrame, y: pd.Series, groups: pd.Series, n_trials: int) -> dict:
    cv = list(GroupKFold(n_splits=5).split(X, y, groups))

    def objective(trial):
        p = {"n_estimators": trial.suggest_int("n_estimators", 100, 900, step=50),
             "max_depth": trial.suggest_int("max_depth", 2, 6),
             "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
             "min_child_weight": trial.suggest_float("min_child_weight", 1, 30, log=True),
             "subsample": trial.suggest_float("subsample", 0.5, 1.0),
             "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
             "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 20, log=True),
             "gamma": trial.suggest_float("gamma", 0, 5)}
        scores = []
        for tr, va in cv:
            m = xgb_model(p).fit(X.iloc[tr], y.iloc[tr])
            scores.append(average_precision_score(y.iloc[va], m.predict_proba(X.iloc[va])[:, 1]))
        return float(np.mean(scores))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    log(f"   best spatial-CV PR-AUC in tuning: {study.best_value:.3f}")
    return study.best_params


def oof_predict(make, X, y, splits) -> np.ndarray:
    p = np.full(len(y), np.nan)
    for tr, va in splits:
        m = make().fit(X.iloc[tr], y.iloc[tr])
        p[va] = m.predict_proba(X.iloc[va])[:, 1]
    return p


def metrics(y, p, n_boot: int = 1000) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(SEED)
    out = {"n": len(y), "prevalence": y.mean(), "roc_auc": roc_auc_score(y, p),
           "pr_auc": average_precision_score(y, p), "brier": brier_score_loss(y, p)}
    k = int(0.2 * len(y))
    out["recall_top20pct"] = y[np.argsort(-p)[:k]].sum() / y.sum()
    boots = {"roc_auc": [], "pr_auc": []}
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        boots["roc_auc"].append(roc_auc_score(y[i], p[i]))
        boots["pr_auc"].append(average_precision_score(y[i], p[i]))
    for k_, v in boots.items():
        out[f"{k_}_lo"], out[f"{k_}_hi"] = np.percentile(v, [2.5, 97.5])
    return out


# ----------------------------------------------------------------------------- run one outcome
def run(target: str, n_trials: int) -> None:
    log(f"===== outcome {target}")
    d = prepare(pd.read_parquet(PROCESSED / "crash_level.parquet"))
    d = d[d[target].notna() & (d.location_type != "unmatched")].reset_index(drop=True)
    y = d[target].astype(int)
    X_full = design_matrix(d, POLICE_NUM + GIS_NUM, POLICE_CAT + GIS_CAT)
    X_police = design_matrix(d, POLICE_NUM, POLICE_CAT)
    log(f"   {len(d):,} crashes, prevalence {y.mean():.3f}; {X_full.shape[1]} columns "
        f"({X_police.shape[1]} police-report only)")

    train = (d.year <= 2023).values
    log(f"   tuning XGBoost ({n_trials} Optuna trials, spatial-block CV on 2018-2023)")
    params = tune(X_full[train].reset_index(drop=True), y[train].reset_index(drop=True),
                  d.block_r7[train].reset_index(drop=True), n_trials)
    (OUT / f"severity_{target}_params.json").write_text(json.dumps(params, indent=2))

    splits = {
        "random_cv": list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X_full, y)),
        "spatial_cv": list(GroupKFold(5).split(X_full, y, d.block_r7)),
        "temporal": [(np.where(train)[0], np.where(~train)[0])],
    }
    rows, oof_store = [], {}
    for design, sp in splits.items():
        for name, X, make in (("LR_police+GIS", lr_ready(X_full), lr_model),
                              ("XGB_police_only", X_police, lambda: xgb_model(params)),
                              ("XGB_police+GIS", X_full, lambda: xgb_model(params))):
            p = oof_predict(make, X, y, sp)
            mask = ~np.isnan(p)
            rows.append({"outcome": target, "design": design, "model": name,
                         **metrics(y[mask], p[mask])})
            oof_store[(design, name)] = p
            r = rows[-1]
            log(f"   {design:10s} {name:16s} ROC {r['roc_auc']:.3f} [{r['roc_auc_lo']:.3f}-{r['roc_auc_hi']:.3f}]"
                f"  PR {r['pr_auc']:.3f}  Brier {r['brier']:.4f}")
    res = pd.DataFrame(rows)
    res.to_csv(OUT / f"severity_{target}_performance.csv", index=False)

    # Calibration (temporal test)
    te = ~train
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    for name in ("LR_police+GIS", "XGB_police+GIS"):
        fy, fx = calibration_curve(y[te], oof_store[("temporal", name)][te], n_bins=10, strategy="quantile")
        ax.plot(fx, fy, "o-", label=name)
    lim = max(0.05, float(np.nanmax(oof_store[("temporal", "XGB_police+GIS")][te])))
    ax.plot([0, lim], [0, lim], "k--", lw=0.8)
    ax.set(xlabel="predicted probability", ylabel="observed share", title=f"Calibration, test 2024-25 ({target})")
    ax.legend(fontsize=8)
    fig.savefig(OUT / f"severity_{target}_calibration.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # SHAP on the model fitted to all years
    log("   SHAP")
    final = xgb_model(params).fit(X_full, y)
    sv = shap.TreeExplainer(final).shap_values(X_full)
    sv = pd.DataFrame(sv, columns=X_full.columns)
    grouped = sv.T.groupby(sv.columns.map(feature_group)).sum().T  # one-hot SHAP summed per variable
    imp = grouped.abs().mean().sort_values(ascending=False).rename("mean_abs_shap").to_frame()
    imp["source"] = np.where(imp.index.isin(GIS_NUM + GIS_CAT), "GIS", "police report")
    imp.to_csv(OUT / f"severity_{target}_shap_importance.csv")
    log("   top variables: " + ", ".join(f"{i} ({s})" for i, s in zip(imp.index[:8], imp.source[:8])))

    top = imp.head(20).index[::-1]
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.barh(top, imp.loc[top, "mean_abs_shap"],
            color=["#1b7837" if s == "GIS" else "#762a83" for s in imp.loc[top, "source"]])
    ax.set(xlabel="mean |SHAP| (log-odds)", title=f"Grouped SHAP importance ({target})\ngreen = GIS context, purple = police report")
    fig.savefig(OUT / f"severity_{target}_shap_importance.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    shap.summary_plot(sv.values, X_full, max_display=20, show=False)
    plt.savefig(OUT / f"severity_{target}_shap_beeswarm.png", dpi=200, bbox_inches="tight")
    plt.close()

    pred = pd.DataFrame({"crash_record_id": d.crash_record_id,
                         f"p_{target}_spatialcv": oof_store[("spatial_cv", "XGB_police+GIS")]})
    shap_gis = grouped[[c for c in GIS_NUM + GIS_CAT if c in grouped]].add_prefix(f"shap_{target}_")
    pred = pd.concat([pred, shap_gis, grouped[imp.index[:5]].add_prefix(f"shapTop_{target}_")], axis=1)
    pred = pred.loc[:, ~pred.columns.duplicated()]
    pred.to_parquet(PROCESSED / f"severity_{target}_predictions.parquet", index=False)


if __name__ == "__main__":
    targets = sys.argv[1:] or ["y_ka", "y_injury"]
    for t in targets:
        run(t, n_trials=50 if t == "y_ka" else 30)
