# Bicycle-crash network screening in Chicago: analysis code

Code for the manuscript "Does routed bike-share exposure improve bicycle-crash network screening in Chicago?"
(submitted to *Accident Analysis & Prevention*). The repository holds the analysis scripts, their settings, the pinned
Python environment, the run logs and the tabular outputs (CSV/JSON) behind every number in the paper. Input data are
not included; they are public and scripts 01-04 download them (see "Data sources" below).

## What is in this repository, and rerunning versus reproducing

| Available here | Not available here |
|---|---|
| analysis scripts 01-21 and settings (`scripts/`) | raw crash, GIS and Divvy files (`data/raw/`) |
| pinned environment (`requirements.txt`) | the built GIS database and site tables (`data/interim/`, `data/processed/`) |
| `INPUT_MANIFEST.csv`: source, identifier, size and SHA-256 of each study input | |
| run logs (`outputs/log_*.txt`) and tabular outputs (`outputs/step2`-`step5`) | |

*Rerunning* the workflow from the public sources is possible with the scripts below. *Reproducing the published
values exactly* is not guaranteed, because the download scripts query live services whose contents change: the
City of Chicago Data Portal (crash records are amended after the fact), OpenStreetMap through Overpass, the CTA GTFS
feed and the IDOT AADT service. A rerun therefore uses the current versions of these inputs. The manifest checksums
show whether a downloaded file is identical to the study input, but they cannot recover an earlier version. The
tabular outputs and logs in this repository are the record of the published results.

## Rerunning the workflow

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
cd scripts
../.venv/bin/python 01_download_crashes.py ... 05_integrate_gis.py   # data and GIS database (Steps 1-5 below)
../.venv/bin/python 08_frequency_model.py                            # SPF helpers used later
../.venv/bin/python 13_sensitivity.py                                # radius helpers used by 17
../.venv/bin/python 15_composite_risk.py                             # KA share and grid helpers used by 17
../.venv/bin/python 17_historical_validation.py   # main analysis: 31 Dec 2023 cutoff -> outputs/step5
../.venv/bin/python 17b_routing_sensitivity.py    # shortest-path routing sensitivity -> outputs/step5
../.venv/bin/python 19_revision_checks.py         # per-year scoring, list churn, zero-history interval,
                                                  # Jan-Nov 2023 trips, identifier-based link removal -> outputs/step5/revision_*
../.venv/bin/python 19b_common_network.py         # common-site comparison, six-class coverage
../.venv/bin/python 20_crash_flow.py              # crash-record flow (Table S1, Table 2), bootstrap blocks
../.venv/bin/python 20b_divvy_endpoints.py        # 2023 Divvy endpoint exclusions and coordinate precision
../.venv/bin/python 18_aap_figures.py             # manuscript figures
../.venv/bin/python 22_block_size_sensitivity.py  # bootstrap intervals with H3 r6 / r8 blocks (saved rankings)
zsh 23_dated_network.sh /path/to/empty/work_folder  # rerun on the OSM network dated 31 Dec 2023 (Overpass attic)
../.venv/bin/python 24_routing_fallback_audit.py   # facility rule on non-street routing links: actual vs archived-only
Q1_WORK_ROOT=/path/to/dated/work_folder ../.venv/bin/python 24_routing_fallback_audit.py  # same audit, dated network
../.venv/bin/python 25_spf_fill_benchmark.py      # crash density with zero-history fill by the SPF (saved rankings)
../.venv/bin/python 21_release_bundle.py          # deposit bundle release_v1.0/ with INPUT_MANIFEST.csv (local)
```

Script 17 downloads nothing; it needs the twelve 2023 Divvy monthly files in `data/raw/divvy/`
(`https://divvy-tripdata.s3.amazonaws.com/2023MM-divvy-tripdata.zip`). Seed 42 throughout.

| Manuscript item | Output file |
|---|---|
| Tables 2-5, S5-S13; Figs 3-4 | `outputs/step5/validation_historical.csv`, `step5_meta.json`, `capture_curves.csv`, `tie_audit.csv`, `radius_sensitivity.csv`, `routing_sensitivity.csv`, `vision_zero_descriptive.csv` |
| Table S4, Fig. S1 | `outputs/step5/exposure_coverage.csv` |
| §3.2, Table 2, Table S1 (crash flow); §4.6 blocks | `outputs/step5/revision_crash_flow.csv`, `revision_crash_flow.json` |
| §3.4, Appendix B (Divvy endpoints) | `outputs/step5/revision_divvy_endpoints.json` |
| Tables 5, S16, S17 (revision checks, common sites) | `outputs/step5/revision_*.csv`, `revision_common_network.csv` |
| Tables 5, S16 (bootstrap block size) | `outputs/step5/block_size_sensitivity.csv` |
| Table 5, Appendix B (routing-fallback audit) | `outputs/step5/routing_fallback_*`, `outputs/dated2023/routing_fallback_*`, `outputs/log_24.txt` |
| Section 5.3, Appendix D (EB decomposition, SPF-fill benchmark) | `outputs/step5/spf_fill_benchmark.csv`, `outputs/log_25.txt` |
| Tables 5, S16 (network dated 31 Dec 2023) | `outputs/dated2023/validation_historical.csv`, `dated_vs_primary.csv`, `dated_vs_primary_meta.json` |
| Appendix E (earlier analyses) | `outputs/step2/`, `outputs/step3/`, `outputs/step4/` |

`INPUT_MANIFEST.csv` lists every input file with its source, dataset identifier, terms, size and SHA-256 checksum,
so a fresh download can be checked against the files used here; a mismatch means the source has changed since the
study extract. Raw and processed data are not stored in this repository. The Divvy monthly trip files are not
redistributed (Divvy Data License Agreement); download them from https://divvybikes.com/system-data.

Optional: set `SOCRATA_APP_TOKEN` in the environment to raise the Chicago Data Portal rate limit.

---

# Chicago bicycle safety: Step 1 data and GIS pipeline

This folder upgrades the CRP 514 term paper's data (5,778 CYCLANDS records, 4,000 ft grid, no
exposure) into a reproducible, exposure-aware GIS database for a journal paper.

## Run it

```bash
cd Q1_extension/scripts
../.venv/bin/python 01_download_crashes.py   # Chicago crashes, people, vehicles (2018-2025)
../.venv/bin/python 02_download_gis_layers.py  # boundary, bike routes 2019-2025, CTA, IDOT AADT, OSM
../.venv/bin/python 03_build_network.py      # attributed street network (segments + intersections)
../.venv/bin/python 04_divvy_exposure.py     # route Divvy trips -> trips/year on every segment
../.venv/bin/python 05_integrate_gis.py      # snap crashes, add context, build units, write GeoPackage
../.venv/bin/python 06_quicklook_maps.py     # check maps in outputs/maps
```

Settings (years, snapping distances, grid sizes, routing preferences) are all in
`scripts/config.py`. Downloads are cached, so a rerun only rebuilds what changed. To recreate
the environment: `uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python
geopandas pyogrio pyproj shapely osmnx networkx igraph h3 requests pandas pyarrow matplotlib
tqdm scipy mapclassify`.

## Main output: `data/processed/chicago_bike_safety.gpkg` (EPSG:3435, feet)

Open it in QGIS or ArcGIS Pro. Layers:

| Layer | One row per | Use in the paper |
|---|---|---|
| `crashes` | bicycle crash (points) | severity model (ML + SHAP), point-pattern analysis, network KDE |
| `segments` | street segment (lines) | crash-frequency model with exposure offset, network hotspots |
| `intersections` | junction (points) | intersection frequency model |
| `grid_500ft` ... `grid_4000ft` | square cell | MAUP / scale sensitivity; 4000 ft reproduces the term paper |
| `h3_r8`, `h3_r9` | hexagon | Gi* / Local Moran's I on counts **and** rates; Bayesian spatial models |
| `bike_routes_history` | bike route in a City snapshot | facility in force at the crash date |
| `divvy_station_activity` | Divvy station | exposure check |
| `transit_stops`, `aadt`, `traffic_signals` | feature | context layers |
| `boundary` | City of Chicago | map frame |

The same tables are also saved as parquet files in `data/processed/` for Python or R modelling.
Every crash has the ids of its segment, intersection, grid cells and hexagons, so results can
be moved between the ML model and the spatial units.

## Key variables in `crashes`

- **Outcome:** `kabco` (cyclist's worst injury, K/A/B/C/O), `y_ka` (fatal or serious), `y_injury`
  (any injury). Columns starting `outcome_` describe the crash after it happened. **Never use
  them as predictors**, because they would leak the answer.
- **Crash:** time, `time_period`, lighting, weather, surface, traffic control, contributory
  causes, `dooring_i`, `hit_and_run_i`, `report_type`.
- **Cyclist / driver / vehicle:** `cyc_age`, `cyc_sex`, `cyc_helmet`, `cyc_pedpedal_location`
  (e.g. in bike lane), `drv_*`, `veh_type`, `veh_maneuver`, `heavy_vehicle`, `parked_vehicle_involved`.
- **GIS context:** `location_type` (intersection or segment, from geometry), `net_*` (road class,
  lanes, speed, AADT, transit, POIs, distance to the Loop), `net_divvy_trips_yr` and
  `net_divvy_trips_period` (exposure at the time of day of the crash), `bike_facility_at_crash`
  (City snapshot valid on the crash date), `int_*` (legs, signal, stop sign, crossing).

## Step 1 results (run of 12 Dec 2026)

| Item | Value |
|---|---|
| Bicycle crashes 2018-2025 | 15,360 (CYCLANDS term-paper sample: 5,778), 15,334 geocoded (99.8%) |
| Cyclist severity | K 34, A 1,337, B 7,595, C 1,951, O 4,415; fatal or serious (KA) = 8.9% |
| Location (GIS) | 9,550 intersection, 5,759 segment, 25 unmatched |
| Police intersection flag "Y" that GIS also puts at a junction | 85% |
| Street network | 96,662 street/trail segments (4,282 mi), 28,180 junctions, 4,454 signalised |
| Bike facilities (current) | 146 mi off-street, 85 protected, 121 buffered, 148 painted, 85 greenway, 48 shared |
| Exposure | 7.4 M docked Divvy trips (2024-25) routed, about 6.6 M bike-miles/yr |
| Motor-vehicle AADT | on 96% of arterials (only 20% of all segments) |
| Areal units | 500 ft: 26,664 cells; 1,000 ft: 6,866; 2,000 ft: 1,802; 4,000 ft: 498; H3 r8: 898; H3 r9: 6,053 |

First diagnostics (H3 r8):
- Crash counts are strongly rank-correlated with Divvy exposure (Spearman 0.81). Count hotspots
  therefore largely show where people ride, which supports the exposure-adjusted framing.
- The top 10% of hexagons by count and the top 10% by raw rate do not overlap at all
  (Jaccard 0.00). Part of this is real, but raw rates are unstable where exposure is small, so
  only report it after empirical Bayes or Bayesian smoothing.
- Divvy gives usable exposure for only about 230 of 826 street hexagons. Most of the South and
  West Sides have too little bike-share use, which is itself an equity finding. A second exposure
  source (Strava Metro, counts, or a modelled cycling-demand surface) is needed there.
- Raw share of KA by bike facility at the time of the crash: none 9.5%, buffered 9.2%,
  painted 7.9%, off-street 7.6%, shared 7.5%, protected 7.1%, greenway 7.0%. This is descriptive
  only and is not yet adjusted for anything.

## Method notes to report in the paper

1. **Crash selection:** any crash with a person of type BICYCLE, or first crash type PEDALCYCLIST.
   Years 2018-2025 only: before late 2017 the Chicago Police Department was still rolling out
   electronic reporting, which is likely why "year" was a top SHAP feature in the term paper.
2. **Snapping:** within 75 ft of a junction counts as an intersection crash; otherwise the crash
   goes to the nearest segment within 200 ft. `outputs/qa_summary.json` compares this with the
   police `intersection_related_i` flag. Test 50/100/150 ft in a sensitivity analysis.
3. **Exposure:** docked Divvy trips are routed on a cyclist-preference cost (`FACILITY_COST` in
   `config.py`). Divvy riders are not a random sample of cyclists (the Loop and North Side are
   over-represented), so present it as an exposure *proxy*, and if possible validate or replace it
   with Strava Metro (free for research, by application) or bike counts.
4. **Bike facilities over time:** five City snapshots (valid from 2020-02, 2021-01, 2021-11,
   2022-12 and current). The earliest snapshot is also used for 2018-2019, so lanes built in those
   years are assigned slightly early. Off-street trails come from OSM.
5. **Motor-vehicle volume:** IDOT 2023 AADT, matched to segments within 60 ft and 30 degrees.
   Most local streets have no AADT, so use road class or impute.
6. **Rates:** `crashes_per_m_bikemi` is left empty where exposure is below 1,000 bike-miles/yr.
   Use empirical Bayes or a Bayesian spatial model (e.g. BYM2) for the final risk estimates
   instead of raw rates.

## Data sources

- Chicago Data Portal: Traffic Crashes (Crashes `85ca-t3if`, People `u6pd-qa9d`, Vehicles
  `68nd-jvt3`); Bike Routes (`hvv9-38ut` and deprecated snapshots `auur-f9g5`, `ard8-rcb7`,
  `8ec2-eaj2`, `9saw-v2cz`); City boundary `qqq8-j68g`; Divvy stations `bbyy-e7gq`.
- Divvy trip data (Lyft / City of Chicago, Divvy Data License Agreement).
- CTA GTFS feed; Illinois DOT AADT (AADT_Historical feature service).
- OpenStreetMap contributors (ODbL), via OSMnx (Boeing, 2025).

---

# Step 2: severity and frequency models (run of 12 Dec 2026)

```bash
cd Q1_extension/scripts
../.venv/bin/python 07_severity_model.py         # crash-level KA / any-injury models + SHAP
../.venv/bin/python 07b_severity_robustness.py   # on-scene reports only
../.venv/bin/python 08_frequency_model.py        # segment + intersection NB / XGBoost-Poisson + EB screening
../.venv/bin/python 09_step2_gis_outputs.py      # results back into the GeoPackage + maps
```
XGBoost on macOS needs `brew install libomp`. Tables and figures are in `outputs/step2/`, maps in
`outputs/step2/maps/`.

**New GeoPackage layers:**
- `crashes_severity`: predicted P(KA) from spatial CV and SHAP of the GIS variables for every crash.
- `h3_r8_severity`: observed vs predicted KA share and mean SHAP per hexagon.
- `segments_screening` and `intersections_screening`: observed crashes, NB expected crashes,
  Empirical Bayes estimate, PSI (excess) and rank for every site.
- `h3_r8_screening`: the same screening results summed per hexagon.

## A. Injury severity (crash level, 15,307 crashes)

Outcome: the cyclist's worst injury. **Primary: fatal or serious (KA, 8.9%).** Secondary: any
injury (71.2%), which is the corrected version of the term-paper target.

Leakage removed before modelling:
- outcome fields
- `report_type`
- driver BAC test
- the raw `physical_condition` field, because its code "REMOVED BY EMS" (31% KA) records the
  outcome. It is replaced by alcohol/drug impairment flags.

| KA (fatal/serious) | ROC-AUC [95% CI] | PR-AUC (baseline 0.089) |
|---|---|---|
| Logistic, police + GIS, spatial CV | 0.651 [0.635-0.666] | 0.167 |
| XGBoost, police only, spatial CV | 0.675 [0.661-0.688] | 0.170 |
| XGBoost, police + GIS, spatial CV | 0.669 [0.654-0.683] | 0.167 |
| XGBoost, police + GIS, test 2024-25 | 0.673 [0.645-0.699] | 0.135 |
| XGBoost, police + GIS, spatial CV, on-scene reports only | 0.628 [0.610-0.645] | 0.173 (baseline 0.104) |

Any injury: ROC 0.748 in spatial CV and 0.764 on 2024-25, **but 0.667 with on-scene reports only**.
Much of that skill is the model recognising desk reports, not injury risk, so it should not be the
headline result.

What it means:
- Severity is only moderately predictable from police reports (ROC about 0.63-0.69). Say so
  honestly; the term paper's 0.59 came from a mis-defined target.
- Random and spatial CV give almost the same results, so spatial leakage is not the problem for
  severity.
- **GIS context adds nothing measurable to severity prediction.** Severity is driven by who was
  hit and how: cyclist age, impairment, where the cyclist was, vehicle manoeuvre and point of
  contact. Of the GIS variables, distance to the Loop ranks third overall: crashes far from
  downtown are more often severe, consistent with higher speeds.

## B. Crash frequency (where crashes happen, 2023-2025)

Segments: 95,914 sites, 2,654 crashes. Intersections: 28,180 sites, 4,151 crashes. Every NB fit
converged.

| Spatial 5-fold CV | Segments: deviance | Segments: top-5% capture | Intersections: deviance | Intersections: top-5% capture |
|---|---|---|---|---|
| NB, exposure only | 0.160 | 42.7% | 0.492 | 29.4% |
| NB, full | 0.153 | 46.8% | 0.467 | 29.7% |
| XGBoost-Poisson | **0.149** | **47.1%** | **0.456** | **30.4%** |

**Site consistency test** (rank sites with 2023-24 data, then measure the share of 2025 crashes on
the top 5% of sites):

| Ranking | Segments | Intersections |
|---|---|---|
| Raw count | 48.0% | 29.0% |
| NB prediction | 46.9% | 29.5% |
| **Empirical Bayes** | **48.7%** | **31.9%** |
| PSI excess | 23.1% | 28.2% |

Empirical Bayes ranks future crash sites best. PSI ranks *excess* risk, so it is meant for
choosing where to treat, not for predicting volume.

Main NB associations (incidence-rate ratios; associations, not causal effects):
- **Safety in numbers:** the bike-volume elasticity is 0.15 on segments and 0.16 at
  intersections (0.20 and 0.19 inside the Divvy service area). Crashes grow far more slowly than
  cycling volume.
- **Motor-vehicle volume:** log-AADT IRR 1.37 on segments and 1.43 at intersections.
- **Bike facilities (segments, vs no facility):**
  - protected: 0.71 (significant)
  - buffered: about 1.0 (not significant)
  - painted: 1.52 (significant)
  - greenway: 2.48 (significant)

  The painted and greenway results probably reflect exposure the Divvy proxy misses (local riders
  choose these routes) or crashes at arterial crossings. Check them with Strava data or a
  before/after design.
- **Intersections:** 4 legs 1.78; 5 or more legs 2.08; signal 1.27; marked crossing 3.99 (a proxy
  for pedestrian activity); bus stop within 250 ft 1.13 per stop.
- **One-way segments** have an IRR of 0.50. Part of this is a digitising artifact: divided roads
  appear as two one-way carriageways that share one road's crashes.
- **Residual spatial autocorrelation** (Moran's I, k = 8) is small but significant: 0.011 on
  segments and 0.039 at intersections. A spatial random effect (BYM2) in Step 3 is justified,
  mostly for intersections.

## C. Results linked back to GIS

- Count hotspots and Empirical-Bayes excess (PSI) hotspots overlap only partly: Jaccard 0.38 for
  the top 10% of H3 r8 hexagons.
- The Loop and the Lakefront have **fewer** crashes than their exposure predicts. Parts of the
  Northwest Side (Milwaukee, Elston, Lincoln Square area) and some South Side hexagons have
  **more**. This is the central GIS result the term paper could not show.
- The top 1% of segments and intersections by PSI are mapped in
  `f2_network_screening_top1pct.png`. These are the field-audit list.

## Open issues for Step 3
1. A second exposure source for the South and West Sides (Strava Metro application, or a
   modelled demand surface).
2. BYM2 / CAR spatial random effects for intersections; GeoShapley or MGWR to test whether
   effects really vary across the city. The current SHAP maps are descriptive only.
3. Sensitivity checks: 50/100/150 ft intersection radius; 2018-2025 window with facility
   snapshots; on-scene-only severity as the main specification or a robustness check.

---

# Step 3: spatial models, hotspots, spatially varying effects, sensitivity

Run order (after Steps 1–2):

```
EXPOSURE_VARIANT=shortest python 04_divvy_exposure.py   # alternative exposure for 13
python 10_bayes_spatial.py intersections segments     # ~45 min, 4 chains (nutpie)
python 11_hotspots.py                                  # ~2 min
python 12_geoshapley.py intersections segments         # ~15 min (values cached in .npz)
python 13_sensitivity.py                               # ~2 min
python 14_step3_maps.py                                # BYM2 and corridor maps
```

Maps in `outputs/step3/maps/`:
- `b1_bym2_relative_risk.png`: area relative risk and P(RR > 1), both site types
- `b2_network_hot_corridors.png`: network hotspots and the top 15 corridors
- `h1_gi_count_vs_sir_{grid_4000ft,h3_r8}.png`: term-paper count hotspots vs risk hotspots
- `h2_scale_agreement_kappa.png`: agreement of hotspot membership across six scales
- `g1_geoshapley_{intersections,segments}.png`: intrinsic location effect and SVCs

Outputs: `outputs/step3/` (tables, JSON, maps in `outputs/step3/maps/`). New GeoPackage layers:

| Layer | Content |
|---|---|
| `h3_r8_bym2_intersections`, `h3_r8_bym2_segments` | posterior relative risk of each hexagon after design and exposure, P(RR > 1), hot/cold class |
| `intersections_bayes`, `segments_bayes` | site-level mu, Bayesian EB, PSI for the non-spatial and BYM2 models |
| `hotspots_grid_{500,1000,2000,4000}ft`, `hotspots_h3_r8`, `hotspots_h3_r9` | Gi* and LISA (FDR) on counts and on EB observed/expected |
| `segments_network_gi`, `intersections_network_gi` | network Gi* on the site EB ratio (network contiguity) |
| `hot_corridors` | contiguous hot segments merged into corridors ≥ 1,000 ft, ranked by excess crashes |
| `geoshapley_intersections`, `geoshapley_segments` | intrinsic location effect and spatially varying coefficients for 3,000 sampled sites |

## A. Bayesian NB with BYM2 hexagon effects (`10_bayes_spatial.py`)

- Model: NB2 with log length/years offset; standardised covariates; BYM2 effect on H3 r8
  hexagons (scaled ICAR + iid, Riebler et al. 2016; weakly informative priors: sigma ~ HalfNormal(1),
  rho ~ Beta(0.5, 0.5)); nutpie NUTS, 4 chains.
- **Spatial confounding:** distance to the Loop did not mix with the BYM2 term (ESS 17), so the
  spatial model leaves that smooth trend to the hexagon effect. The iid part uses a sum-to-zero
  constraint so it does not compete with the intercept.
- **Intersections** (28,180 sites, 839 hexagons):
  - Fit improves clearly: elpd_loo −9,716 (non-spatial) → −9,484 (BYM2), a gain of ~230
    with paired SE 22 (`bayes_intersections_loo_compare.csv`), i.e. ~10 SE: decisive.
  - Residual Moran's I falls from 0.039 to 0.010.
  - sigma 0.65; rho 0.96, so almost all the between-hexagon variation is spatially structured.
  - Mixing: regression coefficients R-hat ≤ 1.007; the mapped hexagon effect `b` max R-hat
    1.012, min ESS 429 (99% of hexagons R-hat < 1.01). rho and sigma mix slowly (ESS 33–127),
    a known BYM2 behaviour when rho is near 1; it does not affect the mapped risk.
  - 181 hexagons are "hot" (P(RR > 1) ≥ 0.95) and 46 "cold".
  - Design IRRs are stable after the spatial effect: legs_4 1.75, legs_5+ 2.07, signal 1.44,
    marked crossing 3.27, bus stop 1.12, log AADT 1.34, bike-volume elasticity 0.13
    (0.16 non-spatial).
- **Segments** (95,914 sites, 865 hexagons):
  - elpd_loo −9,362 → −9,038 with BYM2, a gain of ~320 (paired SE 27): decisive.
  - Residual Moran's I falls from 0.011 (p = 0.01) to 0.001 (p = 0.22, no longer significant).
  - sigma 0.84; rho 0.96. 211 hexagons hot, 125 cold.
  - Mixing is weaker than for intersections: hexagon effect max R-hat 1.031, min ESS 181,
    90% of hexagons R-hat < 1.01; road-class coefficients ESS 156–258. **Rerun with
    1,000 draws per chain before the final paper** (~1 h).
  - IRRs after the spatial effect (vs non-spatial): protected 0.73 [0.58–0.91] (0.70),
    painted 1.50 (1.47), greenway 1.92 (2.55), off-street 1.83 (1.42), buffered 1.11 (1.04),
    log AADT 1.33 (1.52), points of interest 1.49 (1.63), one-way 0.61 (0.52).
  - The bike-volume elasticity falls from 0.16 to 0.10, and the "no Divvy data" penalty
    disappears (1.27 → 1.02): the hexagon effect absorbs the exposure that Divvy misses. This
    supports reading the area-level risk surface as partly unmeasured exposure.

## B. Hotspots redone (`11_hotspots.py`)

Gi* and Local Moran's I (999 permutations) with Benjamini–Hochberg FDR (q = 0.05), on six units:
4 square grids and H3 r8/r9.

| Unit | Count hotspots p<.05 → FDR | Risk (EB O/E) hotspots FDR | Jaccard count vs risk |
|---|---|---|---|
| grid 500 ft | 1,536 → 863 | 0 | 0.00 |
| grid 1000 ft | 585 → 271 | 98 | 0.07 |
| grid 2000 ft | 219 → 148 | 95 | 0.07 |
| grid 4000 ft (term paper) | 66 → 49 | 53 | 0.05 |
| H3 r8 | 88 → 62 | 39 | 0.00 |
| H3 r9 | 450 → 187 | 86 | 0.05 |

- **The count hotspots and the risk hotspots are almost entirely different places** (Jaccard
  ≤ 0.07 at every scale). Counts point to the North Side lakefront (Lincoln Park, Lakeview, the
  Near North), where most cycling happens. Risk (crashes beyond what exposure and design predict)
  points to the Northwest Side (Milwaukee/Elston corridor, Irving Park, Albany Park) and the Far
  North (Rogers Park, Edgewater). The South Side count coldspots are mostly low exposure.
- FDR removes 30–55% of the hotspots that pass p < 0.05. The term paper's uncorrected map
  overstates the hotspot area.
- **Scale (MAUP):** crash-level agreement of hotspot membership across scales is moderate for
  counts (Cohen's kappa 0.53–0.85) but low for risk (0.13–0.57). At 500 ft no risk cell survives
  FDR: cells are too sparse. Risk hotspots should be reported at 2,000 ft / H3 r8 or on the
  network, not on fine grids.
- **Network Gi\*** (analytical p-values, because permutation p-values cannot pass FDR with
  ~10^5 tests): 2,310 hot segments (85 mi) and 642 hot intersections. Merged into 119 corridors
  ≥ 1,000 ft. Top corridors by excess crashes: North Milwaukee Ave (two stretches, excess 14.7
  and 10.0 crashes in 2023–25), North Halsted St, North Lincoln Ave, North Clark St (1.2 mi),
  North Wells St, the Lakefront Trail (1.6 mi), West Diversey Pkwy.

## C. Do effects vary across the city? (`12_geoshapley.py`)

XGBoost-Poisson frequency model with site coordinates, explained with the exact tree-path
GeoShapley explainer (Li 2024) on 3,000 random sites per type. Spatially varying coefficients
(SVC) = GWR-smoothed slope of (primary + location interaction) on the feature, with a minimum
bandwidth of 100 neighbours; coefficients whose bandwidth sits at that floor are not credible
evidence of geographic variation.

- **Location adds little predictive information:** spatial-CV Poisson deviance 0.460 → 0.453
  (intersections) and 0.151 → 0.147 (segments) when coordinates are added.
- **But the intrinsic location effect is large:** mean |GEO| 0.29 (intersections) and 0.53
  (segments) on the log-rate scale, comparable with the top features. Its map is a north–south
  gradient: positive on the North and Northwest Sides, strongly negative on the South Side. The
  likeliest reading is **exposure that Divvy does not measure** (Divvy is sparse on the South
  Side), not that the South Side is safer. This is the main reason a second exposure source is
  needed.
- Location × feature interactions are 10–24% of each feature's main effect for the main
  variables: modest non-stationarity.
- Bike-volume coefficient at intersections (bandwidth 126, above the floor): 0.08–0.15
  (5th–95th percentile), highest on the Far North Side and the Northwest Side, lowest on the
  South-East Side. Points of interest at intersections (bandwidth 124): 0.05–0.19.
- AADT and bus stops (intersections) and all segment SVCs choose the minimum bandwidth: their
  local variation is not distinguishable from the tree model's non-linearity. Report these as
  global effects.

## D. Sensitivity (`13_sensitivity.py`)

**Intersection radius** (crash counted at a junction if within R ft):

| R | Segment crashes | Int. crashes | Top-1% Jaccard vs 75 ft (seg / int) | Protected IRR | Signal IRR |
|---|---|---|---|---|---|
| 50 | 3,972 | 2,833 | 0.64 / 0.51 | 0.73 [0.60–0.88] | 1.37 |
| 75 (base) | 2,654 | 4,151 | 1 / 1 | 0.70 [0.55–0.88] | 1.27 |
| 100 | 2,156 | 4,649 | 0.71 / 0.70 | 0.69 [0.54–0.89] | 1.23 |
| 150 | 1,267 | 5,538 | 0.33 / 0.52 | 0.87 [0.64–1.19] | 1.18 |

Elasticities and AADT IRRs barely move. The screening lists are sensitive to the radius, so the
paper should report the field-audit list as sites that are top-ranked at both 75 and 100 ft.

**Exposure routing:** plain shortest paths instead of cyclist-preference routing spread trips
over 41% of segments (vs 29%). Elasticities rise slightly (0.19 / 0.21), facility IRRs are
stable (protected 0.71), and the top-1% lists agree well (Jaccard 0.85 segments, 0.77
intersections).

**2018–2025 segment-year panel with time-varying facilities** (767,312 segment-years, 5,754
crashes; 7,418 segments changed facility):

| Facility | C1 pooled NB, year FE | C2 within-segment (FE Poisson) | Segments identifying C2 |
|---|---|---|---|
| protected | 0.61 [0.51–0.73] | 1.37 [0.95–1.97] | 106 |
| buffered | 1.04 [0.94–1.15] | 0.96 [0.65–1.42] | 98 |
| painted | 1.41 [1.29–1.54] | 1.24 [1.00–1.54] | 335 |
| greenway | 2.48 [2.00–3.09] | 1.32 [0.92–1.90] | 124 |
| shared | 1.25 [1.08–1.44] | 0.92 [0.67–1.27] | 159 |

**This is the most important caveat of the study.** The cross-sectional "protective" effect of
protected lanes (0.61–0.71) does not survive the within-segment comparison (1.37, not
significant). Two explanations, both likely:

1. Selection: protected lanes were built on streets that were already safer per cyclist.
2. Induced demand: new lanes attract cyclists, and the panel has no time-varying exposure
   (Divvy trip data are used only for 2024–25), so more crashes after construction may simply
   be more riders.

The paper must present facility IRRs as associations and use the panel result to say so. A
before/after study with time-varying exposure (Divvy 2018–2025, the Chicago bike counters) is
the way to settle it.

## Open issues after Step 3
1. Second exposure source for the South and West Sides (Strava Metro, or a demand model);
   it would test the GEO-effect reading above.
2. Time-varying Divvy exposure 2018–2025 for the facility panel.
3. Decide the headline unit: network corridors + BYM2 hexagons; drop fine-grid risk maps.
4. Write-up: on-scene-only severity as the main severity specification.

---

# Step 4: composite severe-crash risk index and validation (`15_composite_risk.py`)

```
python 15_composite_risk.py      # ~3 min
```

Outputs: `outputs/step4/` (`validation_out_of_time.csv`, `validation_vision_zero.csv`,
`priority_list_top25.csv`, `composite_meta.json`, maps in `outputs/step4/maps/`). GeoPackage layers:
`risk_index_intersections`, `risk_index_segments` (all index components, rank, top-1%/5% flags),
`risk_corridors` (top-5% segment miles merged by street), `vz_cyclist_fatalities` (2024 onward).

## Index

Expected KA crashes per site per year = **EB crash frequency** x **EB share of crashes that are KA**.

- Frequency: NB on design + exposure fitted to 2018–2023 crashes, combined with the site's own
  count by Empirical Bayes (HSM).
- Severity share: a logistic prior from site attributes (KA share 5–17% across sites), combined with
  the site's own KA record through a beta-binomial prior. **The estimated prior strength runs to
  infinity (likelihood ratio vs no site heterogeneity = 0):** once site attributes are known, a
  site's own KA history adds nothing. Severity varies with the attributes (arterial, traffic,
  speed proxies), not with unexplained site effects. This matches Step 2.
- Segments are ranked **per mile** and compared at an equal **mileage** budget (top 5% of
  network miles). Ranking whole segments by site count favours long segments (377 vs 261 miles
  in the "top 5%"), which inflated EB's apparent advantage before this correction.

## Out-of-time validation

Everything fitted on 2018–2023; scored on 2024–2025 crashes (230 KA + 2,931 all at
intersections; 127 KA + 1,910 all on segments). Share of test crashes captured by the top 5%;
95% intervals by bootstrap over H3 r7 blocks.

| Ranking | Int. KA | Int. all | Seg. KA | Seg. all |
|---|---|---|---|---|
| raw count | 28.3% | 31.3% | 36.2% | 35.6% |
| raw KA count | 30.0% | 29.0% | 36.2% | 35.6% |
| 4,000 ft grid count (term paper) | 20.4% | 19.8% | 14.2% | 24.0% |
| design + exposure (NB) | 29.6% | 30.9% | 43.3% | 43.7% |
| **EB frequency** | **35.2%** | **36.0%** | 44.9% | **49.0%** |
| EB on KA counts | 29.1% | 31.2% | 42.5% | 44.4% |
| **composite (EB freq x KA share)** | 33.0% | 35.3% | **47.2%** | 47.4% |

Paired differences (EB frequency minus the other ranking, 95% block-bootstrap CI):

- **EB vs raw count:**
  - intersections: +7.0 points KA [+0.9, +14.0], +4.6 all [+2.0, +7.3]
  - segments: +8.7 KA [−0.8, +17.2], +13.4 all [+9.1, +16.9]
- **EB vs the term paper's 4,000 ft grid:** +15 to +31 points, all significant. The grid is the
  weakest method in every comparison.
- **EB vs composite:** not different (CIs span 0 in all four cells). The composite gives the
  same ranking quality in units of severe crashes, which is what an agency budgets for.
- **Direct EB on KA counts** is worse than EB frequency x KA share: KA counts are too sparse to
  rank sites on their own.

## External check: Vision Zero cyclist fatalities

The City's Vision Zero list (independent curation, `gzaz-isa6`) has 51 cyclist deaths since
2019 and 10 since 2024 (all snapped to a site). Within the top 5%, the composite, EB and raw
count each contain 4 of the 10; the grid contains 2. With n = 10 this cannot separate methods
(exact 95% CI for 4/10: 12–74%). Report it as descriptive only. Several deaths fall on the South
and West Sides outside the top 5%, the same areas where the Divvy exposure data are thin.

The City's 43 High Crash Corridors and 8 High Crash Areas (Vision Zero Action Plan 2017; HCC
Framework Plan 2018) are not published as GIS layers, and the PDFs could not be read
automatically from this environment. Comparing the risk corridors with them needs the plan PDF
(or the corridor list) supplied locally.

## Priority list (`priority_list_top25.csv`)

Top intersections, by expected KA crashes per year, include:
- Lincoln / Fullerton / Halsted
- Cortland / Ashland
- Milwaukee / North Ave
- Fullerton / Milwaukee
- Milwaukee / Chicago
- Milwaukee / Division
- Halsted / Hubbard
- Halsted / Grand / Milwaukee

Top corridors (`risk_corridors`): North Clark St (2.8 mi, 0.83 expected KA/yr), North Milwaukee
Ave (0.85 mi), North Halsted St (two stretches), North Damen Ave, North Wells St, North Lincoln
Ave, and West Belmont Ave.

## What Step 4 means for the paper

1. The defensible, validated contribution is **exposure-adjusted EB network screening**. Out of
   time, it captures 7–13 points more future crashes than count hotspots, and 15–31 points more
   than the term paper's grid.
2. A severity layer can be added without losing ranking quality. But severity comes from site
   attributes, not from unexplained "dangerous places". This is a substantive finding, not a
   failure.
3. Limitations to state:
   - Divvy exposure is from 2024–25 and is applied to the 2018–23 fit.
   - Facilities are current, not year-specific, in this index.
   - n = 10 for the Vision Zero check.
   - The HCC comparison is still pending.
