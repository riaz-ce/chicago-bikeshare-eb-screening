# Bicycle-crash network screening in Chicago: analysis code

Code for the manuscript "Does routed bike-share exposure improve bicycle-crash network screening in Chicago?"
(submitted to *Accident Analysis & Prevention*). The repository holds the analysis scripts, their settings, the pinned
Python environment, the run logs and the tabular outputs (CSV/JSON) behind every number in the paper. Input data are
not included; they are public and scripts 01-04 download them (see "Data sources" below).

## What is in this repository, and rerunning versus reproducing

| Available here | Not available here |
|---|---|
| analysis scripts 01-25 and settings (`scripts/`) | raw crash, GIS and Divvy files (`data/raw/`) |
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

## Data sources

- Chicago Data Portal: Traffic Crashes (Crashes `85ca-t3if`, People `u6pd-qa9d`, Vehicles
  `68nd-jvt3`); Bike Routes (`hvv9-38ut` and deprecated snapshots `auur-f9g5`, `ard8-rcb7`,
  `8ec2-eaj2`, `9saw-v2cz`); City boundary `qqq8-j68g`; Divvy stations `bbyy-e7gq`.
- Divvy trip data (Lyft / City of Chicago, Divvy Data License Agreement).
- CTA GTFS feed; Illinois DOT AADT (AADT_Historical feature service).
- OpenStreetMap contributors (ODbL), via OSMnx (Boeing, 2025).

## Development log and licence

`docs/development_log.md` is the working log of the earlier exploratory runs (Steps 1-4, December 2026), kept for
transparency; the analyses reported in Appendix E of the supplement come from it. Its numbers and notes were
written before the final analysis and are superseded by the manuscript and by the outputs listed above.

Code: MIT License (see `LICENSE`). Input data remain under their providers' terms (see "Data sources");
OpenStreetMap-derived outputs are subject to the ODbL.

