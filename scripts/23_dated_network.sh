#!/bin/zsh
# Dated-network sensitivity (final revision): rerun the primary validation on the OpenStreetMap network
# as it stood at 31 Dec 2023 23:59:59 UTC (Overpass attic query), with the same screening rules.
#
# Usage, from the scripts folder after scripts 01-05 and 17 have run:
#   zsh 23_dated_network.sh /path/to/empty/work_folder
#
# The work folder receives its own data/ and outputs/ (config.py follows Q1_WORK_ROOT), so the primary
# files in this repository are not touched. Raw crash and Divvy files are linked, not copied.
# Inputs that still come from later dates: OSM signals, points of interest and CTA bus stops
# (December 2026 extracts in base_layers.gpkg), the IDOT 2023 AADT layer (release date unverified) and the
# crash extract (12 December 2026). Everything that depends on the street graph is rebuilt: segments and
# junctions, eligibility, crash assignment, facility matching, Divvy routing and both EB models.
set -euo pipefail
HERE=${0:A:h}
REPO=${HERE:h}
WORK=${1:?give an empty work folder}
PY=${PY:-$REPO/.venv/bin/python}
mkdir -p "$WORK/data/interim" "$WORK/data/processed" "$WORK/outputs"
[ -e "$WORK/data/raw" ] || ln -s "$REPO/data/raw" "$WORK/data/raw"
cp "$REPO/data/interim/base_layers.gpkg" "$REPO/data/interim/aadt_2023_raw.parquet" "$WORK/data/interim/"
export Q1_WORK_ROOT="$WORK"
cd "$HERE"
for s in 02d_dated_osm_graph 03_build_network 04_divvy_exposure 05_integrate_gis 17_historical_validation; do
  echo "== $s $(date +%T)"
  "$PY" $s.py > "$WORK/outputs/log_${s%%_*}.txt" 2>&1
done
# copy the comparison outputs back into the repository
mkdir -p "$REPO/outputs/dated2023"
cp "$WORK"/outputs/step5/{validation_historical.csv,tie_audit.csv,capture_curves.csv,radius_sensitivity.csv,exposure_coverage.csv,step5_meta.json} "$REPO/outputs/dated2023/"
for f in "$WORK"/outputs/log_*.txt; do sed "s#$WORK#<WORK_ROOT>#g" "$f" | grep -v 'routing origins' > "$REPO/outputs/dated2023/$(basename $f)"; done
"$PY" 23b_dated_network_compare.py
echo "done $(date +%T)"
