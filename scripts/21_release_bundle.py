"""Build a deposit-ready release bundle (Option C) for the AAP manuscript. Local only: nothing is uploaded.

Creates release_v1.0/ next to scripts/ with
  code/            scripts, requirements.txt, README.md
  outputs/         tabular outputs and run logs behind every table and figure (outputs/step*, logs)
  site_tables/     fitted/scored site tables (CSV) and the crash-record flow
  crash_extract/   Chicago Data Portal crash, people and vehicle tables as extracted on 12 Dec 2026
  figures/         figure files as submitted
  INPUT_MANIFEST.csv  every input file: source, identifier, local name, size, SHA-256, included or not and why
  RELEASE_NOTES.md
"""
import hashlib
import shutil
from pathlib import Path

import pandas as pd

from config import OUTPUTS, PROCESSED, RAW, ROOT

REL = ROOT / "release_v1.0"
FIG = OUTPUTS / "manuscript" / "AAP_revision_5" / "submission_figures"

SOURCES = [  # (glob under data/, source, identifier, licence/terms, include, reason)
    ("raw/crashes.parquet", "City of Chicago Data Portal, Traffic Crashes - Crashes", "85ca-t3if", "City of Chicago data portal terms of use", True, ""),
    ("raw/people.parquet", "City of Chicago Data Portal, Traffic Crashes - People", "u6pd-qa9d", "City of Chicago data portal terms of use", True, ""),
    ("raw/vehicles.parquet", "City of Chicago Data Portal, Traffic Crashes - Vehicles", "68nd-jvt3", "City of Chicago data portal terms of use", True, ""),
    ("raw/divvy/*.zip", "Divvy system data, monthly trip files (https://divvybikes.com/system-data)", "YYYYMM-divvy-tripdata.zip", "Divvy Data License Agreement", False,
     "Redistribution governed by the Divvy Data License Agreement; files are freely downloadable at source and verified by checksum"),
    ("interim/network.gpkg", "OpenStreetMap via Overpass/OSMnx, data timestamp 12 Dec 2026", "derived (script 03)", "ODbL, (c) OpenStreetMap contributors", False,
     "Derived layer rebuilt by scripts 02-03; large file"),
    ("interim/osm_bike.graphml", "OpenStreetMap via OSMnx, data timestamp 12 Dec 2026", "derived (script 03)", "ODbL, (c) OpenStreetMap contributors", False,
     "Derived routing graph rebuilt by script 03; large file"),
    ("interim/base_layers.gpkg", "City bike routes 9saw-v2cz and hvv9-38ut; CTA GTFS and rail stops 8pix-ypme; OSM POIs and signals", "derived (script 02)", "source terms (City of Chicago; CTA; ODbL)", False,
     "Derived layer rebuilt by script 02"),
    ("interim/aadt_2023_raw.parquet", "IDOT AADT_Historical feature service, 2023 layer", "AADT_Historical", "IDOT public data", False, "Rebuilt by script 02"),
]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    if REL.exists():
        shutil.rmtree(REL)
    for d in ("code/scripts", "outputs", "site_tables", "crash_extract", "figures"):
        (REL / d).mkdir(parents=True)
    rows = []
    for pat, src, ident, lic, inc, why in SOURCES:
        for p in sorted((ROOT / "data").glob(pat)):
            rows.append({"file": str(p.relative_to(ROOT / "data")), "source": src, "identifier": ident, "terms": lic,
                         "bytes": p.stat().st_size, "sha256": sha256(p), "included_in_release": inc, "reason_if_not_included": why})
            if inc:
                shutil.copy2(p, REL / "crash_extract" / p.name)
    pd.DataFrame(rows).to_csv(REL / "INPUT_MANIFEST.csv", index=False)

    for p in sorted((ROOT / "scripts").glob("*.py")):
        shutil.copy2(p, REL / "code" / "scripts" / p.name)
    for f in ("requirements.txt", "README.md"):
        shutil.copy2(ROOT / f, REL / "code" / f)
    for p in OUTPUTS.rglob("*"):
        rel = p.relative_to(OUTPUTS)
        if p.is_file() and rel.parts[0] not in ("manuscript", "maps") and "maps" not in rel.parts and p.suffix in (".csv", ".json", ".txt"):
            (REL / "outputs" / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, REL / "outputs" / rel)
    for s in ("intersections", "segments"):
        pd.read_parquet(PROCESSED / f"step5_scores_{s}.parquet").to_csv(REL / "site_tables" / f"step5_scores_{s}.csv", index=False)
    if FIG.exists():
        for p in FIG.iterdir():
            shutil.copy2(p, REL / "figures" / p.name)

    (REL / "RELEASE_NOTES.md").write_text(
        "# Release v1.0 - Does routed bike-share exposure improve bicycle-crash network screening in Chicago?\n\n"
        "Code, environment, input manifest and outputs supporting every table and figure of the manuscript and supplement.\n\n"
        "* `code/` - analysis scripts (run order in code/README.md and Supplementary Appendix C) and pinned `requirements.txt`.\n"
        "* `crash_extract/` - Chicago Data Portal crash, people and vehicle tables as extracted on 12 December 2026; later\n"
        "  extracts may differ because the City amends records.\n"
        "* `site_tables/` - fitted and scored site tables (training and holdout counts, Divvy exposure, SPF and EB scores).\n"
        "* `outputs/` - tabular outputs and run logs (step2-step5), including the crash flow (revision_crash_flow.*).\n"
        "* `figures/` - figure files as submitted.\n"
        "* `INPUT_MANIFEST.csv` - every input with source, identifier, terms, size and SHA-256.\n\n"
        "Not redistributed: Divvy monthly trip files (governed by the Divvy Data License Agreement; download from\n"
        "https://divvybikes.com/system-data and verify against the manifest checksums), and derived GIS layers that\n"
        "scripts 02-05 rebuild from public sources. OpenStreetMap data (c) OpenStreetMap contributors, ODbL.\n")
    n = sum(1 for _ in REL.rglob("*") if _.is_file())
    size = sum(p.stat().st_size for p in REL.rglob("*") if p.is_file()) / 1e6
    print(f"release_v1.0: {n} files, {size:.1f} MB; manifest rows {len(rows)}")


if __name__ == "__main__":
    main()
