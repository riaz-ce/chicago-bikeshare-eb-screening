"""Step 1a - Download every police-reported crash involving a cyclist in Chicago.

Source: Chicago Data Portal, Traffic Crashes - Crashes / People / Vehicles (CPD, E-Crash).
A crash is a bicycle crash if (a) any person in it has PERSON_TYPE = 'BICYCLE', or
(b) FIRST_CRASH_TYPE = 'PEDALCYCLIST'. All people and vehicle units of those crashes are
kept so that the motor vehicle (type, manoeuvre) and the driver can be described too.

Outputs (data/raw): crashes.parquet, people.parquet, vehicles.parquet
"""
from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from config import CRASH_END, CRASH_START, DATASETS, RAW, log, socrata_csv

DATE_WHERE = f"crash_date between '{CRASH_START}T00:00:00' and '{CRASH_END}T23:59:59'"
CHUNK = 50  # crash ids per IN (...) query; keeps URLs < 8 kB


def by_ids(dataset: str, ids: list[str]) -> pd.DataFrame:
    chunks = [ids[i:i + CHUNK] for i in range(0, len(ids), CHUNK)]

    def fetch(chunk):
        quoted = ",".join(f"'{c}'" for c in chunk)
        return socrata_csv(dataset, where=f"crash_record_id in ({quoted})")

    with ThreadPoolExecutor(max_workers=4) as ex:
        frames = list(ex.map(fetch, chunks))
    return pd.concat(frames, ignore_index=True)


def main(force: bool = False) -> None:
    out = {k: RAW / f"{k}.parquet" for k in ("crashes", "people", "vehicles")}
    if all(p.exists() for p in out.values()) and not force:
        log("crash tables already downloaded (use --force to refresh)")
        return

    log("people: cyclists (PERSON_TYPE = BICYCLE)")
    cyclists = socrata_csv(DATASETS["people"], where=f"person_type='BICYCLE' AND {DATE_WHERE}")
    log(f"   {len(cyclists):,} cyclist person records")

    log("crashes: FIRST_CRASH_TYPE = PEDALCYCLIST")
    crashes = socrata_csv(DATASETS["crashes"], where=f"first_crash_type='PEDALCYCLIST' AND {DATE_WHERE}")
    log(f"   {len(crashes):,} crash records")

    ids = sorted(set(cyclists.crash_record_id) | set(crashes.crash_record_id))
    missing = sorted(set(ids) - set(crashes.crash_record_id))
    if missing:
        log(f"crashes: {len(missing):,} cyclist crashes coded with another first crash type")
        crashes = pd.concat([crashes, by_ids(DATASETS["crashes"], missing)], ignore_index=True)
    crashes = crashes.drop_duplicates("crash_record_id")

    log(f"people: all persons in {len(ids):,} bicycle crashes")
    people = by_ids(DATASETS["people"], ids).drop_duplicates("person_id")
    log(f"vehicles: all units in {len(ids):,} bicycle crashes")
    vehicles = by_ids(DATASETS["vehicles"], ids).drop_duplicates("crash_unit_id")

    for name, df in (("crashes", crashes), ("people", people), ("vehicles", vehicles)):
        df.to_parquet(out[name], index=False)
        log(f"saved {name}: {len(df):,} rows x {df.shape[1]} cols -> {out[name].name}")


if __name__ == "__main__":
    main(force="--force" in sys.argv)
