"""2023 Divvy endpoint check for the AAP manuscript (Section 3.4, Appendix B).

Splits the 1,487,548 excluded 2023 trip records into endpoint and duration reasons, and
measures the coordinate precision of endpoints without a docking station (number of decimal
places and distinct coordinate pairs). Read-only. Output: outputs/step5/revision_divvy_endpoints.json
"""
import json
import zipfile

import numpy as np
import pandas as pd

from config import OUTPUTS, RAW


def decimals(x: pd.Series) -> pd.Series:
    s = x.dropna().map(lambda v: repr(float(v)))
    return s.str.split(".").str[1].str.rstrip("0").str.len()


def main() -> None:
    frames = []
    for m in range(1, 13):
        with zipfile.ZipFile(RAW / "divvy" / f"2023{m:02d}-divvy-tripdata.zip") as z:
            name = next(n for n in z.namelist() if n.endswith(".csv") and not n.startswith("__MACOSX"))
            frames.append(pd.read_csv(z.open(name), usecols=["rideable_type", "started_at", "ended_at", "start_station_id",
                                                              "end_station_id", "start_lat", "start_lng", "end_lat", "end_lng"],
                                      dtype={"start_station_id": str, "end_station_id": str}))
    t = pd.concat(frames, ignore_index=True)
    dur = (pd.to_datetime(t.ended_at, format="mixed") - pd.to_datetime(t.started_at, format="mixed")).dt.total_seconds() / 60
    both = t.start_station_id.notna() & t.end_station_id.notna()
    okdur = dur.between(1, 180)
    no_start, no_end = t.start_station_id.isna(), t.end_station_id.isna()
    out = {"trips_2023": len(t), "kept_both_docks_1_180": int((both & okdur).sum()),
           "excluded_total": int((~(both & okdur)).sum()),
           "excluded_missing_dock_only": int((~both & okdur).sum()),
           "excluded_duration_only": int((both & ~okdur).sum()),
           "excluded_both_reasons": int((~both & ~okdur).sum()),
           "missing_any_dock": int((~both).sum()), "missing_both_docks": int((no_start & no_end).sum()),
           "missing_dock_by_rideable_type": t.loc[~both, "rideable_type"].value_counts().to_dict(),
           "missing_dock_missing_coords": int(t.loc[~both, ["start_lat", "end_lat"]].isna().any(axis=1).sum())}
    prec = {}
    for side, miss in (("start", no_start), ("end", no_end)):
        for tag, sel in (("without_dock", miss), ("with_dock", ~miss)):
            d = decimals(t.loc[sel, f"{side}_lat"])
            prec[f"{side}_{tag}"] = {"n": int(sel.sum()), "share_le_2_decimals": float((d <= 2).mean()),
                                     "median_decimals": float(d.median()),
                                     "distinct_coordinate_pairs": int(t.loc[sel, [f"{side}_lat", f"{side}_lng"]].dropna().drop_duplicates().shape[0])}
    out["latitude_precision"] = prec
    out["note"] = "0.01 degree of latitude is about 1.1 km (3,640 ft); of longitude at 41.9 N about 0.83 km."
    (OUTPUTS / "step5" / "revision_divvy_endpoints.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
