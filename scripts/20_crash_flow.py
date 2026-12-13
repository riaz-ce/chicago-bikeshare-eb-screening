"""Crash-record flow for the AAP manuscript (Section 3.2, Table 2, Appendix A, Table S1).

Traces every downloaded bicycle crash record to its period, site type, severity status and
inclusion in the screening analysis, and checks the eligible counts against the scored site tables
written by script 17 (step5_scores_*.parquet). Read-only: no model is refitted.

Also counts the H3 resolution-7 bootstrap blocks (all blocks, including those without a
holdout crash, are resampled).

Outputs: outputs/step5/revision_crash_flow.csv (one row per period x site type x status)
         outputs/step5/revision_crash_flow.json (totals, exclusions, overlaps, severity sources)
"""
import json

import numpy as np
import pandas as pd

from config import OUTPUTS as OUT, PROCESSED, RAW

CUTOFF = pd.Timestamp("2023-12-31 23:59:59")
TRAIN, TEST = range(2018, 2024), range(2024, 2026)
STEP5 = OUT / "step5"


def block_summary(cr: pd.DataFrame) -> dict:
    """H3 resolution-7 blocks used by the bootstrap in script 17 (site representative point)."""
    import importlib
    freq = importlib.import_module("08_frequency_model")
    res = {}
    for site, fn, key in (("segments", freq.load_segments, "edge_id"), ("junctions", freq.load_intersections, "node_id")):
        g, _, _ = fn(cr)
        sc = pd.read_parquet(PROCESSED / f"step5_scores_{'segments' if site == 'segments' else 'intersections'}.parquet")
        b = g[[key, "block"]].merge(sc[[key, "y_te"]], on=key).groupby("block").agg(n=("y_te", "size"), te=("y_te", "sum"))
        res[site] = {"sites": int(b.n.sum()), "blocks": len(b), "blocks_without_holdout_crash": int((b.te == 0).sum()),
                     "median_sites_per_block": float(b.n.median())}
    return res


def main() -> None:
    raw = pd.read_parquet(RAW / "crashes.parquet")
    ppl = pd.read_parquet(RAW / "people.parquet", columns=["crash_record_id", "person_type", "injury_classification"])
    cr = pd.read_parquet(PROCESSED / "crash_level.parquet")
    cr["notified"] = cr.crash_record_id.map(raw.set_index("crash_record_id").date_police_notified.pipe(pd.to_datetime))
    jt = pd.read_parquet(PROCESSED / "step5_scores_intersections.parquet")
    st = pd.read_parquet(PROCESSED / "step5_scores_segments.parquet")

    # how each record entered the download and where its severity came from
    cyc = ppl[ppl.person_type == "BICYCLE"]
    has_cyc = raw.crash_record_id.isin(cyc.crash_record_id)
    by_type = raw.first_crash_type.eq("PEDALCYCLIST")
    cr["has_cyclist_record"] = cr.crash_record_id.isin(cyc.crash_record_id)
    cr["period"] = np.where(cr.year.isin(TRAIN), "training", np.where(cr.year.isin(TEST), "holdout", "other"))
    cr["site"] = cr.location_type.map({"intersection": "junction", "segment": "segment"}).fillna("unassigned")
    cr["known_sev"] = cr.y_ka.notna()
    cr["late_notified"] = (cr.period == "training") & (cr.notified > CUTOFF)
    cr["short_segment"] = (cr.site == "segment") & ~cr.edge_id.isin(st.edge_id)
    cr["junction_not_in_table"] = (cr.site == "junction") & ~cr.node_id.isin(jt.node_id)
    cr["eligible"] = cr.site.ne("unassigned") & ~cr.late_notified & ~cr.short_segment & ~cr.junction_not_in_table

    a = cr[cr.site != "unassigned"]
    rows = []
    for (per, site), g in a.groupby(["period", "site"]):
        rows.append({"period": per, "site": site, "assigned": len(g), "assigned_known_severity": int(g.known_sev.sum()),
                     "unknown_severity": int((~g.known_sev).sum()), "late_notified": int(g.late_notified.sum()),
                     "short_segment_lt10ft": int(g.short_segment.sum()), "screening_eligible": int(g.eligible.sum()),
                     "eligible_known_severity": int((g.eligible & g.known_sev).sum()),
                     "ka_assigned": int(g.y_ka.sum()), "ka_eligible": int(g.loc[g.eligible, "y_ka"].sum())})
    flow = pd.DataFrame(rows)
    flow.to_csv(STEP5 / "revision_crash_flow.csv", index=False)

    # check against the scored site tables used for fitting (training) and scoring (holdout)
    chk = {"junction_training": [int(flow.query("period=='training' & site=='junction'").screening_eligible.iloc[0]), float(jt.y_tr.sum())],
           "junction_holdout": [int(flow.query("period=='holdout' & site=='junction'").screening_eligible.iloc[0]), float(jt.y_te.sum())],
           "segment_training": [int(flow.query("period=='training' & site=='segment'").screening_eligible.iloc[0]), float(st.y_tr.sum())],
           "segment_holdout": [int(flow.query("period=='holdout' & site=='segment'").screening_eligible.iloc[0]), float(st.y_te.sum())],
           "ka_junction_training": [int(flow.query("period=='training' & site=='junction'").ka_eligible.iloc[0]), float(jt.ka_tr.sum())],
           "ka_junction_holdout": [int(flow.query("period=='holdout' & site=='junction'").ka_eligible.iloc[0]), float(jt.ka_te.sum())],
           "ka_segment_training": [int(flow.query("period=='training' & site=='segment'").ka_eligible.iloc[0]), float(st.ka_tr.sum())],
           "ka_segment_holdout": [int(flow.query("period=='holdout' & site=='segment'").ka_eligible.iloc[0]), float(st.ka_te.sum())]}

    excl = a[a.late_notified | a.short_segment | ~a.known_sev | a.junction_not_in_table]
    sev_src = {"records": len(raw), "with_cyclist_person_record": int(has_cyc.sum()),
               "first_crash_type_pedalcyclist": int(by_type.sum()),
               "pedalcyclist_type_without_cyclist_record": int((by_type & ~has_cyc).sum()),
               "cyclist_record_other_crash_type": int((has_cyc & ~by_type).sum()),
               "kabco_missing_total": int(cr.kabco.isna().sum()),
               "kabco_missing_no_cyclist_record": int((cr.kabco.isna() & ~cr.has_cyclist_record).sum()),
               "kabco_missing_with_cyclist_record": int((cr.kabco.isna() & cr.has_cyclist_record).sum()),
               "cyclist_injury_class_values": cyc.injury_classification.value_counts(dropna=False).to_dict()}
    out = {"downloaded_records": len(raw), "geocoded_in_chicago": len(cr), "not_geocoded": len(raw) - len(cr),
           "unassigned_beyond_snap": int((cr.site == "unassigned").sum()),
           "assigned_total": len(a), "assigned_known_severity": int(a.known_sev.sum()),
           "screening_eligible": int(a.eligible.sum()), "screening_eligible_known_severity": int((a.eligible & a.known_sev).sum()),
           "check_vs_site_tables": chk, "checks_pass": all(x == y for x, y in chk.values()),
           "excluded_or_unknown_records": excl[["crash_record_id", "year", "period", "site", "kabco", "notified",
                                               "late_notified", "short_segment", "known_sev"]].astype(str).to_dict("records"),
           "overlap_late_and_unknown": int((a.late_notified & ~a.known_sev).sum()),
           "overlap_short_and_unknown": int((a.short_segment & ~a.known_sev).sum()),
           "overlap_short_and_late": int((a.short_segment & a.late_notified).sum()),
           "unassigned_known_severity": int(cr[cr.site == "unassigned"].known_sev.sum()),
           "unassigned_ka": int(cr[cr.site == "unassigned"].y_ka.sum()),
           "severity_source": sev_src}
    ry = pd.to_datetime(raw.crash_date).dt.year
    rper = np.where(ry.isin(TRAIN), "training", np.where(ry.isin(TEST), "holdout", "other"))
    stage = {}
    for per in ("training", "holdout"):
        c = cr[cr.period == per]
        stage[per] = {"downloaded": int((rper == per).sum()), "geocoded": len(c), "not_geocoded": int((rper == per).sum()) - len(c),
                      "unassigned": int((c.site == "unassigned").sum()), "assigned": int((c.site != "unassigned").sum()),
                      "assigned_known_severity": int(c[c.site != "unassigned"].known_sev.sum()),
                      "ka_geocoded": int(c.y_ka.sum()), "ka_assigned": int(c[c.site != "unassigned"].y_ka.sum()),
                      "unknown_severity_geocoded": int((~c.known_sev).sum())}
    out["stage_by_period"] = stage
    out["bootstrap_blocks"] = block_summary(cr)
    (STEP5 / "revision_crash_flow.json").write_text(json.dumps(out, indent=1, default=str))
    print(flow.to_string(index=False))
    print(json.dumps({k: v for k, v in out.items() if k != "severity_source"}, indent=1, default=str))
    print(json.dumps(sev_src, indent=1, default=str))


if __name__ == "__main__":
    main()
