"""Secondary benchmark: crash density, with the zero-history tie broken by the SPF without Divvy (final check).

The historical crash-density ranking ("count") ties every site without a 2018-2023 crash at zero; script 17
spreads the remaining budget fractionally across that tie group. The SPF-fill benchmark keeps the crash-bearing
sites in crash-density order and then fills the remaining budget from zero-history sites ranked by the saved
SPF-without-Divvy score (spf_nodiv). Nothing is refit: the saved, fixed scores of script 17
(data/processed/step5_scores_*.parquet) are reused with the same eligibility, mileage units, budgets, fractional
tie rule, H3 resolution-7 blocks, seed and 1,000 paired resamples. The resolution-7 recomputation of the
existing rankings must reproduce outputs/step5/validation_historical.csv.

Output: outputs/step5/spf_fill_benchmark.csv
"""
from __future__ import annotations

import importlib

import geopandas as gpd
import numpy as np
import pandas as pd

from config import GPKG, OUTPUTS, PROCESSED, log

v = importlib.import_module("17_historical_validation")
b22 = importlib.import_module("22_block_size_sensitivity")
OUT = OUTPUTS / "step5"
RANKS = ["count", "spf_fill", "eb_nodiv", "eb_div"]


def main() -> None:
    pub = pd.read_csv(OUT / "validation_historical.csv")
    pub = pub[pub.design == "historical"]
    v.CONTRASTS = [("eb_nodiv", "count", "EB without Divvy vs counts"),
                   ("eb_div", "count", "EB with Divvy vs counts"),
                   ("eb_div", "eb_nodiv", "primary: Divvy added to EB"),
                   ("spf_fill", "count", "SPF fill vs counts"),
                   ("eb_nodiv", "spf_fill", "EB without Divvy vs SPF fill"),
                   ("eb_div", "spf_fill", "EB with Divvy vs SPF fill")]
    rows = []
    for site, key in (("segments", "edge_id"), ("intersections", "node_id")):
        cols = [key, "geometry"] + (["length_ft"] if site == "segments" else [])
        geo = gpd.read_file(GPKG, layer=site, columns=cols)
        sc = pd.read_parquet(PROCESSED / f"step5_scores_{site}.parquet")
        gdf = geo.merge(sc, on=key, how="right", validate="one_to_one")
        assert len(gdf) == len(sc) and gdf.geometry.notna().all()
        gdf["block"] = b22.blocks(gdf, 7)
        S = gdf[["count", "eb_nodiv", "eb_div", "spf_nodiv"]].copy()
        hist = gdf.y_tr.values > 0
        # crash-bearing sites first, in crash-density order; then zero-history sites by SPF without Divvy
        offset = float(S.spf_nodiv.max()) + 1.0
        S["spf_fill"] = np.where(hist, offset + S["count"].values, S.spf_nodiv.values)
        assert (S.spf_fill[hist].min() > S.spf_fill[~hist].max())
        r, t = v.evaluate(site, gdf, S, RANKS, "historical", n_boot=v.N_BOOT)
        m = r.merge(pub, on=["site", "endpoint", "budget", "ranking"], suffixes=("", "_pub"))
        assert len(m) == (~r.ranking.str.contains("spf_fill")).sum() == 24, len(m)
        for c in ("capture", "lo", "hi"):
            assert np.allclose(m[c], m[f"{c}_pub"], atol=1e-12), f"{site}: {c} differs from published"
        log(f"   {site}: {len(m)} existing rows reproduce validation_historical.csv")
        units = gdf.length_ft.values / 5280 if site == "segments" else np.ones(len(gdf))
        for share in v.BUDGETS:
            w, tie = v.inclusion(S.spf_fill.values, units, share)
            y = gdf.y_te.values
            log(f"   {site} {share:.0%}: SPF fill puts {(w * units)[hist].sum():.1f} units on crash-bearing sites, "
                f"{(w * units)[~hist].sum():.1f} on zero-history sites; captures {(w * y)[hist].sum():.1f} + "
                f"{(w * y)[~hist].sum():.1f} = {(w * y).sum():.1f}; boundary tie {tie}")
        r = r.merge(t[["budget", "ranking", "tied_sites_at_boundary", "boundary_fraction"]],
                    on=["budget", "ranking"], how="left")
        rows.append(r)
        p = r[(r.endpoint == "all")]
        for _, x in p[p.ranking.str.contains("spf_fill")].iterrows():
            log(f"   {site} {x.budget:.0%} {x.ranking}: {100 * x.capture:+.1f} [{100 * x.lo:+.1f}, {100 * x.hi:+.1f}]")
    pd.concat(rows, ignore_index=True).to_csv(OUT / "spf_fill_benchmark.csv", index=False)
    log("done")


if __name__ == "__main__":
    main()
