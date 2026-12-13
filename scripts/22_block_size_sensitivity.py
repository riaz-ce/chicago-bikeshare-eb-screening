"""Block-size sensitivity of the bootstrap intervals (final revision).

Re-runs the paired block bootstrap of script 17 on the saved, fixed rankings
(data/processed/step5_scores_*.parquet) with H3 resolution 6 (larger) and 8 (smaller) blocks.
Resolution 7 is recomputed as a check: it must reproduce outputs/step5/validation_historical.csv.
Rankings, budgets, tie handling, seed and the number of resamples are unchanged; nothing is refit.

Output: outputs/step5/block_size_sensitivity.csv
"""
from __future__ import annotations

import importlib

import geopandas as gpd
import h3
import numpy as np
import pandas as pd

from config import CRS_WGS84, GPKG, OUTPUTS, PROCESSED, log

v = importlib.import_module("17_historical_validation")
OUT = OUTPUTS / "step5"
RES = (6, 7, 8)


def blocks(gdf: gpd.GeoDataFrame, res: int) -> np.ndarray:
    pts = gdf.geometry.representative_point().to_crs(CRS_WGS84)
    return np.array([h3.latlng_to_cell(p.y, p.x, res) for p in pts])


def main() -> None:
    pub = pd.read_csv(OUT / "validation_historical.csv")
    pub = pub[pub.design == "historical"]
    rows = []
    for site, key in (("intersections", "node_id"), ("segments", "edge_id")):
        cols = [key, "geometry"] + (["length_ft"] if site == "segments" else [])
        geo = gpd.read_file(GPKG, layer=site, columns=cols)
        sc = pd.read_parquet(PROCESSED / f"step5_scores_{site}.parquet")
        gdf = geo.merge(sc, on=key, how="right", validate="one_to_one")
        assert len(gdf) == len(sc) and gdf.geometry.notna().all()
        S = gdf[v.PRIMARY + v.SECONDARY]
        for res in RES:
            gdf["block"] = blocks(gdf, res)
            r, _ = v.evaluate(site, gdf, S, v.PRIMARY + v.SECONDARY, "historical", n_boot=v.N_BOOT)
            r["h3_resolution"] = res
            r["n_blocks"] = gdf.block.nunique()
            r["n_blocks_no_holdout_crash"] = int((gdf.groupby("block").y_te.sum() == 0).sum())
            rows.append(r)
            p = r[(r.ranking == "eb_div - eb_nodiv") & (r.budget == 0.05) & (r.endpoint == "all")].iloc[0]
            log(f"   {site} r{res}: {gdf.block.nunique()} blocks; primary {100 * p.capture:+.1f} "
                f"[{100 * p.lo:+.1f}, {100 * p.hi:+.1f}]")
            if res == 7:  # must reproduce the published run
                m = r.merge(pub, on=["site", "endpoint", "budget", "ranking"], suffixes=("", "_pub"))
                assert len(m) == len(r), "r7 rows do not match the published table"
                for c in ("capture", "lo", "hi"):
                    assert np.allclose(m[c], m[f"{c}_pub"], atol=1e-12), f"r7 {c} differs from published"
                log(f"   {site} r7 reproduces validation_historical.csv ({len(m)} rows)")
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(OUT / "block_size_sensitivity.csv", index=False)
    log("done")


if __name__ == "__main__":
    main()
