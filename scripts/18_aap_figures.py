"""Figures for the AAP revision (outputs/manuscript/AAP_revision/figures, 300 dpi, Times New Roman).

Fig 1  design: historical cutoff, inputs available at the cutoff, matched rankings, holdout scoring
Fig 2  study area: crashes 2018-2025 and routed 2023 Divvy exposure
Fig 3  capture curves: share of 2024-25 crashes captured vs screening budget (sites / network miles)
Fig 4  paired contrasts at 1% and 5% budgets with 95% block-bootstrap intervals
S1     exposure coverage by road class and sector, 2023 vs 2024-25
All panels are drawn from outputs/step5 (17_historical_validation.py).
"""
from __future__ import annotations

import sys
from pathlib import Path

import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
GPKG = ROOT / "data/processed/chicago_bike_safety.gpkg"
S5 = ROOT / "outputs/step5"
OUT = ROOT / "outputs/manuscript/AAP_revision_6/figures"
OUT.mkdir(parents=True, exist_ok=True)
mpl.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 8,
                     "axes.titlesize": 9, "axes.titleweight": "bold", "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})
INK, HOT = "#222222", "#c0392b"
COL = {"count": "#8c8c8c", "eb_nodiv": "#6baed6", "eb_div": "#08519c", "spf_div": "#9e9ac8", "spf_nodiv": "#cbc9e2"}
LAB = {"count": "Historical crashes (per mile on segments)", "eb_nodiv": "EB without Divvy",
       "eb_div": "EB with Divvy", "spf_nodiv": "SPF without Divvy", "spf_div": "SPF with Divvy",
       "composite_div": "EB with Divvy x KA share", "grid4000": "4,000 ft grid count"}


def save(fig, name):
    fig.savefig(OUT / f"{name}.png")
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print("wrote", name)


def fig1():
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    ax.set_xlim(0, 100), ax.set_ylim(0, 76), ax.set_axis_off()

    def box(x, y, w, h, head, lines, fc="white", ec="#555555", lw=0.9):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=1", fc=fc, ec=ec, lw=lw))
        ax.text(x + w / 2, y + h - 1.6, head, ha="center", va="top", fontsize=7.6, fontweight="bold", color=INK)
        for i, t in enumerate(lines):
            ax.text(x + w / 2, y + h - 4.6 - 2.5 * i, t, ha="center", va="top", fontsize=6.4, color="#444444")

    def arrow(a, b, color="#666666"):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8, lw=0.8, color=color, shrinkA=0, shrinkB=0))

    # timeline, Jan 2018 to Dec 2026
    X = lambda yr: 6 + 88 * (yr - 2018) / 9  # noqa: E731
    ax.plot([X(2018), X(2027)], [56, 56], color="#999999", lw=1)
    for yr in range(2018, 2028):
        ax.plot([X(yr), X(yr)], [55.3, 56.7], color="#777777", lw=0.6)
        if yr < 2027:
            ax.text(X(yr + 0.5), 53.6, str(yr), ha="center", va="top", fontsize=6.3, color="#555555")
    ax.add_patch(plt.Rectangle((X(2018), 57.2), X(2024) - X(2018), 1.8, color="#9ecae1"))
    ax.add_patch(plt.Rectangle((X(2024), 57.2), X(2026) - X(2024), 1.8, color="#fdae6b"))
    ax.text(X(2021), 59.6, "training crashes 2018-2023 (reported by cutoff)", ha="center", va="bottom", fontsize=6.6)
    ax.text(X(2025), 59.6, "holdout crashes 2024-2025", ha="center", va="bottom", fontsize=6.6)
    rows = [(63.4, X(2023), X(2024), "#41ab5d", "Divvy trips, Jan-Dec 2023"),
            (66.0, X(2021 + 10.5 / 12), X(2022 + 11.5 / 12), "#807dba", "City bike inventory valid Nov 2021-Dec 2022"),
            (68.6, X(2026 + 11 / 12), X(2027), "#969696", "OpenStreetMap street network, POIs, signals: Dec 2026 extract*"),
            (71.2, X(2026 + 11 / 12), X(2027), "#969696", "CTA GTFS bus and rail stops: Dec 2026 feed*")]
    for y, x0, x1, c, t in rows:
        ax.add_patch(plt.Rectangle((x0, y - 0.8), max(x1 - x0, 0.8), 1.6, color=c))
        ax.text(x0 - 0.8, y, t, ha="right", va="center", fontsize=6.3, color="#333333")
    # AADT: contains 2023 counts, downloaded Dec 2026; release date in between is not verified
    ax.add_patch(plt.Rectangle((X(2023), 73.0), X(2027) - X(2023), 1.6, fc="white", ec="#969696", lw=0.7,
                               hatch="////", ls="--"))
    ax.text(X(2023) - 0.8, 73.8, "IDOT AADT 2023 layer (counts 2014-2023): release date unverified\u2020", ha="right",
            va="center", fontsize=6.3, color="#333333")
    ax.plot([X(2024), X(2024)], [47, 62], color="#b08a3e", lw=0.8, ls="--")
    ax.text(X(2024) + 0.6, 50.5, "31 Dec 2023 outcome cutoff", fontsize=6.4, color="#b08a3e", va="top")

    box(3, 28, 30, 16, "Inputs (partly reconstructed)", ["crashes reported by 31 Dec 2023", "2023 Divvy trips (4.0 M routed)",
                                                         "archived bike inventory (2022)", "Dec 2026 network*; AADT\u2020"])
    box(36, 28, 29, 16, "Matched rankings", ["historical crashes (per mile)", "SPF / EB without Divvy",
                                             "SPF / EB with Divvy", "same sites, years, and baseline covariates"])
    box(70, 28, 27, 16, "Holdout scoring", ["share of 2024-25 crashes", "captured at 1% and 5%",
                                            "junctions: share of sites", "segments: share of miles"],
        fc="#fffaf0", ec="#b08a3e", lw=1.4)
    arrow((33.4, 36), (35.6, 36))
    arrow((65.4, 36), (69.6, 36))
    box(3, 7, 30, 13, "Dec 2026 street network*", ["defines eligible sites: 28,180 junctions,", "95,914 segments (incl. no prior crash)",
                                                   "and the routing graph for Divvy trips"])
    box(36, 7, 29, 13, "Primary contrast", ["EB with Divvy minus", "EB without Divvy"], fc="#eef6f1")
    box(70, 7, 27, 13, "Uncertainty", ["rankings fixed; 1,000 resamples", "of H3 r7 blocks; intervals",
                                       "conditional on the rankings"])
    arrow((18, 20.4), (18, 27.6)), arrow((50.5, 20.4), (50.5, 27.6)), arrow((83.5, 27.6), (83.5, 20.4))
    ax.text(3, 3.0, "* Dec 2026 downloads, later than the cutoff.  \u2020 IDOT AADT release date not verified.  "
            "The matched models share the same", fontsize=6.3, color="#555555")
    ax.text(3, 0.2, "eligible sites and baseline covariates. The street network also determines the routes used to "
            "construct the Divvy predictor.", fontsize=6.3, color="#555555")
    save(fig, "fig1_design")


def fig2():
    from matplotlib.cm import ScalarMappable
    cr = pd.read_parquet(ROOT / "data/processed/crash_level.parquet", columns=["x_ft", "y_ft", "y_ka"]).dropna()
    seg = gpd.read_file(GPKG, layer="segments", columns=["edge_id"])
    ex = pd.read_parquet(ROOT / "data/interim/divvy_edge_exposure_hist2023.parquet").set_index("edge_id").trips_yr
    seg["t"] = seg.edge_id.map(ex).fillna(0)
    bound = gpd.read_file(GPKG, layer="boundary")
    loop = gpd.GeoSeries(gpd.points_from_xy([-87.6278], [41.8819]), crs="EPSG:4326").to_crs(bound.crs).iloc[0]
    x0, y0, x1, y1 = bound.total_bounds
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 5.6))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.12, wspace=0.04)
    ax = axes[0]
    ax.scatter(cr.x_ft[cr.y_ka == 0], cr.y_ft[cr.y_ka == 0], s=0.6, c="#9aa5b1", lw=0, alpha=0.6)
    ax.scatter(cr.x_ft[cr.y_ka == 1], cr.y_ft[cr.y_ka == 1], s=2.2, c=HOT, lw=0)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=3, color="#9aa5b1", label="Other known severity (B, C, or O)"),
                       Line2D([], [], marker="o", ls="", ms=3, color=HOT, label="Fatal or serious (KA)")],
              loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=1, frameon=False, fontsize=7)
    ax.set_title("(a) Police-reported bicycle crashes, 2018-2025", loc="left")
    ax = axes[1]
    s = seg[seg.t > 50].sort_values("t")
    norm = LogNorm(50, s.t.quantile(0.995))
    s.plot(ax=ax, column="t", cmap="viridis", norm=norm, lw=0.35)
    cax = ax.inset_axes([0.12, -0.05, 0.76, 0.025])
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap="viridis"), cax=cax, orientation="horizontal")
    cb.set_label("routed Divvy trips per year, 2023 (log scale; shown where > 50)", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    ax.set_title("(b) Routed bike-share exposure, 2023", loc="left")
    for a in axes:
        bound.boundary.plot(ax=a, color="#555555", lw=0.5)
        a.set_xlim(x0 - 2000, x1 + 2000), a.set_ylim(y0 - 2000, y1 + 2000)
        a.set_axis_off(), a.set_aspect("equal")
        a.plot(loop.x, loop.y, marker="*", ms=7, color="black", mec="white", mew=0.5, zorder=5)
        a.text(loop.x - 3000, loop.y, "Loop", fontsize=7, fontweight="bold", ha="right", va="center", zorder=5,
               bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8))
        a.text(loop.x + 9000, loop.y + 15000, "Lake\nMichigan", fontsize=6.5, style="italic", color="#4a6f8a", ha="left")
    fig.text(0.99, 0.006, "\u00a9 OpenStreetMap contributors, https://www.openstreetmap.org/copyright", ha="right",
             va="bottom", fontsize=7.5, color="#333333")
    save(fig, "fig2_study_area")


def fig3():
    c = pd.read_csv(S5 / "capture_curves.csv")
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.4), sharex=True)
    for i, site in enumerate(("intersections", "segments")):
        for j, ep in enumerate(("all", "KA")):
            ax = axes[i, j]
            for r in ("count", "eb_nodiv", "eb_div"):
                d = c[(c.site == site) & (c.endpoint == ep) & (c.ranking == r)].sort_values("budget")
                ax.plot(d.budget * 100, d.capture * 100, marker="o", ms=2.5, lw=1.2, color=COL[r], label=LAB[r])
            for b in (1, 5):
                ax.axvline(b, color="#bbbbbb", lw=0.6, ls=":")
            unit = "junctions" if site == "intersections" else "segments"
            ax.set_title(f"({'abcd'[2 * i + j]}) {unit.capitalize()}, {'all crashes' if ep == 'all' else 'KA crashes'}",
                         loc="left")
            ax.set_ylim(0, None)
            if j == 0:
                ax.set_ylabel("% of 2024-2025 crashes captured")
    axes[1, 0].set_xlabel("Budget: % of junctions (top) or % of segment miles (bottom)")
    axes[1, 1].set_xlabel("Budget: % of junctions (top) or % of segment miles (bottom)")
    axes[0, 0].legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    save(fig, "fig3_capture_curves")


def fig4():
    v = pd.read_csv(S5 / "validation_historical.csv")
    v = v[(v.design == "historical") & v.contrast.notna()]
    order = ["primary: Divvy added to EB", "Divvy added to SPF", "EB without Divvy vs counts",
             "EB with Divvy vs counts", "shrinkage (EB vs SPF, with Divvy)", "severity weighting",
             "EB with Divvy vs 4,000 ft grid"]
    names = {"primary: Divvy added to EB": "EB + Divvy  minus  EB (primary)", "Divvy added to SPF": "SPF + Divvy  minus  SPF",
             "EB without Divvy vs counts": "EB  minus  historical crashes", "EB with Divvy vs counts": "EB + Divvy  minus  historical crashes",
             "shrinkage (EB vs SPF, with Divvy)": "EB + Divvy  minus  SPF + Divvy", "severity weighting": "EB + Divvy x KA share  minus  EB + Divvy",
             "EB with Divvy vs 4,000 ft grid": "EB + Divvy  minus  4,000 ft grid"}
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 3.6), sharey=True, sharex=True)  # one common horizontal scale
    k = 0
    for site in ("intersections", "segments"):
        for ep in ("all", "KA"):
            ax = axes[k]
            for off, b, col in ((-0.15, 0.01, "#9ecae1"), (0.15, 0.05, "#08519c")):
                d = v[(v.site == site) & (v.endpoint == ep) & (v.budget == b)].set_index("contrast").reindex(order)
                y = np.arange(len(order)) + off
                ax.errorbar(d.capture * 100, y, xerr=[(d.capture - d.lo) * 100, (d.hi - d.capture) * 100], fmt="o",
                            ms=2.8, color=col, ecolor=col, elinewidth=0.9, capsize=0, label=f"top {b:.0%}")
            ax.axvline(0, color="#555555", lw=0.6)
            ax.set_title(f"{'Junctions' if site == 'intersections' else 'Segments'}\n{'all crashes' if ep == 'all' else 'KA crashes'}",
                         fontsize=8)
            ax.invert_yaxis() if k == 0 else None
            k += 1
    axes[0].set_yticks(range(len(order)), [names[o] for o in order], fontsize=7)
    axes[0].set_xlim(-10, 45)
    for ax in axes:
        ax.set_xticks([0, 20, 40])
        ax.grid(axis="x", color="#e3e3e3", lw=0.4)
        ax.set_axisbelow(True)
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(h, l, loc="lower right", ncol=2, frameon=False, fontsize=7.5, bbox_to_anchor=(0.99, 0.0))
    fig.text(0.02, 0.012, "Paired difference in capture (percentage points, 95% block-bootstrap interval)", fontsize=8)
    save(fig, "fig4_paired_contrasts")


def figS1():
    c = pd.read_csv(S5 / "exposure_coverage.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.1))
    ax = axes[0]
    # six road classes, same grouping as Tables S1a and S2 (written by 19b_common_network.py)
    d = pd.read_csv(S5 / "revision_coverage_by_class.csv").sort_values("miles", ascending=False)
    x = np.arange(len(d))
    ax.bar(x - 0.2, d.share_miles_hist_gt0 * 100, 0.4, color="#08519c", label="2023 trips (primary)")
    ax.bar(x + 0.2, d.share_miles_cur_gt0 * 100, 0.4, color="#9ecae1", label="2024-2025 trips")
    labs = [g.replace("other (paths, service, other)", "other*") for g in d.group]
    ax.set_xticks(x, labs, rotation=30, ha="right", fontsize=7)
    ax.set_ylim(0, 100)
    ax.set_ylabel("% of street miles with routed trips")
    ax.set_title("(a) Coverage by road class", loc="left")
    ax.legend(frameon=False, fontsize=7)
    ax = axes[1]
    d = c[c.by == "sector"].copy()
    d["lab"] = d.group.str.split(" ").str[0]
    shares = {"street miles": d.miles / d.miles.sum(), "2023 bike-miles": d.bike_mi_yr_hist / d.bike_mi_yr_hist.sum(),
              "crashes 2018-2023": d.crashes_2018_23 / d.crashes_2018_23.sum()}
    x = np.arange(len(d))
    for k, (lab, v) in enumerate(shares.items()):
        ax.bar(x + (k - 1) * 0.27, v * 100, 0.27, color=["#bdbdbd", "#08519c", HOT][k], label=lab)
    ax.set_xticks(x, list(d.lab), fontsize=7.5)
    ax.set_ylabel("% of city total (segments)")
    ax.set_title("(b) Share by sector relative to the Loop", loc="left")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    save(fig, "figS1_exposure_coverage")


if __name__ == "__main__":
    for k in sys.argv[1:] or ["1", "2", "3", "4", "S1"]:
        globals()[f"fig{k}"]()
