"""Step 5 - Publication figures for the manuscript (outputs/manuscript/figures, 300 dpi).

Fig 1  analysis framework (layered flow diagram)
Fig 2  study area: crashes by severity and routed bike-share exposure
Fig 3  Gi* hotspots on crash counts vs exposure-adjusted risk (H3 r8, FDR 5%)
Fig 4  BYM2 area relative risk (intersections, segments) with hot/cold hexagons
Fig 5  network Gi* on the EB ratio: hot segments and corridors
Fig 6  out-of-time validation: capture of 2024-25 crashes by the top 5% under seven rankings
Fig 7  priority network: top 5% composite index, top corridors, Vision Zero deaths 2024+
"""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

ROOT = Path(__file__).resolve().parents[1]
GPKG = ROOT / "data/processed/chicago_bike_safety.gpkg"
OUT = ROOT / "outputs/manuscript/figures"
OUT.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 9,
                     "axes.titleweight": "bold", "savefig.dpi": 300, "savefig.bbox": "tight"})
HOT, COLD, GREY, INK = "#c0392b", "#2c6fb0", "#e6e6e6", "#222222"


def layer(name: str, **kw) -> gpd.GeoDataFrame:
    return gpd.read_file(GPKG, layer=name, **kw)


BOUND = layer("boundary")


def frame(ax, title: str) -> None:
    BOUND.boundary.plot(ax=ax, color="#555555", lw=0.5)
    ax.set_title(title, loc="left")
    ax.set_axis_off()
    ax.set_aspect("equal")


def save(fig, name: str) -> None:
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    print("wrote", name)


# ----------------------------------------------------------------------------- Fig 1
def fig1() -> None:
    fig, ax = plt.subplots(figsize=(7.4, 7.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(6, 118)
    ax.set_axis_off()
    W = 27

    def box(x, y, w, h, head, lines=(), fc="white", ec="#555555", lw=0.9):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.2", fc=fc, ec=ec, lw=lw))
        ax.text(x + w / 2, y + h - 2.3, head, ha="center", va="top", fontsize=7.6, fontweight="bold", color=INK)
        for i, t in enumerate(lines):
            ax.text(x + w / 2, y + h - 5.8 - 2.7 * i, t, ha="center", va="top", fontsize=6.4, color="#444444")

    def arrow(pts, color="#666666", ls="-"):
        xs_, ys_ = zip(*pts)
        if len(pts) > 2:
            ax.plot(xs_[:-1], ys_[:-1], color=color, lw=0.8, ls=ls)
        ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=8, lw=0.8, color=color,
                                     shrinkA=0, shrinkB=0, ls=ls))

    def band(y, h, label, fc):
        ax.add_patch(FancyBboxPatch((0.5, y), 99, h, boxstyle="round,pad=0,rounding_size=1.5", fc=fc, ec="none", alpha=0.6))
        ax.text(2.4, y + h / 2, label, rotation=90, ha="center", va="center", fontsize=7, fontweight="bold", color="#555555")

    band(98, 19, "Data", "#eef2f7")
    band(76.5, 19, "GIS integration", "#f3f0f7")
    band(47.5, 27, "Analysis", "#eef6f1")
    band(26, 19, "Evaluation", "#fbf3e8")
    band(7, 17, "Outputs", "#f5f5f5")

    xs, w = [5.5, 24.5, 43.5, 62.5, 81.5], 17.5
    data = [("Crash records", ["15,360 crashes", "2018-2025, KABCO"]),
            ("Street network", ["OSM via OSMnx", "96,662 segments"]),
            ("Bike-share trips", ["7.4 M Divvy trips", "2024-2025"]),
            ("Street context", ["AADT, facilities by", "date, transit, POIs"]),
            ("Vision Zero list", ["cyclist deaths 2024+", "held out of fitting"])]
    for x, (h, l) in zip(xs, data):
        box(x, 100, w, 14, h, l)
    # data bus: four sources feed all three integration steps
    ax.plot([xs[0] + w / 2, 81], [97, 97], color="#666666", lw=0.8)
    for x in xs[:4]:
        ax.plot([x + w / 2, x + w / 2], [99.75, 97], color="#666666", lw=0.8)
    cx = [19, 50, 81]
    for c in cx:
        arrow([(c, 97), (c, 92.9)])

    integ = [("Map-matching", ["junction within 75 ft,", "else segment within 200 ft"]),
             ("Exposure routing", ["preference-weighted paths;", "trips/yr per segment, junction"]),
             ("Areal units", ["grids of 500-4,000 ft;", "H3 resolutions 7, 8, 9"])]
    for c, (h, l) in zip(cx, integ):
        box(c - W / 2, 79, W, 13.5, h, l)
        arrow([(c, 78.7), (c, 71.4)])

    tracks = [("A. Injury severity", ["crash-level KA outcome", "XGBoost, logit, SHAP", "leakage audit: post-crash",
                                      "fields and desk reports"]),
              ("B. Crash frequency", ["NB2 with exposure offset", "Empirical Bayes per site",
                                      "BYM2 hexagon effect", "GeoShapley with GWR"]),
              ("C. Hotspots", ["Gi* and LISA at 6 scales", "counts vs EB risk ratio",
                               "Benjamini-Hochberg FDR", "network Gi*, corridors"])]
    for c, (h, l) in zip(cx, tracks):
        box(c - W / 2, 50, W, 21, h, l)
        arrow([(c, 49.7), (c, 41.4)])

    ev = [("Spatial-block CV", ["H3 r7 folds; ROC-AUC,", "PR-AUC, deviance"]),
          ("Out-of-time test", ["fit 2018-23, score 2024-25;", "7 rankings, top 1% and 5%"]),
          ("Robustness", ["junction radius, routing,", "within-segment panel"])]
    for c, (h, l) in zip(cx, ev):
        box(c - W / 2, 28, W, 13, h, l, fc="#fffaf0", ec="#b08a3e", lw=2 if c == 50 else 0.9)
        arrow([(c, 27.7), (c, 20.4)])
    # held-out Vision Zero deaths go straight to the out-of-time test
    gold = "#b08a3e"
    arrow([(97.5, 99.75), (97.5, 45.5), (58, 45.5), (58, 41.4)], color=gold, ls="--")
    ax.text(96.8, 47, "held-out check", ha="right", va="bottom", fontsize=6.2, color=gold, style="italic")

    outs = [("Severity drivers", ["who and how, not where"]),
            ("Validated site ranking", ["EB screening list"]),
            ("GIS layers", ["corridors for field audit"])]
    for c, (h, l) in zip(cx, outs):
        box(c - W / 2, 10, W, 10, h, l)
    save(fig, "fig1_framework")


# ----------------------------------------------------------------------------- Fig 2
def fig2() -> None:
    cr = pd.read_parquet(ROOT / "data/processed/crash_level.parquet", columns=["x_ft", "y_ft", "y_ka"]).dropna()
    seg = layer("segments_network_gi", columns=["divvy_trips_yr"])
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 5.2))
    ax = axes[0]
    ax.scatter(cr.x_ft[cr.y_ka == 0], cr.y_ft[cr.y_ka == 0], s=0.6, c="#9aa5b1", lw=0, alpha=0.6)
    ax.scatter(cr.x_ft[cr.y_ka == 1], cr.y_ft[cr.y_ka == 1], s=2.2, c=HOT, lw=0)
    frame(ax, "(a) Bicycle crashes, 2018-2025")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=3, color="#9aa5b1", label="B, C, O injury"),
                       Line2D([], [], marker="o", ls="", ms=3, color=HOT, label="fatal or serious (KA)")],
              loc="lower left", frameon=False, fontsize=7)
    ax = axes[1]
    s = seg[seg.divvy_trips_yr > 50].sort_values("divvy_trips_yr")
    s.plot(ax=ax, column="divvy_trips_yr", cmap="viridis", norm=LogNorm(50, s.divvy_trips_yr.quantile(0.995)),
           lw=0.35, legend=True, legend_kwds={"label": "routed bike-share trips per year (log)", "shrink": 0.6})
    frame(ax, "(b) Bicycle exposure, 2024-2025")
    save(fig, "fig2_study_area")


# ----------------------------------------------------------------------------- Fig 3
def fig3() -> None:
    h = layer("hotspots_h3_r8")
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 5.0))
    for ax, col, title in [(axes[0], "gi_crashes_class", "(a) Crash counts"),
                           (axes[1], "gi_sir_eb_class", "(b) Exposure-adjusted risk (EB SIR)")]:
        cmap = h[col].map({"hot": HOT, "cold": COLD}).fillna(GREY)
        h.plot(ax=ax, color=cmap, edgecolor="white", lw=0.2)
        frame(ax, title)
    axes[1].legend(handles=[Patch(color=HOT, label="hotspot"), Patch(color=COLD, label="coldspot"),
                            Patch(color=GREY, label="not significant")], loc="lower left", frameon=False)
    save(fig, "fig3_count_vs_risk_hotspots")


# ----------------------------------------------------------------------------- Fig 4
def fig4() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 5.0))
    for ax, site, title in [(axes[0], "intersections", "(a) Intersections"), (axes[1], "segments", "(b) Segments")]:
        g = layer(f"h3_r8_bym2_{site}")
        g.plot(ax=ax, column="rr_mean", cmap="RdBu_r", norm=LogNorm(0.25, 4), edgecolor="white", lw=0.15)
        hot = g[g["class"].str.startswith("hot")]
        cold = g[g["class"].str.startswith("cold")]
        hot.boundary.plot(ax=ax, color="black", lw=0.5)
        cold.boundary.plot(ax=ax, color="#555555", lw=0.3, ls=":")
        frame(ax, title)
    sm = plt.cm.ScalarMappable(cmap="RdBu_r", norm=LogNorm(0.25, 4))
    cb = fig.colorbar(sm, ax=axes, shrink=0.55, pad=0.02)
    cb.set_label("posterior mean relative risk exp(b)")
    cb.set_ticks([0.25, 0.5, 1, 2, 4])
    cb.set_ticklabels(["0.25", "0.5", "1", "2", "4"])
    axes[0].legend(handles=[Line2D([], [], color="black", lw=1, label="P(RR > 1) >= 0.95"),
                            Line2D([], [], color="#555555", lw=1, ls=":", label="P(RR > 1) <= 0.05")],
                   loc="lower left", frameon=False, fontsize=7)
    save(fig, "fig4_bym2_relative_risk")


# ----------------------------------------------------------------------------- Fig 5
def fig5() -> None:
    seg = layer("segments_network_gi", columns=["net_gi_class", "name"])
    cor = layer("hot_corridors").sort_values("rank")
    fig, ax = plt.subplots(figsize=(5.2, 6.6))
    seg.plot(ax=ax, color="#d9d9d9", lw=0.15)
    seg[seg.net_gi_class == "hot"].plot(ax=ax, color=HOT, lw=0.9)
    cor.head(10).plot(ax=ax, color="black", lw=1.6)
    top = cor.head(8).copy()
    top["px"] = [g.representative_point().x for g in top.geometry]
    top["py"] = [g.representative_point().y for g in top.geometry]
    top = top.sort_values("py", ascending=False)
    x0 = BOUND.total_bounds[2] + 4000
    ylab = np.linspace(top.py.max() + 6000, top.py.min() - 6000, len(top))
    for (_, r), yl in zip(top.iterrows(), ylab):
        ax.annotate(f"{int(r['rank'])}. {r['name']}", (r.px, r.py), xytext=(x0, yl), fontsize=6.3, va="center",
                    arrowprops=dict(arrowstyle="-", lw=0.4, color="#444444", shrinkA=1, shrinkB=1))
    frame(ax, "Hot segments (network Gi* on EB ratio, FDR 5%)")
    ax.legend(handles=[Line2D([], [], color=HOT, lw=1.5, label="hot segment"),
                       Line2D([], [], color="black", lw=2, label="ten strongest corridors")],
              loc="lower left", frameon=False)
    save(fig, "fig5_network_corridors")


# ----------------------------------------------------------------------------- Fig 6
def fig6() -> None:
    v = pd.read_csv(ROOT / "outputs/step4/validation_out_of_time.csv")
    v = v[v.top_share == 0.05]
    order = ["grid4000", "count_all", "count_ka", "nb_mu", "eb_ka_direct", "composite", "eb_freq"]
    lab = {"grid4000": "4,000 ft grid count", "count_all": "raw count, all crashes", "count_ka": "raw count, KA crashes",
           "nb_mu": "NB prediction only", "eb_ka_direct": "EB on KA counts", "composite": "composite (EB x KA share)",
           "eb_freq": "EB crash frequency"}
    panels = [("intersections", "KA", "(a) Intersections, KA crashes"), ("intersections", "all", "(b) Intersections, all crashes"),
              ("segments", "KA", "(c) Segments, KA crashes"), ("segments", "all", "(d) Segments, all crashes")]
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.0), sharey=True)
    for ax, (site, tgt, title) in zip(axes.ravel(), panels):
        d = v[(v.site == site) & (v.target == tgt)].set_index("ranking").loc[order]
        y = np.arange(len(order))
        base = d.loc["count_all", "capture"] * 100
        ax.axvline(base, color="#999999", lw=0.7, ls="--")
        col = ["#888888" if r in ("grid4000", "count_all", "count_ka") else "#1f5f99" for r in order]
        ax.hlines(y, d["lo"] * 100, d["hi"] * 100, color=col, lw=1.4)
        ax.scatter(d.capture * 100, y, color=col, s=16, zorder=3)
        for yi, c, hi in zip(y, d.capture * 100, d["hi"] * 100):
            ax.text(hi + 1.2, yi, f"{c:.0f}%", ha="left", va="center", fontsize=6.3, color=INK)
        ax.set_title(title, loc="left")
        ax.set_xlim(0, 70)
        ax.grid(axis="x", color="#eeeeee", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_yticks(y, [lab[r] for r in order])
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.text(0.6, 0.03, "% of 2024-2025 crashes on the top 5% of sites (95% block-bootstrap interval)",
             ha="center", fontsize=7.5)
    fig.text(0.6, 0.0, "Dashed line: raw-count ranking. Segments ranked per mile; top 5% of network miles.",
             ha="center", fontsize=6.3, color="#555555")
    save(fig, "fig6_out_of_time_validation")


# ----------------------------------------------------------------------------- Fig 7
def fig7() -> None:
    seg = layer("risk_index_segments", columns=["risk_top5"])
    itx = layer("risk_index_intersections", columns=["risk_top5", "risk_rank"])
    cor = layer("risk_corridors").sort_values("rank")
    vz = layer("vz_cyclist_fatalities")
    fig, ax = plt.subplots(figsize=(5.2, 6.6))
    seg.plot(ax=ax, color="#e3e3e3", lw=0.12)
    seg[seg.risk_top5 == 1].plot(ax=ax, color="#e08a3c", lw=0.6)
    itx[itx.risk_top5 == 1].plot(ax=ax, color="#e08a3c", markersize=1.2)
    cor.head(10).plot(ax=ax, color="#7a1f1f", lw=2.0)
    itx[itx.risk_rank <= 25].plot(ax=ax, color="#7a1f1f", markersize=9, marker="o", edgecolor="white", lw=0.4)
    vz.plot(ax=ax, color="black", marker="x", markersize=22, lw=1)
    frame(ax, "Priority network (composite index, fitted 2018-2023)")
    ax.legend(handles=[Line2D([], [], color="#e08a3c", lw=1.5, label="top 5% segments and junctions"),
                       Line2D([], [], color="#7a1f1f", lw=2.2, label="ten highest corridors"),
                       Line2D([], [], color="#7a1f1f", marker="o", ls="", ms=4, label="25 highest intersections"),
                       Line2D([], [], color="black", marker="x", ls="", ms=5, label="cyclist deaths 2024+ (Vision Zero)")],
              loc="lower left", frameon=False, fontsize=6.8)
    save(fig, "fig7_priority_network")


if __name__ == "__main__":
    import sys
    sel = sys.argv[1:] or ["1", "2", "3", "4", "5", "6", "7"]
    for k in sel:
        globals()[f"fig{k}"]()
