"""Step 1e - Integrate crashes, people, vehicles, network, exposure and areal units in one GIS database.

What it does
  1. One row per bicycle crash: crash conditions + most-severely injured cyclist + first driver
     + motor vehicle. Outcome = cyclist KABCO severity (crash-level injury counts are kept only as
     `outcome_*` columns and must not be used as predictors).
  2. Geocodes crashes (EPSG:3435) and snaps them to the network: intersection crash if within
     INTERSECTION_RADIUS_FT of a junction, otherwise the nearest segment (<= SEGMENT_MAX_SNAP_FT).
  3. Attaches spatial context: road class, lanes, speed, AADT, bike facility *in force on the crash
     date* (City snapshots), Divvy exposure for the crash's time period, transit, POIs, Loop distance.
  4. Builds analysis units with crash counts AND exposure: segments, intersections, square grids
     (500-4000 ft, for scale sensitivity) and H3 hexagons; exposure is apportioned by line length.
  5. Writes data/processed/chicago_bike_safety.gpkg (open in QGIS / ArcGIS Pro) + parquet tables.
"""
from __future__ import annotations

import json

import geopandas as gpd
import h3
import numpy as np
import pandas as pd
from shapely.geometry import Polygon, box

from config import (CRS, CRS_WGS84, FACILITY_RANK, GPKG, GRID_SIZES_FT, H3_RESOLUTIONS, INTERIM,
                    INTERSECTION_RADIUS_FT, OUTPUTS, PROCESSED, RAW, SEGMENT_MAX_SNAP_FT, log)

BASE = INTERIM / "base_layers.gpkg"
NET = INTERIM / "network.gpkg"

KABCO = {"FATAL": "K", "INCAPACITATING INJURY": "A", "NONINCAPACITATING INJURY": "B",
         "REPORTED, NOT EVIDENT": "C", "NO INDICATION OF INJURY": "O"}
SEV_RANK = {"K": 4, "A": 3, "B": 2, "C": 1, "O": 0}
SNAPSHOT_SWITCH = [("2020-02-11", "fac_2019"), ("2021-01-15", "fac_2020"),
                   ("2021-11-15", "fac_2021"), ("2022-12-15", "fac_2022")]  # after -> fac_2023plus
HEAVY = r"TRUCK|BUS|TRACTOR|SEMI|FIRE|AMBULANCE|GARBAGE|MOTOR DRIVEN CYCLE"
PERIOD_OF_HOUR = {h: ("am_peak" if 6 <= h < 10 else "midday" if 10 <= h < 15
                      else "pm_peak" if 15 <= h < 19 else "night") for h in range(24)}


# ----------------------------------------------------------------------------- crash table
def crash_table() -> pd.DataFrame:
    c = pd.read_parquet(RAW / "crashes.parquet")
    p = pd.read_parquet(RAW / "people.parquet")
    v = pd.read_parquet(RAW / "vehicles.parquet")

    c["crash_date"] = pd.to_datetime(c.crash_date)
    num = ["posted_speed_limit", "lane_cnt", "num_units", "crash_hour", "crash_day_of_week",
           "crash_month", "latitude", "longitude"]
    c[num] = c[num].apply(pd.to_numeric, errors="coerce")
    keep = ["crash_record_id", "crash_date", "crash_hour", "crash_day_of_week", "crash_month",
            "posted_speed_limit", "traffic_control_device", "device_condition", "weather_condition",
            "lighting_condition", "first_crash_type", "trafficway_type", "lane_cnt", "alignment",
            "roadway_surface_cond", "road_defect", "report_type", "intersection_related_i",
            "hit_and_run_i", "dooring_i", "work_zone_i", "prim_contributory_cause",
            "sec_contributory_cause", "num_units", "street_name", "latitude", "longitude"]
    outcome = {"crash_type": "outcome_crash_type", "most_severe_injury": "outcome_most_severe_injury",
               "injuries_total": "outcome_injuries_total", "damage": "outcome_damage"}
    df = c[keep + list(outcome)].rename(columns=outcome)
    df["year"] = df.crash_date.dt.year
    df["time_period"] = df.crash_hour.map(PERIOD_OF_HOUR)
    for col in ("intersection_related_i", "hit_and_run_i", "dooring_i", "work_zone_i"):
        df[col] = (df[col] == "Y").astype(int)

    # Cyclist: most severely injured one
    cy = p[p.person_type == "BICYCLE"].copy()
    cy["kabco"] = cy.injury_classification.map(KABCO)
    cy["sev"] = cy.kabco.map(SEV_RANK).fillna(-1)
    se = cy.safety_equipment.fillna("")
    cy["helmet"] = np.select([se.str.contains("BICYCLE HELMET|HELMET USED") & ~se.str.contains("NOT USED"),
                              se.str.contains("HELMET NOT USED|NONE PRESENT")], [1, 0], np.nan)
    n_cyc = cy.groupby("crash_record_id").size().rename("n_cyclists")
    cy = cy.sort_values("sev").groupby("crash_record_id").last()
    cy = cy[["kabco", "age", "sex", "helmet", "pedpedal_action", "pedpedal_visibility",
             "pedpedal_location", "physical_condition"]].add_prefix("cyc_")
    cy = cy.rename(columns={"cyc_kabco": "kabco"}).join(n_cyc)

    # Driver (first listed) and motor vehicle
    dr = p[p.person_type == "DRIVER"].sort_values("person_id").groupby("crash_record_id").first()
    dr = dr[["age", "sex", "driver_action", "driver_vision", "physical_condition",
             "bac_result"]].add_prefix("drv_")
    mv = v[v.unit_type.isin(["DRIVER", "DRIVERLESS"])].sort_values("unit_no")
    veh = mv.groupby("crash_record_id").agg(veh_type=("vehicle_type", "first"),
                                            veh_maneuver=("maneuver", "first"),
                                            veh_travel_dir=("travel_direction", "first"),
                                            veh_first_contact=("first_contact_point", "first"))
    veh["heavy_vehicle"] = (mv.vehicle_type.fillna("").str.contains(HEAVY)
                            .groupby(mv.crash_record_id).max().reindex(veh.index).astype(int))
    parked = v[v.unit_type == "PARKED"].groupby("crash_record_id").size().gt(0).rename("parked_vehicle_involved")

    df = (df.join(cy, on="crash_record_id").join(dr, on="crash_record_id")
          .join(veh, on="crash_record_id").join(parked, on="crash_record_id"))
    df["parked_vehicle_involved"] = df.parked_vehicle_involved.fillna(0).astype(int)
    df["heavy_vehicle"] = df.heavy_vehicle.fillna(0).astype(int)
    for col in ("cyc_age", "drv_age"):
        df[col] = pd.to_numeric(df[col], errors="coerce").where(lambda s: s.between(1, 100))

    # Outcomes
    df["sev_rank"] = df.kabco.map(SEV_RANK)
    df["y_ka"] = df.kabco.isin(["K", "A"]).astype(int)  # fatal or serious injury
    df["y_injury"] = df.kabco.isin(["K", "A", "B", "C"]).astype(int)  # any injury vs none
    df.loc[df.kabco.isna(), ["y_ka", "y_injury"]] = np.nan
    return df


# ----------------------------------------------------------------------------- geometry helpers
def snapshot_facility(df: pd.DataFrame, edges: pd.DataFrame) -> pd.Series:
    """Bike facility on the snapped segment as it existed on the crash date."""
    col = pd.Series("fac_2023plus", index=df.index)
    for switch, name in reversed(SNAPSHOT_SWITCH):
        col[df.crash_date < pd.Timestamp(switch)] = name
    e = edges.set_index("edge_id")
    out = pd.Series("none", index=df.index)
    ok = df.edge_id.notna()
    for name in col[ok].unique():
        m = ok & (col == name)
        out[m] = e.loc[df.loc[m, "edge_id"].astype(int), name].values
    osm_off = df.edge_id.map(e.fac_osm).eq("off_street")
    out[osm_off & (out.map(FACILITY_RANK) < FACILITY_RANK["off_street"])] = "off_street"
    return out


def make_square_grid(boundary, size: float) -> gpd.GeoDataFrame:
    xmin, ymin, xmax, ymax = boundary.total_bounds
    xs = np.arange(xmin, xmax + size, size)
    ys = np.arange(ymin, ymax + size, size)
    cells = [box(x, y, x + size, y + size) for x in xs[:-1] for y in ys[:-1]]
    g = gpd.GeoDataFrame(geometry=cells, crs=CRS)
    g = g[g.intersects(boundary.iloc[0])].reset_index(drop=True)
    g.insert(0, "cell_id", np.arange(len(g)))
    return g


def make_h3_grid(boundary, res: int) -> gpd.GeoDataFrame:
    poly = boundary.buffer(1000).to_crs(CRS_WGS84).iloc[0]
    cells = sorted(h3.geo_to_cells(poly, res))
    geoms = [Polygon([(lng, lat) for lat, lng in h3.cell_to_boundary(c)]) for c in cells]
    g = gpd.GeoDataFrame({"cell_id": cells}, geometry=geoms, crs=CRS_WGS84).to_crs(CRS)
    return g[g.intersects(boundary.iloc[0])].reset_index(drop=True)


def aggregate_to_cells(cells, crashes, edges, nodes, cell_col: str) -> gpd.GeoDataFrame:
    """Crash counts, severity, exposure and environment per areal unit."""
    g = cells.copy()
    g["area_sqmi"] = g.area / 5280 ** 2
    cr = crashes.groupby(cell_col).agg(crashes=("crash_record_id", "size"), ka=("y_ka", "sum"),
                                       injury=("y_injury", "sum"), dooring=("dooring_i", "sum"))
    g = g.merge(cr, left_on="cell_id", right_index=True, how="left")
    for y in sorted(crashes.year.unique()):
        cy = crashes[crashes.year == y].groupby(cell_col).size().rename(f"crashes_{y}")
        g = g.merge(cy, left_on="cell_id", right_index=True, how="left")

    # Network exposure apportioned by the share of each segment inside the cell
    pieces = gpd.overlay(edges[["edge_id", "geometry"]], g[["cell_id", "geometry"]],
                         how="intersection", keep_geom_type=True)
    pieces["len_ft"] = pieces.length
    e = edges.set_index("edge_id")
    pieces["divvy_bikemi_yr"] = pieces.edge_id.map(e.divvy_trips_yr) * pieces.len_ft / 5280
    pieces["vmt_yr"] = pieces.edge_id.map(e.aadt) * 365 * pieces.len_ft / 5280
    fac = pieces.edge_id.map(e.fac_current)
    pieces["bike_fac_mi"] = np.where(fac.isin(["painted", "buffered", "protected", "off_street"]),
                                     pieces.len_ft / 5280, 0)
    pieces["protected_mi"] = np.where(fac.isin(["protected", "off_street"]), pieces.len_ft / 5280, 0)
    pieces["arterial_mi"] = pieces.edge_id.map(e.arterial) * pieces.len_ft / 5280
    pieces["street_mi"] = pieces.edge_id.map(e.street) * pieces.len_ft / 5280
    ex = pieces.groupby("cell_id").agg(road_mi=("street_mi", "sum"),
                                       divvy_bikemi_yr=("divvy_bikemi_yr", "sum"),
                                       vmt_yr=("vmt_yr", "sum"), bike_fac_mi=("bike_fac_mi", "sum"),
                                       protected_mi=("protected_mi", "sum"),
                                       arterial_mi=("arterial_mi", "sum"))
    g = g.merge(ex, left_on="cell_id", right_index=True, how="left")

    nj = gpd.sjoin(nodes[nodes.is_junction == 1][["signal", "geometry"]], g[["cell_id", "geometry"]],
                   predicate="within")
    g = g.merge(nj.groupby("cell_id").agg(junctions=("signal", "size"), signals=("signal", "sum")),
                left_on="cell_id", right_index=True, how="left")
    count_cols = [c for c in g.columns if c.startswith(("crashes", "ka", "injury", "dooring",
                                                        "junctions", "signals"))]
    g[count_cols] = g[count_cols].fillna(0).astype(int)
    g = g.fillna({c: 0 for c in ("road_mi", "divvy_bikemi_yr", "vmt_yr", "bike_fac_mi",
                                 "protected_mi", "arterial_mi")})
    n_years = crashes.year.nunique()
    # Empirical rate only where exposure is not trivially small (use EB / Bayesian models later)
    mbm = g.divvy_bikemi_yr * n_years / 1e6
    g["crashes_per_m_bikemi"] = np.where(g.divvy_bikemi_yr >= 1000, g.crashes / mbm.replace(0, np.nan), np.nan)
    g["crashes_per_sqmi_yr"] = g.crashes / g.area_sqmi / n_years
    return g


# ----------------------------------------------------------------------------- main
def main() -> None:
    log("crash-level table")
    df = crash_table()
    n0 = len(df)
    boundary = gpd.read_file(BASE, layer="boundary").to_crs(CRS).geometry
    ok = df.latitude.between(41.6, 42.1) & df.longitude.between(-88.0, -87.5)
    cr = gpd.GeoDataFrame(df[ok], geometry=gpd.points_from_xy(df.longitude[ok], df.latitude[ok]),
                          crs=CRS_WGS84).to_crs(CRS)
    cr = cr[cr.within(boundary.iloc[0].buffer(500))].reset_index(drop=True)
    log(f"   {n0:,} crashes; {len(cr):,} geocoded inside Chicago ({len(cr) / n0:.1%})")

    log("load network + exposure")
    edges = gpd.read_file(NET, layer="edges")
    nodes = gpd.read_file(NET, layer="nodes")
    expo = pd.read_parquet(INTERIM / "divvy_edge_exposure.parquet")
    edges = edges.merge(expo, on="edge_id", how="left")
    expo_cols = [c for c in expo.columns if c != "edge_id"]
    edges[expo_cols] = edges[expo_cols].fillna(0)

    log("snap crashes to intersections / segments")
    junc = nodes[nodes.is_junction == 1]
    jn = gpd.sjoin_nearest(cr[["geometry"]], junc[["node_id", "geometry"]], how="left",
                           max_distance=INTERSECTION_RADIUS_FT, distance_col="dist_node_ft")
    jn = jn[~jn.index.duplicated()]
    je = gpd.sjoin_nearest(cr[["geometry"]], edges.loc[edges.street == 1, ["edge_id", "geometry"]], how="left",
                           max_distance=SEGMENT_MAX_SNAP_FT, distance_col="dist_edge_ft")
    je = je[~je.index.duplicated()]
    cr["node_id"] = jn.node_id
    cr["dist_node_ft"] = jn.dist_node_ft
    cr["edge_id"] = je.edge_id
    cr["dist_edge_ft"] = je.dist_edge_ft
    cr["location_type"] = np.select([cr.node_id.notna(), cr.edge_id.notna()],
                                    ["intersection", "segment"], "unmatched")
    cr.loc[cr.location_type != "intersection", "node_id"] = np.nan

    log("spatial context at the crash location")
    e = edges.set_index("edge_id")
    eid = cr.edge_id
    for col in ("highway", "lanes", "maxspeed_mph", "arterial", "oneway", "aadt", "aadt_hcv",
                "bus_stops_250ft", "rail_stops_1000ft", "pois_500ft", "dist_loop_ft", "divvy_trips_yr"):
        cr[f"net_{col}"] = eid.map(e[col])
    cr["net_divvy_trips_period"] = [e.at[i, f"divvy_{p}"] if pd.notna(i) else np.nan
                                    for i, p in zip(eid, cr.time_period)]
    cr["bike_facility_at_crash"] = snapshot_facility(cr, edges)
    cr["bike_facility_current"] = eid.map(e.fac_current).fillna("none")
    n = nodes.set_index("node_id")
    for col in ("legs", "signal", "stop_sign", "marked_crossing", "arterial_legs", "max_aadt"):
        cr[f"int_{col}"] = cr.node_id.map(n[col])

    log("areal units")
    wgs = cr.to_crs(CRS_WGS84)
    for res in H3_RESOLUTIONS:
        cr[f"h3_r{res}"] = [h3.latlng_to_cell(y, x, res) for x, y in zip(wgs.geometry.x, wgs.geometry.y)]
    units = {}
    for size in GRID_SIZES_FT:
        grid = make_square_grid(boundary, size)
        col = f"grid_{size}ft"
        cr[col] = gpd.sjoin(cr[["geometry"]], grid, predicate="within").groupby(level=0).cell_id.first()
        units[col] = aggregate_to_cells(grid, cr, edges, nodes, col)
        log(f"   {col}: {len(grid):,} cells")
    for res in H3_RESOLUTIONS:
        col = f"h3_r{res}"
        units[col] = aggregate_to_cells(make_h3_grid(boundary, res), cr, edges, nodes, col)
        log(f"   {col}: {len(units[col]):,} hexagons")

    log("segment and intersection units")
    seg_cr = cr[cr.location_type == "segment"]
    seg = edges[edges.street == 1].copy()
    seg = seg.merge(seg_cr.groupby("edge_id").agg(crashes=("crash_record_id", "size"), ka=("y_ka", "sum"),
                                                  injury=("y_injury", "sum"), dooring=("dooring_i", "sum")),
                    left_on="edge_id", right_index=True, how="left")
    seg["divvy_bikemi_yr"] = seg.pop("divvy_bikeft_yr") / 5280
    int_cr = cr[cr.location_type == "intersection"]
    inter = junc.merge(int_cr.groupby("node_id").agg(crashes=("crash_record_id", "size"), ka=("y_ka", "sum"),
                                                     injury=("y_injury", "sum")),
                       left_on="node_id", right_index=True, how="left")
    # Entering bike volume ~ half the trips on all legs (each through trip uses two legs)
    legs = pd.concat([edges[["u", "divvy_trips_yr"]].rename(columns={"u": "node_id"}),
                      edges[["v", "divvy_trips_yr"]].rename(columns={"v": "node_id"})])
    inter = inter.merge(legs.groupby("node_id").divvy_trips_yr.sum().div(2).rename("divvy_entering_yr"),
                        left_on="node_id", right_index=True, how="left")
    for t in (seg, inter):
        cc = ["crashes", "ka", "injury"] + (["dooring"] if "dooring" in t else [])
        t[cc] = t[cc].fillna(0).astype(int)

    log("write GeoPackage + parquet")
    if GPKG.exists():
        GPKG.unlink()
    layers = {"boundary": gpd.GeoDataFrame(geometry=boundary, crs=CRS), "crashes": cr,
              "segments": seg, "intersections": inter, **units}
    for name in ("bike_routes_history", "divvy_station_activity", "transit_stops", "aadt"):
        layers[name] = gpd.read_file(BASE, layer=name)
    sig = gpd.read_file(BASE, layer="osm_signals")
    layers["traffic_signals"] = sig[sig.highway == "traffic_signals"]
    for name, g in layers.items():
        g = g.copy()
        for col in g.columns:
            if pd.api.types.is_datetime64_any_dtype(g[col]):
                g[col] = g[col].dt.strftime("%Y-%m-%d %H:%M:%S")
        g.to_file(GPKG, layer=name, driver="GPKG")

    tab = cr.drop(columns="geometry").assign(x_ft=cr.geometry.x, y_ft=cr.geometry.y)
    tab.to_parquet(PROCESSED / "crash_level.parquet", index=False)
    seg.drop(columns="geometry").to_parquet(PROCESSED / "segment_level.parquet", index=False)
    inter.drop(columns="geometry").to_parquet(PROCESSED / "intersection_level.parquet", index=False)
    for name, g in units.items():
        g.drop(columns="geometry").to_parquet(PROCESSED / f"{name}.parquet", index=False)

    qa = {
        "crashes_downloaded": n0, "crashes_geocoded": len(cr),
        "location_type": cr.location_type.value_counts().to_dict(),
        "police_intersection_flag_vs_gis": pd.crosstab(cr.location_type, cr.intersection_related_i).to_dict(),
        "kabco": cr.kabco.value_counts(dropna=False).to_dict(),
        "ka_share_by_year": cr.groupby("year").y_ka.mean().round(3).to_dict(),
        "bike_facility_at_crash": cr.bike_facility_at_crash.value_counts().to_dict(),
        "segments_with_aadt_share": round(float(edges.aadt.notna().mean()), 3),
        "segments_with_divvy_share": round(float((edges.divvy_trips_yr > 0).mean()), 3),
        "missing_share_key_vars": cr[["cyc_age", "cyc_sex", "cyc_helmet", "cyc_pedpedal_location",
                                      "veh_type", "veh_maneuver", "net_aadt"]].isna().mean().round(3).to_dict(),
    }
    (OUTPUTS / "qa_summary.json").write_text(json.dumps(qa, indent=2, default=str))
    log("done -> " + str(GPKG))


if __name__ == "__main__":
    main()
