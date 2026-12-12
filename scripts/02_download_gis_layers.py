"""Step 1b - Download the GIS base layers that describe Chicago's cycling environment.

Layers (all saved to data/interim/base_layers.gpkg, EPSG:3435):
  boundary            City of Chicago boundary (Chicago Data Portal)
  bike_routes_history City bike network, 5 snapshots 2019-2025, harmonised facility classes
  divvy_stations      Divvy bike-share stations (Chicago Data Portal)
  transit_stops       CTA bus stops and rail platforms (CTA GTFS)
  aadt                IDOT Average Annual Daily Traffic polylines (motor-vehicle volume)
  osm_signals         Traffic signals / stop signs / crossings from OpenStreetMap
  osm_pois            Points of interest (amenity, shop, tourism, leisure) from OpenStreetMap
and the OpenStreetMap cycling network (network_type="bike") as data/interim/osm_bike.graphml.
"""
from __future__ import annotations

import io
import sys
import zipfile

import geopandas as gpd
import osmnx as ox
import pandas as pd
import pyogrio

from config import (AADT_URL, AADT_YEAR, BIKE_ROUTE_SNAPSHOTS, CRS, CRS_WGS84, CTA_GTFS_URL,
                    DATASETS, FACILITY_MAP, INTERIM, SESSION, get, log, socrata_geojson)

BASE = INTERIM / "base_layers.gpkg"
GRAPH = INTERIM / "osm_bike.graphml"


def save(gdf: gpd.GeoDataFrame, layer: str) -> None:
    gdf.to_crs(CRS).to_file(BASE, layer=layer, driver="GPKG")
    log(f"   {layer}: {len(gdf):,} features")


def boundary() -> gpd.GeoDataFrame:
    log("boundary")
    b = socrata_geojson(DATASETS["boundary"])
    b = gpd.GeoDataFrame(geometry=[b.union_all()], crs=CRS_WGS84)
    save(b, "boundary")
    return b


def bike_routes() -> None:
    log("bike routes (historical snapshots)")
    frames = []
    for ds, start, field in BIKE_ROUTE_SNAPSHOTS:
        g = socrata_geojson(ds)
        g["facility_raw"] = g[field].str.upper().str.strip()
        g["facility"] = g["facility_raw"].map(FACILITY_MAP).fillna("other")
        g["snapshot_id"] = ds
        g["valid_from"] = start
        frames.append(g[["street", "f_street", "t_street", "facility_raw", "facility",
                         "snapshot_id", "valid_from", "geometry"]])
    save(gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=CRS_WGS84), "bike_routes_history")


def divvy_stations() -> None:
    log("divvy stations")
    s = socrata_geojson(DATASETS["divvy_stations"])
    keep = [c for c in ("id", "station_name", "short_name", "total_docks", "status") if c in s]
    save(s[keep + ["geometry"]], "divvy_stations")


def transit_stops() -> None:
    log("CTA GTFS stops")
    z = zipfile.ZipFile(io.BytesIO(get(CTA_GTFS_URL).content))
    stops = pd.read_csv(z.open("stops.txt"), dtype={"stop_id": str})
    stops = stops[stops.location_type.fillna(0).astype(int) == 0].copy()
    sid = pd.to_numeric(stops.stop_id, errors="coerce")
    stops["mode"] = (sid.between(30000, 39999)).map({True: "rail", False: "bus"})
    g = gpd.GeoDataFrame(stops[["stop_id", "stop_name", "mode"]],
                         geometry=gpd.points_from_xy(stops.stop_lon, stops.stop_lat), crs=CRS_WGS84)
    save(g, "transit_stops")


def aadt(bnd: gpd.GeoDataFrame) -> None:
    log(f"IDOT AADT {AADT_YEAR}")
    cache = INTERIM / f"aadt_{AADT_YEAR}_raw.parquet"
    if cache.exists():
        a = gpd.read_parquet(cache)
        save(a[a.intersects(bnd.geometry.iloc[0].buffer(0.005))], "aadt")
        return
    xmin, ymin, xmax, ymax = bnd.total_bounds
    url = AADT_URL.format(year=AADT_YEAR)
    # The server silently truncates pages, so fetch the object ids first, then by id batches.
    ids = get(url, {"where": "1=1", "geometry": f"{xmin},{ymin},{xmax},{ymax}",
                    "geometryType": "esriGeometryEnvelope", "inSR": 4326,
                    "spatialRel": "esriSpatialRelIntersects", "returnIdsOnly": "true",
                    "f": "json"}).json()["objectIds"]
    frames = []
    for i in range(0, len(ids), 250):
        params = {"objectIds": ",".join(map(str, ids[i:i + 250])),
                  "outFields": "OBJECTID,AADT,HCV_AADT,ROAD_NAME,MARKED_NAM,AADT_YR",
                  "outSR": 4326, "f": "geojson"}
        r = SESSION.post(url, data=params, timeout=180)  # POST: id lists are too long for a URL
        r.raise_for_status()
        fc = r.json()
        frames.append(gpd.GeoDataFrame.from_features(fc["features"], crs=CRS_WGS84))
    log(f"   {len(ids):,} AADT ids in bounding box, {sum(map(len, frames)):,} returned")
    a = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=CRS_WGS84)
    a.to_parquet(cache)
    a = a[a.intersects(bnd.geometry.iloc[0].buffer(0.005))]
    save(a, "aadt")


def osm(bnd: gpd.GeoDataFrame) -> None:
    # 500 ft edge buffer, simplified to ~100 ft so the Overpass query stays small
    poly = bnd.to_crs(CRS).buffer(500).simplify(100).to_crs(CRS_WGS84).iloc[0]
    ox.settings.use_cache = True
    ox.settings.cache_folder = str(INTERIM / "osm_cache")
    ox.settings.requests_timeout = 600
    ox.settings.useful_tags_way = list(ox.settings.useful_tags_way) + [
        "cycleway", "cycleway:left", "cycleway:right", "cycleway:both", "bicycle",
        "surface", "lit", "sidewalk", "parking:lane:both"]

    if not GRAPH.exists():
        log("OSM bike network (Overpass; a few minutes)")
        G = ox.graph_from_polygon(poly, network_type="bike", simplify=True, retain_all=False)
        ox.save_graphml(G, GRAPH)
        log(f"   graph: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} directed edges")

    log("OSM traffic control points")
    sig = ox.features_from_polygon(poly, tags={"highway": ["traffic_signals", "stop", "crossing"]})
    sig = sig[sig.geom_type == "Point"].reset_index()
    cols = [c for c in ("highway", "crossing") if c in sig]
    save(sig[cols + ["geometry"]], "osm_signals")

    log("OSM points of interest")
    poi = ox.features_from_polygon(poly, tags={"amenity": True, "shop": True,
                                               "tourism": True, "leisure": ["park", "playground"]})
    poi = poi.reset_index()
    poi["geometry"] = poi.to_crs(CRS).geometry.representative_point().to_crs(CRS_WGS84)
    poi["poi_class"] = (poi.get("amenity").fillna(poi.get("shop").notna().map({True: "shop", False: None}))
                        .fillna(poi.get("tourism")).fillna(poi.get("leisure")))
    cols = [c for c in ("amenity", "shop", "tourism", "leisure", "poi_class") if c in poi]
    save(poi[cols + ["geometry"]].astype({c: str for c in cols}), "osm_pois")


def main(force: bool = False) -> None:
    if force and BASE.exists():
        BASE.unlink()
    have = set(pyogrio.list_layers(BASE)[:, 0]) if BASE.exists() else set()
    bnd = (gpd.read_file(BASE, layer="boundary").to_crs(CRS_WGS84) if "boundary" in have else boundary())
    for layer, fn in (("bike_routes_history", bike_routes), ("divvy_stations", divvy_stations),
                      ("transit_stops", transit_stops), ("aadt", lambda: aadt(bnd))):
        if layer not in have:
            fn()
    if not ({"osm_signals", "osm_pois"} <= have and GRAPH.exists()):
        osm(bnd)
    log("done")


if __name__ == "__main__":
    main(force="--force" in sys.argv)
