"""Download the OSM bike network for Chicago as it stood at 31 Dec 2023 23:59:59 UTC (Overpass attic query).
Same polygon, network type, simplification and tags as 02_download_gis_layers.osm(); only the date differs."""
import importlib
import osmnx as ox
import geopandas as gpd
from config import CRS, CRS_WGS84, INTERIM, log
g02 = importlib.import_module("02_download_gis_layers")
DATE = "2023-12-31T23:59:59Z"

def main():
    bnd = gpd.read_file(INTERIM / "base_layers.gpkg", layer="boundary")
    poly = bnd.to_crs(CRS).buffer(500).simplify(100).to_crs(CRS_WGS84).iloc[0]
    ox.settings.use_cache = True
    ox.settings.cache_folder = str(INTERIM / "osm_cache_2023")
    ox.settings.requests_timeout = 900
    ox.settings.overpass_settings = '[out:json][timeout:{timeout}][date:"' + DATE + '"]{maxsize}'
    ox.settings.useful_tags_way = list(ox.settings.useful_tags_way) + [
        "cycleway", "cycleway:left", "cycleway:right", "cycleway:both", "bicycle",
        "surface", "lit", "sidewalk", "parking:lane:both"]
    log(f"OSM bike network at {DATE} (Overpass attic)")
    G = ox.graph_from_polygon(poly, network_type="bike", simplify=True, retain_all=False)
    ox.save_graphml(G, INTERIM / "osm_bike.graphml")
    log(f"   graph: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} directed edges")

if __name__ == "__main__":
    main()
