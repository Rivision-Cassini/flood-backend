"""Data acquisition for a rectangle drawn on the map: bbox (WGS84) -> terrain, river and land cover files.

This is the interface to the data package (flood_data). The backend only relies on

    acquire(bbox, folder, river=None, settings=None, progress=None) -> {"dem", "river", "landcover", "info"}

and, after the simulation, on

    fetch_roads(bbox, settings=None) -> [{"id", "coords": [[lon, lat], ...], "name", "ref", "highway"}, ...]

so the implementation can be swapped for another data pipeline without touching the jobs or the API.

Current implementation (functions from flood_data):
  terrain     DGM1 Rhineland-Palatinate (1 m tiles, averaged to dx) when the box lies fully in RLP,
              otherwise Copernicus DEM GLO-30 (surface model, Europe-wide)
  river       OpenStreetMap: the longest named river that enters and leaves the box (or the one named)
  land cover  ESA WorldCover 10 m on the DEM grid (Manning roughness)
  roads       OpenStreetMap roads for cars (for the flooded-roads layer)
Downloads are cached in settings.cache_dir: DGM1 tiles and the tile index, OSM answers per area.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import threading
from dataclasses import dataclass, field
from pathlib import Path

_LOCK = threading.Lock()            # one acquisition at a time writes into the cache


@dataclass
class AcquireSettings:
    cache_dir: Path = Path("cache")
    dgm1_index: str | None = None                         # Metalink index (URL or file); default: all of RLP
    dgm1_tile_dirs: list = field(default_factory=list)    # folders with DGM1 tiles already on disk
    dx_min: float = 20.0                                  # finest cell size in m
    max_cells: int = 1_000_000                            # coarser cells for large boxes (runtime)
    channel_depth_dgm1: float = 1.0
    channel_depth_glo30: float = 2.0                      # surface model: trees along the river hide the bed


def bbox_size_km(bbox):
    """(width, height) of bbox (W, S, E, N) in km."""
    w, s, e, n = bbox
    lat = math.radians((s + n) / 2)
    return (e - w) * 111.32 * math.cos(lat), (n - s) * 110.54


def cell_size(bbox, settings: AcquireSettings):
    """dx in m: dx_min, coarser in 10 m steps so the grid stays below max_cells."""
    wk, hk = bbox_size_km(bbox)
    need = math.sqrt(wk * hk * 1e6 / settings.max_cells)
    return float(max(settings.dx_min, 10 * math.ceil(need / 10)))


def acquire(bbox, folder, river=None, settings: AcquireSettings | None = None, progress=None):
    """Fetch and prepare the input files for bbox (W, S, E, N, degrees) into folder.
    river: optional river name (OSM); default the longest river crossing the box.
    progress(fraction, message): optional callback. Returns dict(dem, river, landcover, info) with paths."""
    import numpy as np
    from flood_data import osm
    from flood_data.worldcover import write_for_dem

    settings = settings or AcquireSettings()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    cache = Path(settings.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    say = progress or (lambda f, m: None)
    dx = cell_size(bbox, settings)

    say(0.0, "river course (OpenStreetMap)")
    rivers = _osm_rivers(bbox, cache)
    name, line, inside_m = osm.main_river(bbox, name=river, rivers=rivers)
    river_path = folder / "river.geojson"
    osm.write_geojson(line, river_path, name=name)

    say(0.2, "terrain")
    dem_path = folder / "dem.tif"
    dem = _dgm1_rlp(bbox, dem_path, dx, settings, lambda f: say(0.2 + 0.5 * f, "terrain (DGM1)"))
    if dem is None:
        say(0.3, "terrain (Copernicus GLO-30)")
        from flood_data.copernicus_dem import ATTRIBUTION, download_glo30
        dx = max(dx, 30.0)
        download_glo30(bbox, dem_path, dx=dx)
        dem = dict(source="Copernicus DEM GLO-30 (surface model)", attribution=ATTRIBUTION,
                   channel_depth_m=settings.channel_depth_glo30)

    say(0.75, "land cover (ESA WorldCover)")
    lc_path = folder / "worldcover.tif"
    shares = write_for_dem(dem_path, lc_path)
    from flood_data.worldcover import ATTRIBUTION as WC
    say(1.0, "data ready")
    info = dict(bbox=list(bbox), dx_m=dx, terrain=dem["source"], river=name, river_km_inside=round(inside_m / 1000, 1),
                channel_depth_m=dem["channel_depth_m"], landcover_shares=shares,
                attribution=[dem["attribution"], osm.ATTRIBUTION, WC])
    _write_region(folder / "region.geojson", bbox, np.asarray(line), info)
    (folder / "inputs.json").write_text(json.dumps(info, indent=1, ensure_ascii=False))
    return dict(dem=str(dem_path), river=str(river_path), landcover=str(lc_path), info=info)


def _osm_rivers(bbox, cache):
    """OSM rivers around bbox, cached per (rounded) area: Overpass answers take 10-60 s."""
    from flood_data import osm
    w, s, e, n = bbox
    pad = 0.05
    area = (math.floor((w - pad) * 20) / 20, math.floor((s - pad) * 20) / 20,
            math.ceil((e + pad) * 20) / 20, math.ceil((n + pad) * 20) / 20)
    f = cache / "osm" / (hashlib.sha1(json.dumps(area).encode()).hexdigest()[:16] + ".json")
    if f.exists():
        import numpy as np
        return {k: [np.array(l) for l in v] for k, v in json.loads(f.read_text()).items()}
    rivers = osm.fetch_all_rivers(area)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({k: [l.tolist() for l in v] for k, v in rivers.items()}))
    return rivers


def fetch_roads(bbox, settings: AcquireSettings | None = None):
    """Roads for cars in bbox (W, S, E, N) from OpenStreetMap. List of dicts {id, coords [[lon, lat], ...], name,
    ref, highway, bridge, tunnel} (see flood_data.osm.fetch_roads). Cached: an area fetched once (e.g. a whole
    region, see warm_roads) also serves every smaller box inside it, so the map does not wait for OpenStreetMap."""
    from flood_data import osm
    settings = settings or AcquireSettings()
    folder = Path(settings.cache_dir) / "osm_roads"
    index_f = folder / "index.json"
    index = json.loads(index_f.read_text()) if index_f.exists() else {}
    w, s, e, n = bbox
    for name, (aw, as_, ae, an) in index.items():                     # a cached area that contains the box
        if aw <= w and as_ <= s and e <= ae and n <= an and (folder / name).exists():
            roads = json.loads((folder / name).read_text())
            return [r for r in roads if _touches(r["coords"], bbox)]
    area = (math.floor(w * 50) / 50, math.floor(s * 50) / 50, math.ceil(e * 50) / 50, math.ceil(n * 50) / 50)
    name = hashlib.sha1(json.dumps(dict(area=area, v=2)).encode()).hexdigest()[:16] + ".json"
    roads = osm.fetch_roads(area)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(json.dumps(roads))
    with _LOCK:
        index = json.loads(index_f.read_text()) if index_f.exists() else {}
        index[name] = list(area)
        index_f.write_text(json.dumps(index))
    return roads


def warm_roads(bbox, settings: AcquireSettings | None = None):
    """Fetch and cache the roads of a whole region once (e.g. at server start), so later boxes inside it are
    answered from the cache. Returns the number of roads, or an error message."""
    try:
        return len(fetch_roads(bbox, settings))
    except Exception as e:  # noqa: BLE001 - OpenStreetMap busy: the next request tries again
        return f"{type(e).__name__}: {e}"


def _touches(coords, bbox, pad=0.002):
    w, s, e, n = bbox
    return any(w - pad <= x <= e + pad and s - pad <= y <= n + pad for x, y in coords)


def _dgm1_rlp(bbox, out_path, dx, settings: AcquireSettings, progress):
    """DGM1 mosaic if every 1 km tile of the box is in the RLP index, else None."""
    from flood_data import dgm1_rlp
    from flood_data.mosaic import mosaic_tiles

    w, e = bbox[0], bbox[2]
    if not (5.5 < w and e < 9.0):                     # RLP lies in UTM zone 32; quick reject elsewhere
        return None
    with _LOCK:
        if settings.dgm1_index:
            tiles = dgm1_rlp.read_index(settings.dgm1_index)
        else:
            tiles = dgm1_rlp.read_index(dgm1_rlp.STATE_INDEX, cache=Path(settings.cache_dir) / "dgm1_rlp_index.meta4")
        bounds = dgm1_rlp.bounds_from_wgs84(bbox)
        sel = dgm1_rlp.tiles_for_bounds(tiles, bounds)
        left, bottom, right, top = bounds
        expected = (math.ceil(right / 1000) - math.floor(left / 1000)) * (math.ceil(top / 1000) - math.floor(bottom / 1000))
        if len({(t["east_km"], t["north_km"]) for t in sel}) < expected:
            return None                                # box (partly) outside RLP or outside the index
        sel = _newest_per_tile(sel)
        tile_dir = Path(settings.cache_dir) / "dgm1_rlp"
        paths, missing = [], []
        for t in sel:
            p = next((Path(d) / t["name"] for d in [tile_dir, *settings.dgm1_tile_dirs]
                      if (Path(d) / t["name"]).exists()), None)
            (paths.append(p) if p else missing.append(t))
        for k in range(0, len(missing), 12):           # in chunks, for progress
            paths += dgm1_rlp.download_tiles(missing[k:k + 12], tile_dir)
            progress(min(len(paths), len(sel)) / len(sel) * 0.8)
        progress(0.8)
        mosaic_tiles(paths, out_path, dx, bounds=bounds, source="DGM1 RLP")
    progress(1.0)
    year = dt.date.today().year
    return dict(source=f"DGM1 Rhineland-Palatinate ({len(sel)} tiles, survey {min(t['year'] for t in sel)}-"
                       f"{max(t['year'] for t in sel)})",
                attribution=dgm1_rlp.ATTRIBUTION.format(year=year), channel_depth_m=settings.channel_depth_dgm1)


def _newest_per_tile(tiles):
    best = {}
    for t in tiles:
        k = (t["east_km"], t["north_km"])
        if k not in best or t["year"] > best[k]["year"]:
            best[k] = t
    return list(best.values())


def _write_region(path, bbox, line, info):
    """Rectangle + river course used for the run, for the map (GeoJSON, WGS84)."""
    import numpy as np
    w, s, e, n = bbox
    ins = (line[:, 0] > w) & (line[:, 0] < e) & (line[:, 1] > s) & (line[:, 1] < n)
    line = line[max(0, int(ins.argmax()) - 1): len(ins) - int(ins[::-1].argmax()) + 1]   # only the part in the box
    fc = dict(type="FeatureCollection", features=[
        dict(type="Feature", properties=dict(kind="area", **{k: v for k, v in info.items() if k != "landcover_shares"}),
             geometry=dict(type="Polygon", coordinates=[[[w, s], [e, s], [e, n], [w, n], [w, s]]])),
        dict(type="Feature", properties=dict(kind="river", name=info["river"]),
             geometry=dict(type="LineString", coordinates=[[round(x, 6), round(y, 6)] for x, y in line]))])
    Path(path).write_text(json.dumps(fc))
