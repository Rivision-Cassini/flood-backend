"""HTTP API around the flood model.

    uvicorn flood_backend.app:app --port 8000          # interactive API docs: http://localhost:8000/docs

Endpoints (all JSON unless noted):
  GET  /api/regions                       regions with their defaults and emulator parameters
  POST /api/simulations                   start a simulation job for a region or a rectangle (bbox) drawn on the
                                          map (scenario parameters only, no file paths)
  GET  /api/simulations/{id}              status, summary, PNG frames + bounds for the map
  GET  /api/simulations/{id}/files/...    result files (PNG frames, UI GeoTIFFs, result.json)
  POST /api/simulation (= /api/viewport)  map frontend: simulate the visible map section, wait, answer with the
                                          flood extent as GeoJSON (default inflow, same request = cached answer)
  GET  /api/hazards                       danger zones for routing: deep water (>= 0.5 m) of the latest simulation
  GET  /api/emulator/{region}?q_peak=..   instant map from the trained emulator (stats + image URL)
  GET  /api/emulator/{region}/map.png     the emulator map itself (layer=depth | p_wet | sigma)
"""
from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import time
from collections import OrderedDict
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from .config import load_config
from .jobs import JobManager

CONFIG = load_config()
JOBS = JobManager(CONFIG.results_dir, keep=CONFIG.keep_jobs, acquire_settings=CONFIG.bbox.acquire)
app = FastAPI(title="Flood simulation API", version="0.1.0")


@app.on_event("startup")
def _warm_road_cache():
    """Roads of every region with an emulator into the cache, in the background: the instant emulator answers then
    never wait for OpenStreetMap."""
    import threading
    from .acquire import warm_roads

    def run():
        for rid, r in CONFIG.regions.items():
            if r.available and r.emulator_available:
                try:
                    (south, west), (north, east) = _emulator(rid)[1].bounds
                    warm_roads([west, south, east, north], CONFIG.bbox.acquire)
                except Exception:  # noqa: BLE001
                    pass
    threading.Thread(target=run, daemon=True).start()


# ---------------------------------------------------------------------------------------------- request model
class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Hydrograph(Strict):
    q_peak_m3s: float = Field(gt=0, le=50000)
    q_base_m3s: float | None = Field(None, ge=0)
    t_peak_h: float | None = Field(None, ge=0)
    width_h: float | None = Field(None, gt=0)


class Series(Strict):
    time_h: list[float] = Field(min_length=2, max_length=2000)
    q_m3s: list[float] = Field(min_length=2, max_length=2000)


class Inflow(Strict):
    hydrograph: Hydrograph | None = None
    series: Series | None = None
    scale: float = Field(1.0, gt=0, le=10)

    @model_validator(mode="after")
    def one_kind(self):
        if (self.hydrograph is None) == (self.series is None):
            raise ValueError("give exactly one of hydrograph, series")
        return self


class Modification(Strict):
    type: Literal["raise", "lower", "set"]
    polygon: list[list[float]] = Field(min_length=3, max_length=500)
    dz_m: float | None = Field(None, ge=0, le=50)
    level_m: float | None = None
    crs: str = "EPSG:4326"
    label: str = ""


class Roughness(Strict):
    scale: float = Field(1.0, ge=0.2, le=5)          # factor on the region's roughness
    channel: float | None = Field(None, gt=0, lt=1)


class Polygons(Strict):
    thresholds_m: list[float] = Field(default_factory=lambda: [0.1], min_length=1, max_length=5)
    every_step: bool = False


class Settings(Strict):
    duration_h: float | None = Field(None, gt=0)
    output_every_min: float | None = Field(None, ge=1, le=240)


class River(Strict):
    name: str = Field(min_length=1, max_length=100)    # river name as in OpenStreetMap, e.g. "Ahr"


class SimulationRequest(Strict):
    region: str | None = None                         # a prepared region on the server ...
    bbox: list[float] | None = Field(None, min_length=4, max_length=4)   # ... or a rectangle [W, S, E, N] (WGS84)
    river: River | None = None                        # bbox only: which river (default: longest crossing the box)
    name: str | None = None
    inflow: Inflow | None = None                      # default: the region's default inflow
    roughness: Roughness | None = None
    modifications: list[Modification] = Field(default_factory=list, max_length=50)
    simulation: Settings | None = None
    polygons: Polygons | None = None                  # flood extent polygons: depth thresholds, per time step

    @model_validator(mode="after")
    def region_or_bbox(self):
        if (self.region is None) == (self.bbox is None):
            raise ValueError("give exactly one of region, bbox")
        if self.river is not None and self.bbox is None:
            raise ValueError("river can only be chosen together with bbox")
        if self.bbox is not None:
            w, s, e, n = self.bbox
            if not (-180 <= w < e <= 180 and -90 <= s < n <= 90):
                raise ValueError("bbox must be [west, south, east, north] in degrees (WGS84) with west < east and "
                                 "south < north")
            if self.inflow is None:
                raise ValueError("a bbox request needs inflow (the discharge where the river enters the box)")
        return self


def _region(rid):
    r = CONFIG.regions.get(rid)
    if r is None:
        raise HTTPException(404, f"unknown region '{rid}'")
    return r


def _check_bbox(req: SimulationRequest):
    from .acquire import bbox_size_km
    b = CONFIG.bbox
    wk, hk = bbox_size_km(req.bbox)
    if max(wk, hk) > b.max_side_km:
        raise HTTPException(422, f"rectangle is {wk:.1f} x {hk:.1f} km; the server allows at most "
                                 f"{b.max_side_km:g} km per side")
    if min(wk, hk) < b.min_side_km:
        raise HTTPException(422, f"rectangle is {wk:.1f} x {hk:.1f} km; it needs at least {b.min_side_km:g} km per side")
    w, s, e, n = req.bbox
    aw, as_, ae, an = b.area
    if not (aw <= w and e <= ae and as_ <= s and n <= an):
        raise HTTPException(422, f"rectangle lies outside the area this server covers ({aw}..{ae} E, {as_}..{an} N); "
                                 "bbox is [west, south, east, north], longitude first")
    for i, m in enumerate(req.modifications):
        if m.crs.upper() in ("EPSG:4326", "OGC:CRS84") and not all(w <= x <= e and s <= y <= n for x, y, *_ in m.polygon):
            raise HTTPException(422, f"modifications[{i}] lies (partly) outside the rectangle")


def build_bbox_scenario(req: SimulationRequest):
    """bbox request -> scenario dict without terrain and land cover; the job fills them in after fetching the
    data (flood_backend.acquire). Everything else is checked now, so a bad request fails before any download."""
    _check_bbox(req)
    b = CONFIG.bbox
    rough = dict(b.roughness)
    if req.roughness:
        rough["scale"] = req.roughness.scale
        if req.roughness.channel:
            rough["channel"] = req.roughness.channel
    sim = {**b.defaults.get("simulation", {}), **(req.simulation.model_dump(exclude_none=True) if req.simulation else {})}
    if sim.get("duration_h", 20) > CONFIG.max_duration_h:
        raise HTTPException(422, f"duration_h above the server limit of {CONFIG.max_duration_h} h")
    sim["backend"] = CONFIG.backend
    w, s, e, n = req.bbox
    d = dict(version=1, name=req.name or f"Area {w:.3f}, {s:.3f} - {e:.3f}, {n:.3f}",
             inflow=req.inflow.model_dump(exclude_none=True), roughness=rough,
             modifications=[m.model_dump(exclude_none=True) for m in req.modifications], simulation=sim,
             output=dict(polygons=req.polygons.model_dump()) if req.polygons else {})
    from flood_modeling.scenario import validate
    try:
        validate(dict(d, terrain=dict(dem="(fetched)", river="(fetched)")))
    except ValueError as e:
        raise HTTPException(422, str(e))
    return d


def build_scenario(req: SimulationRequest):
    """Request + server-side region -> scenario dict for flood_modeling (paths only from the server config)."""
    r = _region(req.region)
    if not r.available:
        raise HTTPException(409, f"region '{r.id}' has no data on this server")
    rough = r.roughness_abs()
    if req.roughness:
        rough["scale"] = rough.get("scale", 1.0) * req.roughness.scale
        if req.roughness.channel:
            rough["channel"] = req.roughness.channel
    inflow = req.inflow.model_dump(exclude_none=True) if req.inflow else copy.deepcopy(r.defaults["inflow"])
    sim = {**r.defaults.get("simulation", {}), **(req.simulation.model_dump(exclude_none=True) if req.simulation else {})}
    if sim.get("duration_h", 20) > CONFIG.max_duration_h:
        raise HTTPException(422, f"duration_h above the server limit of {CONFIG.max_duration_h} h")
    sim["backend"] = CONFIG.backend
    mods = [m.model_dump(exclude_none=True) for m in req.modifications]
    d = dict(version=1, name=req.name or f"{r.name}", terrain=r.terrain_abs(), roughness=rough, inflow=inflow,
             modifications=mods, simulation=sim,
             output=dict(polygons=req.polygons.model_dump()) if req.polygons else {})
    from flood_modeling.scenario import validate
    try:
        validate(d)
    except ValueError as e:
        raise HTTPException(422, str(e))
    return d


# ---------------------------------------------------------------------------------------------- regions
@app.get("/api/health")
def health():
    return dict(ok=True, regions=len(CONFIG.regions), jobs=len(JOBS.jobs),
                bbox=dict(max_side_km=CONFIG.bbox.max_side_km, min_side_km=CONFIG.bbox.min_side_km))


@app.get("/api/regions")
def regions():
    return [region_info(rid) for rid in CONFIG.regions]


@app.get("/api/regions/{rid}")
def region_info(rid: str):
    r = _region(rid)
    info = dict(id=r.id, name=r.name, available=r.available, defaults=r.defaults, emulator=None)
    if r.available:
        info["bounds"] = _overlay_for_dem(r).bounds
    if r.emulator_available:
        em, _ = _emulator(rid)
        info["emulator"] = dict(parameters=[dict(name=n, min=float(lo), max=float(hi)) for n, lo, hi in
                                            zip(em.names, em.x_min, em.x_max)])
    return info


_OVERLAYS = {}


def _overlay_for_dem(r):
    if r.id not in _OVERLAYS:
        import rasterio
        from .render import Overlay
        with rasterio.open(r.path(r.terrain["dem"])) as s:
            _OVERLAYS[r.id] = Overlay(s.transform, s.crs, s.shape)
    return _OVERLAYS[r.id]


# ---------------------------------------------------------------------------------------------- simulations
@app.post("/api/simulations", status_code=202)
def start_simulation(req: SimulationRequest):
    if req.bbox is not None:
        job = JOBS.submit("bbox", build_bbox_scenario(req), bbox=list(req.bbox),
                          river=req.river.name if req.river else None)
    else:
        job = JOBS.submit(req.region, build_scenario(req))
    return dict(id=job.id, status=job.status, url=f"/api/simulations/{job.id}")


@app.get("/api/simulations")
def list_simulations():
    return sorted((j.public() for j in JOBS.jobs.values()), key=lambda j: -j["created"])


@app.get("/api/simulations/{job_id}")
def simulation(job_id: str):
    j = JOBS.get(job_id)
    if j is None:
        raise HTTPException(404, "unknown job")
    d = j.public()
    base = f"/api/simulations/{job_id}/files"
    d["frames"] = [dict(f, url=f"{base}/{f['image']}") for f in j.frames]
    if (JOBS.folder(job_id) / "input" / "region.geojson").exists():
        d["region_url"] = f"{base}/input/region.geojson"          # rectangle + river course used
    if j.status == "done":
        d["max_depth_url"] = f"{base}/max_depth.png"
        d["result_json_url"] = f"{base}/ui/result.json"
        d["extent_url"] = f"{base}/ui/flood_extent.geojson"
        if j.roads:
            d["roads_url"] = f"{base}/{j.roads}"
        if (JOBS.folder(job_id) / "ui" / "flood_extent_steps.geojson").exists():
            d["extent_steps_url"] = f"{base}/ui/flood_extent_steps.geojson"
    return d


@app.get("/api/simulations/{job_id}/files/{path:path}")
def simulation_file(job_id: str, path: str):
    folder = JOBS.folder(job_id).resolve()
    f = (folder / path).resolve()
    if not f.is_relative_to(folder) or not f.is_file():
        raise HTTPException(404, "no such file")
    return FileResponse(f)


# ---------------------------------------------------------------------------------------------- map frontend
class ViewRequest(BaseModel):
    """What the map frontend sends for its "simulate" button: the visible map section, optionally parameters."""
    model_config = ConfigDict(extra="ignore")                 # e.g. "zoom": accepted, not needed
    bbox: list[float] = Field(min_length=4, max_length=4)    # visible section [W, S, E, N] (WGS84)
    center: list[float] | None = Field(None, min_length=2, max_length=2)   # map centre [lng, lat]
    river: River | None = None
    inflow: Inflow | None = None                              # default: bbox.defaults.inflow in regions.json
    roughness: Roughness | None = None
    simulation: Settings | None = None
    name: str | None = None
    # "auto": emulator (instant) where a region with a trained emulator covers the map centre and the parameters
    # lie in its training range, otherwise the full simulation; "emulator" / "simulation" force one of them
    mode: Literal["auto", "emulator", "simulation"] = "auto"


def fit_bbox(bbox, center=None):
    """Fit the map section into the allowed side lengths (bbox.min_side_km .. max_side_km): a section that is too
    large (zoomed out) is cut to the maximum around the map centre, a too small one is widened."""
    from .acquire import bbox_size_km
    w, s, e, n = bbox
    if not (-180 <= w < e <= 180 and -90 <= s < n <= 90):
        raise HTTPException(422, "bbox must be [west, south, east, north] in degrees (WGS84) with west < east and "
                                 "south < north")
    cx, cy = center if center and w <= center[0] <= e and s <= center[1] <= n else ((w + e) / 2, (s + n) / 2)
    wk, hk = bbox_size_km(bbox)
    lo_km, hi_km = CONFIG.bbox.min_side_km * 1.001, CONFIG.bbox.max_side_km * 0.999

    def side(a, b, c, km):
        target = min(max(km, lo_km), hi_km)
        if target == km:
            return a, b
        half = (b - a) * target / km / 2                      # degrees, at this latitude
        return c - half, c + half

    w, e = side(w, e, cx, wk)
    s, n = side(s, n, cy, hk)
    return [round(v, 5) for v in (w, s, e, n)]


def _zone(fc, min_depth_m):
    """Keep one zone of an extent FeatureCollection: the smallest depth threshold >= min_depth_m."""
    ts = sorted({f["properties"].get("min_depth_m", 0.0) for f in fc["features"]})
    pick = next((t for t in ts if t >= min_depth_m - 1e-9), None)
    fc["features"] = [f for f in fc["features"] if f["properties"].get("min_depth_m", 0.0) == pick]
    return fc


@app.post("/api/simulation")
@app.post("/api/viewport")                                    # the frontend's name for the same call
async def simulate_view(view: ViewRequest):
    """Simulate the visible map section and answer with the flooded area (>= 0.1 m) as GeoJSON polygons (WGS84).

    Waits for the job (data download + simulation, a few minutes) up to sync_timeout_s. The same request again
    returns the finished result at once, or keeps waiting for the running job (e.g. after a 504). The member
    "simulation" in the answer holds the job id, the rectangle actually simulated and the summary."""
    bbox = fit_bbox(view.bbox, view.center)
    inflow = view.inflow.model_dump(exclude_none=True) if view.inflow else CONFIG.bbox.defaults.get("inflow")
    if inflow is None:
        raise HTTPException(422, "send inflow: the server has no default inflow for rectangles (bbox.defaults.inflow)")
    body = dict(bbox=bbox, inflow=inflow, name=view.name, polygons=dict(thresholds_m=[0.1, 0.5]))
    for k in ("river", "roughness", "simulation"):
        if getattr(view, k) is not None:
            body[k] = getattr(view, k).model_dump(exclude_none=True)
    try:
        req = SimulationRequest.model_validate(body)
    except ValidationError as e:
        raise HTTPException(422, "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()))
    if view.mode != "simulation":
        job, cached = _emulator_view(view, req, bbox)
        if job is not None:
            return _view_answer(job, bbox, view, cached, inflow)
        if view.mode == "emulator":
            raise HTTPException(422, "no emulator for this map section or these parameters (outside the trained "
                                     "region or range); use mode auto or simulation")
    key = hashlib.sha1(json.dumps(req.model_dump(exclude={"name"}), sort_keys=True).encode()).hexdigest()[:16]
    job = JOBS.find(key)
    cached = job is not None and job.status == "done"
    if job is None:
        job = JOBS.submit("bbox", build_bbox_scenario(req), bbox=bbox, river=req.river.name if req.river else None,
                          key=key)
    deadline = time.monotonic() + CONFIG.sync_timeout_s
    while job.status not in ("done", "failed"):
        if time.monotonic() > deadline:
            raise HTTPException(504, dict(message="simulation still running: send the same request again to keep "
                                                  "waiting, or poll url", id=job.id, url=f"/api/simulations/{job.id}",
                                          status=job.status, stage=job.stage, progress=job.progress))
        await asyncio.sleep(0.5)
    if job.status == "failed":
        raise HTTPException(422, f"simulation failed: {job.error}")
    return _view_answer(job, bbox, view, cached, inflow)


def _view_answer(job, bbox, view, cached, inflow):
    fc = _zone(json.loads((JOBS.folder(job.id) / job.extent).read_text()), 0.0)
    fc["simulation"] = dict(id=job.id, url=f"/api/simulations/{job.id}", method=job.method, bbox=bbox,
                            requested_bbox=view.bbox, cached=cached, inflow=inflow, summary=job.summary,
                            hazards_url=f"/api/hazards?job={job.id}",
                            roads_url=f"/api/roads?job={job.id}" if job.roads else None, roads_summary=job.roads_summary,
                            roads_error=job.roads_error)
    return JSONResponse(fc, media_type="application/geo+json")


# ---------------------------------------------------------------------------------------------- emulator for the map
def _emulator_region(bbox):
    """Region with a trained emulator whose area contains the centre of bbox, or None."""
    w, s, e, n = bbox
    cx, cy = (w + e) / 2, (s + n) / 2
    for rid, r in CONFIG.regions.items():
        if not (r.available and r.emulator_available):
            continue
        (south, west), (north, east) = _emulator(rid)[1].bounds
        if west <= cx <= east and south <= cy <= north:
            return rid
    return None


def _emulator_params(req, em):
    """Request -> emulator parameters (q_peak, width_h, n_scale), or None if the request cannot be emulated."""
    h = req.inflow.hydrograph if req.inflow else None
    if h is None:                                              # time series inflow: only the simulation
        return None
    from flood_modeling.scenario import HYDROGRAPH_DEFAULTS
    vals = dict(q_peak=h.q_peak_m3s * req.inflow.scale, width_h=h.width_h or HYDROGRAPH_DEFAULTS["width_h"],
                n_scale=req.roughness.scale if req.roughness else 1.0)
    if req.modifications or any(n not in vals for n in em.names):
        return None                                            # terrain changes or other parameters: simulate
    return [float(vals[n]) for n in em.names]


def _emulator_view(view, req, bbox):
    """(job, cached) answered by the emulator, or (None, False) if it cannot answer this request."""
    rid = _emulator_region(bbox)
    if rid is None:
        return None, False
    em, ov = _emulator(rid)
    x = _emulator_params(req, em)
    if x is None:
        return None, False
    key = hashlib.sha1(json.dumps(dict(emulator=rid, x=[round(v, 4) for v in x], bbox=bbox)).encode()).hexdigest()[:16]
    job = JOBS.find(key)
    if job is not None and job.status == "done":
        return job, True
    t0 = time.perf_counter()
    depth, unc = em.predict(np.array(x), return_uncertainty=True)
    if not unc["in_domain"] and view.mode != "emulator":
        return None, False                                     # outside the training range: simulate instead
    job = JOBS.add_finished(rid, key, bbox, "emulator",
                            lambda folder: _write_emulator_result(folder, rid, em, ov, depth, unc, x, bbox, t0))
    return (job, False) if job.status == "done" else (None, False)


def _write_emulator_result(folder, rid, em, ov, depth, unc, x, bbox, t0):
    from rasterio.warp import transform_bounds
    from flood_modeling.extent import extent_geojson
    from flood_modeling.roads import flooded_roads
    from .acquire import fetch_roads
    T, crs = ov.src
    ny, nx = depth.shape
    dx = abs(T.a)
    left, bottom, right, top = transform_bounds("EPSG:4326", crs, *bbox, densify_pts=21)
    xc = T.c + (np.arange(nx) + 0.5) * T.a
    yc = T.f + (np.arange(ny) + 0.5) * T.e
    view = ((yc >= bottom) & (yc <= top))[:, None] & ((xc >= left) & (xc <= right))[None, :]
    d = np.where(view, np.nan_to_num(depth), 0.0)              # the map section only
    params = dict(zip(em.names, x))
    fc = extent_geojson(d, T, crs, thresholds=[0.1, 0.5], properties=dict(region=rid, method="emulator", **params))
    (folder / "ui" / "flood_extent.geojson").write_text(json.dumps(fc))
    ov.png(d, path=folder / "max_depth.png")
    out = dict(extent="ui/flood_extent.geojson", bounds=ov.bounds,
               frames=[dict(t_min=None, label="maximum", image="max_depth.png")])
    try:                                                       # roads of the whole region (network), shown in the view
        (south, west), (north, east) = ov.bounds
        rf = flooded_roads(fetch_roads([west, south, east, north], CONFIG.bbox.acquire), np.nan_to_num(depth), T, crs,
                           properties=dict(region=rid, method="emulator"))
        rf = _roads_in_view(rf, bbox)
        (folder / "ui" / "roads.geojson").write_text(json.dumps(rf))
        out.update(roads="ui/roads.geojson", roads_summary=rf["properties"])
    except Exception as e:  # noqa: BLE001 - roads are an extra
        out["roads_error"] = f"{type(e).__name__}: {e}"
    wet = d > 0.1
    out["summary"] = dict(name=f"Emulator {rid}", method="emulator", parameters=params,
                          flooded_km2=round(float(wet.sum() * dx * dx / 1e6), 3),
                          max_depth_m=round(float(d.max()), 2), in_domain=bool(unc["in_domain"]),
                          max_sigma_m=round(float(np.max(np.where(view, unc["sigma"], 0))), 3),
                          runtime_s=round(time.perf_counter() - t0, 2), backend="emulator")
    if out.get("roads_summary"):
        rs = out["roads_summary"]
        out["summary"].update(flooded_roads_km=rs["flooded_km"], impassable_roads_km=rs["impassable_km"],
                              cut_off_roads_km=rs["cut_off_km"], cut_off_areas=len(rs["cut_off_areas"]))
    return out


def _roads_in_view(fc, bbox, pad=0.002):
    """Keep the road pieces that touch bbox and recompute the summary for them."""
    w, s, e, n = bbox
    inside = lambda c: w - pad <= c[0] <= e + pad and s - pad <= c[1] <= n + pad  # noqa: E731
    feats = [f for f in fc["features"] if any(inside(c) for c in f["geometry"]["coordinates"])]
    km = lambda fs: round(sum(f["properties"]["length_m"] for f in fs) / 1000, 2)  # noqa: E731
    fl = [f for f in feats if f["properties"]["kind"] != "cut_off"]
    p = dict(fc["properties"], flooded_km=km(fl), impassable_km=km([f for f in fl if f["properties"]["impassable"]]),
             cut_off_km=km([f for f in feats if f["properties"]["kind"] == "cut_off"]),
             cut_off_areas=[a for a in fc["properties"]["cut_off_areas"] if inside(a["center"])],
             impassable_roads=sorted({f["properties"].get("ref") or f["properties"].get("name") for f in fl
                                      if f["properties"]["impassable"]
                                      and (f["properties"].get("ref") or f["properties"].get("name"))}))
    return dict(type="FeatureCollection", features=feats, properties=p)


@app.get("/api/hazards")
def hazards(job: str | None = None, min_depth_m: float = 0.5):
    """Danger zones for routing: where the latest finished simulation (or ?job=<id>) has water at least min_depth_m
    deep (default 0.5 m: impassable on foot and by car), as GeoJSON polygons. Empty before the first simulation."""
    j = JOBS.get(job) if job else JOBS.latest_done()
    if job and (j is None or j.status != "done"):
        raise HTTPException(404, "unknown or unfinished job")
    fc = dict(type="FeatureCollection", features=[])
    if j is not None and j.extent and (JOBS.folder(j.id) / j.extent).is_file():
        fc = _zone(json.loads((JOBS.folder(j.id) / j.extent).read_text()), min_depth_m)
        fc["simulation"] = dict(id=j.id, url=f"/api/simulations/{j.id}", min_depth_m=min_depth_m)
    return JSONResponse(fc, media_type="application/geo+json")


@app.get("/api/roads")
def roads(job: str | None = None, impassable_only: bool = False, kind: str | None = None):
    """Flooded and cut-off roads of the latest finished simulation (or ?job=<id>) as GeoJSON lines (WGS84).
    Feature property kind: "impassable" (water >= 0.3 m), "wet" (flooded, shallower) or "cut_off" (dry, but every
    way out is flooded); plus name, ref, highway, max_depth_m, flooded_from_min, impassable_from_min.
    kind=impassable,cut_off keeps only these kinds; impassable_only=true = kind=impassable.
    Empty before the first simulation."""
    j = JOBS.get(job) if job else max((x for x in JOBS.jobs.values() if x.status == "done" and x.roads),
                                      key=lambda x: x.finished or x.created, default=None)
    if job and (j is None or j.status != "done"):
        raise HTTPException(404, "unknown or unfinished job")
    if j is not None and not j.roads:
        raise HTTPException(404, f"no roads for this job: {j.roads_error or 'not computed'}")
    fc = dict(type="FeatureCollection", features=[])
    if j is not None:
        fc = json.loads((JOBS.folder(j.id) / j.roads).read_text())
        kinds = {"impassable"} if impassable_only else ({k.strip() for k in kind.split(",")} if kind else None)
        if kinds:
            fc["features"] = [f for f in fc["features"]
                              if f["properties"].get("kind", "impassable" if f["properties"].get("impassable")
                                                     else "wet") in kinds]
        fc["simulation"] = dict(id=j.id, url=f"/api/simulations/{j.id}")
    return JSONResponse(fc, media_type="application/geo+json")


# ---------------------------------------------------------------------------------------------- emulator
_EMULATORS = {}
_CACHE: OrderedDict = OrderedDict()


def _emulator(rid):
    if rid not in _EMULATORS:
        r = _region(rid)
        if not r.emulator_available:
            raise HTTPException(404, f"no emulator for region '{rid}'")
        import rasterio
        from rasterio.transform import Affine
        from .render import Overlay
        from flood_emulator.emulator import FloodEmulator
        em = FloodEmulator.load(r.path(r.emulator["model"]))
        c = int(r.emulator.get("coarsen", 1))
        with rasterio.open(r.path(r.emulator["grid"])) as s:
            transform, crs = s.transform * Affine.scale(c), s.crs
        _EMULATORS[rid] = (em, Overlay(transform, crs, em.shape))
    return _EMULATORS[rid]


def _predict(rid, request: Request):
    em, ov = _emulator(rid)
    q = request.query_params
    x = []
    for n, lo, hi in zip(em.names, em.x_min, em.x_max):
        try:
            x.append(float(q[n]) if n in q else 0.5 * (lo + hi))
        except ValueError:
            raise HTTPException(422, f"parameter {n} must be a number")
    key = (rid, tuple(round(v, 6) for v in x))
    if key not in _CACHE:
        depth, unc = em.predict(np.array(x), return_uncertainty=True)
        _CACHE[key] = (depth, unc)
        if len(_CACHE) > 32:
            _CACHE.popitem(last=False)
    _CACHE.move_to_end(key)
    return em, ov, dict(zip(em.names, x)), *_CACHE[key]


@app.get("/api/emulator/{rid}")
def emulator(rid: str, request: Request):
    em, ov, params, depth, unc = _predict(rid, request)
    dx = abs(ov.src[0].a)
    query = "&".join(f"{k}={v:g}" for k, v in params.items())
    return dict(region=rid, parameters=params, in_domain=bool(unc["in_domain"]),
                flooded_km2=round(float(np.nansum(depth > 0.1) * dx * dx / 1e6), 3),
                max_depth_m=round(float(np.nanmax(depth)), 2), max_sigma_m=round(float(unc["max_sigma"]), 3),
                bounds=ov.bounds, image_url=f"/api/emulator/{rid}/map.png?{query}",
                extent_url=f"/api/emulator/{rid}/extent.geojson?{query}",
                probability_url=f"/api/emulator/{rid}/map.png?{query}&layer=p_wet")


@app.get("/api/emulator/{rid}/extent.geojson")
def emulator_extent(rid: str, request: Request, thresholds: str = "0.1"):
    """Flood extent of the emulator map as GeoJSON polygons (WGS84), one zone per threshold, e.g. thresholds=0.1,0.5."""
    from flood_modeling.extent import extent_geojson
    try:
        ts = [float(t) for t in thresholds.split(",") if t.strip()][:5]
    except ValueError:
        raise HTTPException(422, "thresholds must be numbers separated by commas")
    em, ov, params, depth, unc = _predict(rid, request)
    fc = extent_geojson(depth, ov.src[0], ov.src[1], thresholds=ts or [0.1], properties=dict(region=rid, **params))
    return JSONResponse(fc, media_type="application/geo+json")


@app.get("/api/emulator/{rid}/map.png")
def emulator_map(rid: str, request: Request, layer: Literal["depth", "p_wet", "sigma"] = "depth"):
    em, ov, params, depth, unc = _predict(rid, request)
    if layer == "depth":
        png = ov.png(depth)
    elif layer == "p_wet":
        png = ov.png(unc["p_wet"], vmin=0, vmax=1, threshold=0.02, cmap="RdYlBu_r")
    else:
        png = ov.png(unc["sigma"], vmin=0, vmax=0.5, threshold=0.005, cmap="magma_r")
    return Response(png, media_type="image/png", headers={"Cache-Control": "max-age=3600"})

