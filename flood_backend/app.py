"""HTTP API around the flood model.

    uvicorn flood_backend.app:app --port 8000          # interactive API docs: http://localhost:8000/docs

Endpoints (all JSON unless noted):
  GET  /api/regions                       regions with their defaults and emulator parameters
  POST /api/simulations                   start a simulation job (scenario parameters only, no file paths)
  GET  /api/simulations/{id}              status, summary, PNG frames + bounds for the map
  GET  /api/simulations/{id}/files/...    result files (PNG frames, UI GeoTIFFs, result.json)
  GET  /api/emulator/{region}?q_peak=..   instant map from the trained emulator (stats + image URL)
  GET  /api/emulator/{region}/map.png     the emulator map itself (layer=depth | p_wet | sigma)
"""
from __future__ import annotations

import copy
from collections import OrderedDict
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .config import load_config
from .jobs import JobManager

CONFIG = load_config()
JOBS = JobManager(CONFIG.results_dir, keep=CONFIG.keep_jobs)
app = FastAPI(title="Flood simulation API", version="0.1.0")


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


class SimulationRequest(Strict):
    region: str
    name: str | None = None
    inflow: Inflow | None = None                      # default: the region's default inflow
    roughness: Roughness | None = None
    modifications: list[Modification] = Field(default_factory=list, max_length=50)
    simulation: Settings | None = None
    polygons: Polygons | None = None                  # flood extent polygons: depth thresholds, per time step


def _region(rid):
    r = CONFIG.regions.get(rid)
    if r is None:
        raise HTTPException(404, f"unknown region '{rid}'")
    return r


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
    return dict(ok=True, regions=len(CONFIG.regions), jobs=len(JOBS.jobs))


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
    if j.status == "done":
        d["max_depth_url"] = f"{base}/max_depth.png"
        d["result_json_url"] = f"{base}/ui/result.json"
        d["extent_url"] = f"{base}/ui/flood_extent.geojson"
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

