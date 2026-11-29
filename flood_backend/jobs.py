"""Simulation jobs: a request becomes a scenario, runs in a background worker and writes its results to
results/<job id>/ (UI export of flood_modeling + PNG frames + job.json). One worker: the GPU runs one job at a
time, the others wait in the queue. Finished jobs are reloaded after a restart.

Jobs for a rectangle drawn on the map (bbox) first fetch their input data (status "acquiring", files in
results/<job id>/input/), then simulate ("running"). `stage` and `progress` (0..1) tell the client where it is."""
from __future__ import annotations

import json
import shutil
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Job:
    id: str
    region: str
    scenario: dict
    status: str = "queued"            # queued | acquiring | running | done | failed
    created: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None
    error: str | None = None
    summary: dict | None = None
    frames: list = field(default_factory=list)       # [{"t_min": .., "image": "frame_0000.png"}]
    bounds: list | None = None                       # [[S, W], [N, E]]
    extent: str | None = None                        # flood extent polygons (GeoJSON, WGS84)
    bbox: list | None = None                         # [W, S, E, N] for a rectangle drawn on the map
    river: str | None = None                         # requested river name (bbox jobs), None = automatic
    stage: str | None = None                         # what the job is doing right now
    progress: float = 0.0                            # 0..1 within the current status
    inputs: dict | None = None                       # bbox jobs: data sources, cell size, river used
    key: str | None = None                           # request fingerprint: same request -> reuse this job
    roads: str | None = None                         # flooded roads (GeoJSON, WGS84), relative to the job folder
    roads_summary: dict | None = None                # flooded_km, impassable_km, impassable_roads, ...
    roads_error: str | None = None                   # roads could not be fetched (the flood result is still fine)
    method: str = "simulation"                       # "simulation" or "emulator"

    def public(self):
        d = asdict(self)
        d.pop("scenario")
        return d


class JobManager:
    def __init__(self, results_dir, keep=50, acquire_settings=None):
        self.acquire_settings = acquire_settings
        self.dir = Path(results_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.keep = keep
        self.jobs: dict[str, Job] = {}
        self.lock = threading.Lock()
        self.pool = ThreadPoolExecutor(max_workers=1)
        for f in sorted(self.dir.glob("*/job.json")):              # results survive a restart
            try:
                j = Job(**json.loads(f.read_text()))
                if j.status in ("queued", "acquiring", "running"):
                    j.status, j.error = "failed", "server restarted while the job was running"
                self.jobs[j.id] = j
            except Exception:
                pass

    def submit(self, region, scenario_dict, bbox=None, river=None, key=None):
        job = Job(id=uuid.uuid4().hex[:12], region=region, scenario=scenario_dict, bbox=bbox, river=river, key=key)
        with self.lock:
            self.jobs[job.id] = job
        self._save(job)
        self.pool.submit(self._run, job)
        self._cleanup()
        return job

    def add_finished(self, region, key, bbox, method, build):
        """Store a result computed right away (e.g. by the emulator, in milliseconds) as a job, so it has the same
        URLs as a simulation (files, roads, hazards). build(folder) writes the files and returns a dict with job
        fields (summary, extent, frames, bounds, roads, roads_summary, roads_error)."""
        job = Job(id=uuid.uuid4().hex[:12], region=region, scenario={}, bbox=bbox, key=key, method=method,
                  status="running", started=time.time())
        with self.lock:
            self.jobs[job.id] = job
        folder = self.folder(job.id)
        (folder / "ui").mkdir(parents=True, exist_ok=True)
        try:
            for k, v in build(folder).items():
                setattr(job, k, v)
            job.status, job.progress = "done", 1.0
        except Exception as e:  # noqa: BLE001
            job.status, job.error = "failed", f"{type(e).__name__}: {e}"
            (folder / "error.txt").write_text(traceback.format_exc())
        job.finished = time.time()
        self._save(job)
        self._cleanup()
        return job

    def get(self, job_id):
        return self.jobs.get(job_id)

    def find(self, key):
        """Newest job for this request fingerprint that is done or still on its way (failed jobs are retried)."""
        hits = [j for j in self.jobs.values() if j.key == key and j.status != "failed"]
        return max(hits, key=lambda j: j.created) if hits else None

    def latest_done(self):
        done = [j for j in self.jobs.values() if j.status == "done" and j.extent]
        return max(done, key=lambda j: j.finished or j.created) if done else None

    def folder(self, job_id):
        return self.dir / job_id

    def _save(self, job):
        d = self.folder(job.id)
        d.mkdir(parents=True, exist_ok=True)
        (d / "job.json").write_text(json.dumps(asdict(job), indent=1, default=str))

    def _progress(self, job, fraction, stage=None):
        job.progress = round(float(fraction), 3)
        if stage:
            job.stage = stage
        self._save(job)

    def _acquire(self, job, out):
        """bbox job: fetch terrain, river and land cover, then complete the scenario with their paths."""
        from flood_modeling.scenario import validate
        from .acquire import acquire
        job.status, job.progress = "acquiring", 0.0
        self._save(job)
        files = acquire(job.bbox, out / "input", river=job.river, settings=self.acquire_settings,
                        progress=lambda f, m: self._progress(job, f, m))
        job.inputs = files["info"]
        sc = job.scenario
        sc["terrain"] = dict(dem=files["dem"], river=files["river"], channel_depth_m=files["info"]["channel_depth_m"])
        if files.get("landcover"):
            sc["roughness"] = dict(sc.get("roughness", {}), landcover=files["landcover"])
        validate(sc)

    def _run(self, job):
        from flood_modeling.scenario import Scenario, simulate
        from .render import Overlay
        job.started = time.time()
        try:
            out = self.folder(job.id)
            if job.bbox:
                self._acquire(job, out)
            job.status, job.stage, job.progress = "running", "simulation", 0.0
            self._save(job)
            sc = Scenario.from_dict(job.scenario, base_dir=out)
            res = simulate(sc, progress=lambda f: self._progress(job, f))
            job.stage = "export"
            res.export(out / "ui")
            ov = Overlay(res.profile["transform"], res.profile["crs"], res.max_depth.shape)
            job.bounds = ov.bounds
            frames = []
            for k, (t, h) in enumerate(res.snapshots):
                name = f"frame_{k:04d}.png"
                ov.png(h, path=out / name)
                frames.append(dict(t_min=round(t / 60, 1), image=name))
            ov.png(res.max_depth, path=out / "max_depth.png")
            job.frames, job.summary = frames, res.summary()
            job.extent = "ui/flood_extent.geojson"
            self._roads(job, res, out)
            job.status, job.stage, job.progress = "done", None, 1.0
        except Exception as e:  # report the error to the client, keep the server running
            job.status, job.error = "failed", f"{type(e).__name__}: {e}"
            (self.folder(job.id) / "error.txt").write_text(traceback.format_exc())
        job.finished = time.time()
        self._save(job)

    def _roads(self, job, res, out):
        """Flooded roads: OSM roads of the area cut to the wet parts, with depth and time. Optional: if the
        roads cannot be fetched (e.g. OpenStreetMap busy), the job is still done, with roads_error set."""
        from rasterio.warp import transform_bounds
        from flood_modeling.roads import flooded_roads
        from .acquire import fetch_roads
        job.stage = "flooded roads"
        self._save(job)
        try:
            tr, crs = res.profile["transform"], res.profile["crs"]
            ny, nx = res.max_depth.shape
            bbox = job.bbox or list(transform_bounds(crs, "EPSG:4326", tr.c, tr.f + ny * tr.e, tr.c + nx * tr.a, tr.f))
            fc = flooded_roads(fetch_roads(bbox, self.acquire_settings), res.max_depth, tr, crs,
                               threshold=res.wet_threshold, arrival_s=res.arrival_time_s, snapshots=res.snapshots,
                               properties=dict(scenario=res.scenario.name))
            (out / "ui" / "roads.geojson").write_text(json.dumps(fc))
            job.roads, job.roads_summary = "ui/roads.geojson", fc["properties"]
            job.summary = dict(job.summary or {}, flooded_roads_km=fc["properties"]["flooded_km"],
                               impassable_roads_km=fc["properties"]["impassable_km"],
                               cut_off_roads_km=fc["properties"]["cut_off_km"],
                               cut_off_areas=len(fc["properties"]["cut_off_areas"]))
        except Exception as e:  # noqa: BLE001 - roads are an extra, never fail the flood result for them
            job.roads_error = f"{type(e).__name__}: {e}"

    def _cleanup(self):
        done = sorted((j for j in self.jobs.values() if j.status in ("done", "failed")), key=lambda j: j.created)
        for j in done[:-self.keep] if len(done) > self.keep else []:
            shutil.rmtree(self.folder(j.id), ignore_errors=True)
            with self.lock:
                self.jobs.pop(j.id, None)
