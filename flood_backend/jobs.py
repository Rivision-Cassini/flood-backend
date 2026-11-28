"""Simulation jobs: a request becomes a scenario, runs in a background worker and writes its results to
results/<job id>/ (UI export of flood_modeling + PNG frames + job.json). One worker: the GPU runs one job at a
time, the others wait in the queue. Finished jobs are reloaded after a restart."""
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
    status: str = "queued"            # queued | running | done | failed
    created: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None
    error: str | None = None
    summary: dict | None = None
    frames: list = field(default_factory=list)       # [{"t_min": .., "image": "frame_0000.png"}]
    bounds: list | None = None                       # [[S, W], [N, E]]
    extent: str | None = None                        # flood extent polygons (GeoJSON, WGS84)

    def public(self):
        d = asdict(self)
        d.pop("scenario")
        return d


class JobManager:
    def __init__(self, results_dir, keep=50):
        self.dir = Path(results_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.keep = keep
        self.jobs: dict[str, Job] = {}
        self.lock = threading.Lock()
        self.pool = ThreadPoolExecutor(max_workers=1)
        for f in sorted(self.dir.glob("*/job.json")):              # results survive a restart
            try:
                j = Job(**json.loads(f.read_text()))
                if j.status in ("queued", "running"):
                    j.status, j.error = "failed", "server restarted while the job was running"
                self.jobs[j.id] = j
            except Exception:
                pass

    def submit(self, region, scenario_dict):
        job = Job(id=uuid.uuid4().hex[:12], region=region, scenario=scenario_dict)
        with self.lock:
            self.jobs[job.id] = job
        self._save(job)
        self.pool.submit(self._run, job)
        self._cleanup()
        return job

    def get(self, job_id):
        return self.jobs.get(job_id)

    def folder(self, job_id):
        return self.dir / job_id

    def _save(self, job):
        d = self.folder(job.id)
        d.mkdir(parents=True, exist_ok=True)
        (d / "job.json").write_text(json.dumps(asdict(job), indent=1, default=str))

    def _run(self, job):
        from flood_modeling.scenario import Scenario, simulate
        from .render import Overlay
        job.status, job.started = "running", time.time()
        self._save(job)
        try:
            out = self.folder(job.id)
            sc = Scenario.from_dict(job.scenario, base_dir=out)
            res = simulate(sc)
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
            job.status = "done"
        except Exception as e:  # report the error to the client, keep the server running
            job.status, job.error = "failed", f"{type(e).__name__}: {e}"
            (self.folder(job.id) / "error.txt").write_text(traceback.format_exc())
        job.finished = time.time()
        self._save(job)

    def _cleanup(self):
        done = sorted((j for j in self.jobs.values() if j.status in ("done", "failed")), key=lambda j: j.created)
        for j in done[:-self.keep] if len(done) > self.keep else []:
            shutil.rmtree(self.folder(j.id), ignore_errors=True)
            with self.lock:
                self.jobs.pop(j.id, None)
