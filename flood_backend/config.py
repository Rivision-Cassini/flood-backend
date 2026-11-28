"""Server configuration: regions with their prepared input data (regions.json).

The client never sends file paths. A region bundles the terrain, river and roughness files that live on the
server; requests only choose a region (or draw a rectangle, see "bbox") and send scenario parameters.

"bbox" settings: limits and defaults for rectangles drawn on the map, where the server fetches the data itself
(flood_backend.acquire): max_side_km, min_side_km, area [W, S, E, N], cache_dir, dgm1_index, dgm1_tile_dirs, dx_min, max_cells,
roughness (channel n), defaults (simulation; inflow = used by POST /api/simulation when the client sends none).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_CONFIG = Path(os.environ.get("FLOOD_BACKEND_CONFIG", Path(__file__).resolve().parents[1] / "regions.json"))


@dataclass
class Region:
    id: str
    name: str
    terrain: dict
    roughness: dict | float
    defaults: dict
    emulator: dict | None
    base: Path

    def path(self, p):
        p = Path(p)
        return p if p.is_absolute() else (self.base / p).resolve()

    @property
    def available(self):
        return self.path(self.terrain["dem"]).exists() and self.path(self.terrain["river"]).exists()

    @property
    def emulator_available(self):
        return bool(self.emulator) and self.path(self.emulator["model"]).exists()

    def terrain_abs(self):
        t = dict(self.terrain)
        t["dem"], t["river"] = str(self.path(t["dem"])), str(self.path(t["river"]))
        return t

    def roughness_abs(self):
        if not isinstance(self.roughness, dict):
            return dict(value=float(self.roughness))
        r = dict(self.roughness)
        for k in ("raster", "landcover"):
            if k in r:
                r[k] = str(self.path(r[k]))
        return r


@dataclass
class BboxConfig:
    max_side_km: float = 30.0
    min_side_km: float = 1.0
    area: list = field(default_factory=lambda: [-25.0, 34.0, 45.0, 72.0])   # W S E N: Europe (ETRS89 UTM, EFAS)
    roughness: dict = field(default_factory=lambda: {"channel": 0.035})
    defaults: dict = field(default_factory=lambda: {"simulation": {"duration_h": 20, "output_every_min": 15}})
    acquire: object = None                  # flood_backend.acquire.AcquireSettings


@dataclass
class Config:
    regions: dict
    results_dir: Path
    keep_jobs: int = 50
    max_duration_h: float = 48.0
    backend: str = "auto"
    source: Path = field(default=DEFAULT_CONFIG)
    bbox: BboxConfig = field(default_factory=BboxConfig)
    sync_timeout_s: float = 280.0           # POST /api/simulation waits at most this long (proxies cut at ~300 s)


def _bbox_config(d, base):
    from .acquire import AcquireSettings
    rel = lambda p: p if Path(p).is_absolute() else str((base / p).resolve())  # noqa: E731
    index = d.get("dgm1_index")
    acq = AcquireSettings(cache_dir=Path(rel(d.get("cache_dir", "cache"))),
                          dgm1_index=index if not index or str(index).startswith("http") else rel(index),
                          dgm1_tile_dirs=[rel(p) for p in d.get("dgm1_tile_dirs", [])],
                          dx_min=float(d.get("dx_min", 20.0)), max_cells=int(d.get("max_cells", 1_000_000)))
    b = BboxConfig(acquire=acq)
    for k in ("max_side_km", "min_side_km", "area", "roughness", "defaults"):
        if k in d:
            setattr(b, k, d[k])
    return b


def load_config(path=DEFAULT_CONFIG):
    path = Path(path).resolve()
    d = json.loads(path.read_text())
    base = path.parent
    regions = {rid: Region(rid, r.get("name", rid), r["terrain"], r.get("roughness", 0.06), r.get("defaults", {}),
                           r.get("emulator"), base) for rid, r in d["regions"].items()}
    results = Path(d.get("results_dir", "results"))
    results = results if results.is_absolute() else base / results
    return Config(regions, results, d.get("keep_jobs", 50), d.get("max_duration_h", 48.0), d.get("backend", "auto"),
                  path, _bbox_config(d.get("bbox", {}), base), float(d.get("sync_timeout_s", 280.0)))
