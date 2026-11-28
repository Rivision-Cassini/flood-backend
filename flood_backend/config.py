"""Server configuration: regions with their prepared input data (regions.json).

The client never sends file paths. A region bundles the terrain, river and roughness files that live on the
server; requests only choose a region and send scenario parameters.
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
class Config:
    regions: dict
    results_dir: Path
    keep_jobs: int = 50
    max_duration_h: float = 48.0
    backend: str = "auto"
    source: Path = field(default=DEFAULT_CONFIG)


def load_config(path=DEFAULT_CONFIG):
    path = Path(path).resolve()
    d = json.loads(path.read_text())
    base = path.parent
    regions = {rid: Region(rid, r.get("name", rid), r["terrain"], r.get("roughness", 0.06), r.get("defaults", {}),
                           r.get("emulator"), base) for rid, r in d["regions"].items()}
    results = Path(d.get("results_dir", "results"))
    results = results if results.is_absolute() else base / results
    return Config(regions, results, d.get("keep_jobs", 50), d.get("max_duration_h", 48.0), d.get("backend", "auto"), path)
