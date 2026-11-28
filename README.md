# flood-backend

HTTP API around the flood model [`flood_modeling`](https://github.com/Rivision-Cassini/flood-modeling). The server keeps the prepared region
data (terrain, river, land cover) and the trained emulators; clients only send scenario parameters.

- **Simulation jobs**: a request becomes a flood_modeling scenario, runs in a background worker (one at a time,
  so the GPU is not shared) and produces PNG frames for the web map plus the full UI export.
- **Emulator**: instant maximum-depth maps (about 1 ms) for sliders in the UI, with uncertainty and flood
  probability.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ../flood-modeling[dev]     # the flood model (MLX GPU support on Apple Silicon)
pip install -e ".[test]"
uvicorn flood_backend.app:app --port 8000
# interactive API docs: http://localhost:8000/docs
```

Configuration: `regions.json` (or the file in the environment variable `FLOOD_BACKEND_CONFIG`). Paths are
relative to the config file.

```json
{
  "results_dir": "results", "keep_jobs": 50, "max_duration_h": 48, "backend": "auto",
  "regions": {
    "ahr": {
      "name": "Ahr valley, Altenahr to Sinzig",
      "terrain": {"dem": "../flood-modeling/data/ahr/ahr_dgm1_20m.tif", "river": "../flood-modeling/data/ahr/ahr_river.geojson"},
      "roughness": {"landcover": "../flood-modeling/data/ahr/ahr_worldcover_10m.tif", "channel": 0.035},
      "defaults": {"inflow": {"hydrograph": {"q_peak_m3s": 950, "q_base_m3s": 20, "t_peak_h": 8, "width_h": 3}},
                   "simulation": {"duration_h": 20}},
      "emulator": {"model": "../flood-modeling/models/emulator_ahr_20m.joblib", "grid": "../flood-modeling/data/ahr/ahr_dgm1_20m.tif"}
    }
  }
}
```

A region without its data files is listed with `"available": false`; without an emulator file the emulator
endpoints return 404 for it.

## API

| Method | Path | Description |
|---|---|---|
| GET | `/api/health` | liveness |
| GET | `/api/regions` | regions: availability, map bounds, defaults, emulator parameters and ranges |
| POST | `/api/simulations` | start a job, returns `{"id", "status", "url"}` (HTTP 202) |
| GET | `/api/simulations` | all jobs, newest first |
| GET | `/api/simulations/{id}` | status (`queued`, `running`, `done`, `failed`), summary, frames, bounds, links |
| GET | `/api/simulations/{id}/files/{path}` | result files: `frame_0000.png` …, `max_depth.png`, `ui/` (GeoTIFFs, `result.json`) |
| GET | `/api/emulator/{region}?q_peak=…&width_h=…` | instant map: flooded area, max depth, uncertainty, `in_domain`, image URLs |
| GET | `/api/emulator/{region}/map.png?…&layer=depth\|p_wet\|sigma` | the emulator map as PNG |
| GET | `/api/emulator/{region}/extent.geojson?…&thresholds=0.1,0.5` | flood extent of the emulator map as GeoJSON polygons |

Interactive documentation (OpenAPI): `http://localhost:8000/docs`.

### Starting a simulation

```http
POST /api/simulations
{
  "region": "ahr",
  "name": "Ahr, 950 m3/s with mobile wall",
  "inflow": {"hydrograph": {"q_peak_m3s": 950, "q_base_m3s": 20, "t_peak_h": 8, "width_h": 3}},
  "roughness": {"scale": 1.0},
  "modifications": [{"type": "raise", "dz_m": 1.0, "label": "mobile wall",
                     "polygon": [[7.0950, 50.5420], [7.0965, 50.5420], [7.0965, 50.5415]]}],
  "simulation": {"duration_h": 20, "output_every_min": 15},
  "polygons": {"thresholds_m": [0.1, 0.5], "every_step": false}
}
```

Every field except `region` is optional (region defaults apply). The fields mean the same as in the scenario
file format of flood_modeling (`docs/scenario_format.md`), with one restriction: **clients cannot pass file
paths** (no `terrain`, no `inflow.csv`, no roughness rasters, no GeoJSON files). Inflow is `hydrograph` or an
inline `series`; roughness is a `scale` on the region's roughness and optionally the `channel` value.

### Showing results on a map

`GET /api/simulations/{id}` returns, once `done`:

```json
{
  "status": "done",
  "summary": {"flooded_km2": 11.04, "max_depth_m": 14.57, "mass_error": -7.1e-08, "runtime_s": 290.5, "backend": "gpu (mlx)"},
  "bounds": [[50.4949, 6.9549], [50.5778, 7.2616]],
  "frames": [{"t_min": 0.0, "image": "frame_0000.png", "url": "/api/simulations/<id>/files/frame_0000.png"}, ...],
  "max_depth_url": "...", "result_json_url": "...",
  "extent_url": "/api/simulations/<id>/files/ui/flood_extent.geojson"
}
```

`extent_url` is the flooded area as GeoJSON polygons in WGS84 (one zone per threshold in `polygons.thresholds_m`,
default 0.1 m), e.g. for closed areas on the map or as obstacles for routing: `L.geoJSON(data).addTo(map)`.

`bounds` is `[[south, west], [north, east]]` in WGS84, ready for `L.imageOverlay(url, bounds)` in Leaflet
or an image source in MapLibre (corner coordinates). The PNGs are transparent where the ground is dry.

## Notes

- Simulations take minutes; the emulator answers in milliseconds. Use the emulator for sliders and the real
  simulation for chosen scenarios and anything outside the emulator's training range (`in_domain: false`).
- The GPU version of the model needs Apple Silicon (MLX). On a Linux server the CPU version runs (slower).
- Results are kept for the last `keep_jobs` jobs and reloaded after a restart.

Tests: `python -m pytest tests/ -q` (uses the floodplain test raster of flood-modeling).
