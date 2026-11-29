# flood-backend

HTTP API around the flood model [`flood_modeling`](https://github.com/Rivision-Cassini/flood-modeling). Clients only send scenario
parameters, never file paths. The area is either a **prepared region** (terrain, river, land cover and a trained
emulator kept on the server) or **any rectangle drawn on the map**: then the server fetches the data itself.

- **Simulation jobs**: a request becomes a flood_modeling scenario, runs in a background worker (one at a time,
  so the GPU is not shared) and produces flood extent polygons (GeoJSON), PNG frames for the web map and the
  full UI export.
- **Rectangles (bbox)**: terrain, river and land cover are fetched for the rectangle first
  ([`flood_backend/acquire.py`](flood_backend/acquire.py)), then the simulation runs.
- **Emulator**: instant maximum-depth maps (about 1 ms) for sliders in the UI, with uncertainty and flood
  probability.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ../flood-modeling[dev]     # the flood model (MLX GPU support on Apple Silicon)
pip install -e ../flood-modeling/handover/flood_data   # data acquisition for rectangles (bbox requests)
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

Settings for rectangles (`"bbox"` in `regions.json`, all optional):

```json
"bbox": {
  "max_side_km": 30, "min_side_km": 1, "area": [-25, 34, 45, 72],
  "cache_dir": "cache", "dgm1_tile_dirs": ["../flood-modeling/data/ahr/dgm1_tiles"],
  "dx_min": 20, "max_cells": 1000000,
  "roughness": {"channel": 0.035},
  "defaults": {"simulation": {"duration_h": 20, "output_every_min": 15}}
}
```

`area` is the region the server accepts rectangles in (W, S, E, N; default Europe). Cells are `dx_min` metres,
coarser in 10 m steps for large rectangles so the grid stays below `max_cells` (30 x 30 km -> 30 m).
`dgm1_tile_dirs` are folders with DGM1 tiles already on disk; everything downloaded goes to `cache_dir`.

## API

| Method | Path | Description |
|---|---|---|
| GET | `/api/health` | liveness |
| GET | `/api/regions` | regions: availability, map bounds, defaults, emulator parameters and ranges |
| POST | `/api/simulations` | start a job for a `region` or a `bbox`, returns `{"id", "status", "url"}` (HTTP 202) |
| GET | `/api/simulations` | all jobs, newest first |
| GET | `/api/simulations/{id}` | status (`queued`, `acquiring`, `running`, `done`, `failed`), `stage`, `progress`, summary, frames, bounds, links |
| POST | `/api/simulation`, `/api/viewport` | map frontend: simulate the visible section, wait, answer with the flood extent as GeoJSON |
| GET | `/api/hazards?min_depth_m=0.5` | danger zones (deep water) of the latest simulation as GeoJSON, for routing |
| GET | `/api/roads?job=…&kind=…` | flooded and cut-off roads of the latest (or the given) simulation as GeoJSON lines |
| GET | `/api/simulations/{id}/files/{path}` | result files: `frame_0000.png` …, `max_depth.png`, `ui/` (GeoTIFFs, `result.json`, `flood_extent.geojson`), `input/` (bbox jobs: fetched data) |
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

### Simulating any rectangle on the map

Send `bbox` instead of `region`: `[west, south, east, north]` in degrees (WGS84, longitude first; Leaflet's
`getBounds()` gives `[[south, west], [north, east]]`, so reorder). `inflow` is required: the discharge where the
river enters the rectangle.

```http
POST /api/simulations
{
  "bbox": [7.00, 50.50, 7.25, 50.57],
  "name": "Ahr, peak 950 m3/s at Altenahr",
  "inflow": {"hydrograph": {"q_peak_m3s": 950, "q_base_m3s": 20, "t_peak_h": 8, "width_h": 3}},
  "river": {"name": "Ahr"},
  "simulation": {"duration_h": 20, "output_every_min": 15},
  "polygons": {"thresholds_m": [0.1, 0.5]}
}
```

- `river` (optional): which river to simulate, by its OpenStreetMap name. Default: the named river with the
  longest course inside the rectangle that enters it on one side and leaves it on another.
- `modifications` must lie inside the rectangle.
- Checked at once (HTTP 422 with a message): order and range of the bbox, side lengths (`max_side_km`,
  `min_side_km`), the covered `area`, modifications outside the rectangle, missing inflow.

The job then runs in two steps; `status`, `stage` and `progress` (0..1 within the step) say where it is:

| status | stage | what happens |
|---|---|---|
| `acquiring` | `river course (OpenStreetMap)` | longest river crossing the box (answers cached per area) |
| `acquiring` | `terrain (DGM1)` / `terrain (Copernicus GLO-30)` | DGM1 if the box lies fully in Rhineland-Palatinate (tiles cached), else GLO-30 |
| `acquiring` | `land cover (ESA WorldCover)` | WorldCover classes on the terrain grid (roughness) |
| `running` | `simulation`, `export` | the flood model on the GPU |
| `failed` | | `error` says why, e.g. "no river crosses the area" |

Once the data is there, `region_url` points to a GeoJSON with the rectangle and the river course used (show it
so the user sees which river was simulated), and `inputs` lists the sources, cell size and attributions.
The result (`extent_url`, `frames`, `summary`) is the same as for a region. There is no emulator for rectangles
(it is trained per region), so each change of parameters is a new simulation of a few minutes.

Swapping the data pipeline: the jobs only call `acquire(bbox, folder, river, settings, progress)` and expect
`{"dem", "river", "landcover", "info"}` with paths (requirements in
`../flood-modeling/docs/scenario_format.md`); replace that function to use another data package.

### One call for the map frontend: `POST /api/simulation` (also `/api/viewport`)

For a "simulate this view" button: send the visible map section, get the flooded area back as GeoJSON in the
same response (no polling).

```json
{"bbox": [6.95, 50.48, 7.30, 50.60], "center": [7.12, 50.54], "zoom": 12}
```

- `bbox` is `[west, south, east, north]` (Leaflet: `[b.getWest(), b.getSouth(), b.getEast(), b.getNorth()]`).
  A section larger than `max_side_km` is cut to that size around `center`, a smaller one than `min_side_km` is
  widened. Other fields (`zoom`) are ignored.
- Optional as in `/api/simulations`: `inflow` (default: `bbox.defaults.inflow` in `regions.json`, the Ahr 2021
  hydrograph), `river`, `roughness`, `simulation`, `name`.
- The answer is a `FeatureCollection` of the area with water ≥ 0.1 m, plus a member `simulation` with `id`, `url`,
  the `bbox` actually simulated, `cached`, `inflow`, `summary`, `hazards_url`, `roads_url` and `roads_summary`.
- The request waits for the job (data download + simulation, a few minutes) up to `sync_timeout_s` (280 s,
  below the usual proxy limit of 300 s). Then it answers 504 with the job `id` and `url`; the same request again
  keeps waiting for that job. A repeated request for a finished section answers at once from the stored result.
- Errors: 422 with `detail` (bad bbox, outside the covered area, no river in the section, …).

### Instant answers from the emulator

`/api/viewport` (= `/api/simulation`) answers from the trained emulator instead of simulating when

- a region with an emulator (`regions.json`, e.g. `ahr`) contains the centre of the map section,
- the inflow is a `hydrograph` and the request has no terrain changes,
- the parameters lie in the emulator's training range (Ahr: `q_peak_m3s` 200–1300, `width_h` 1–4,
  `roughness.scale` 0.7–1.4).

Then the answer comes in about 1 s (the same parameters again: at once from the cache) with the same format and
links as a simulation: flood polygons of the map section, `roads_url` (flooded and cut-off roads, computed on the
road network of the whole region), `hazards_url`, and in `/api/simulations/{id}` one frame (`label: "maximum"`,
`t_min: null`: the emulator gives the maximum depth, no time steps). `simulation.method` is `"emulator"` or
`"simulation"`; `summary.in_domain` and `summary.max_sigma_m` give the emulator's own confidence.
Request field `mode`: `"auto"` (default), `"emulator"` (always the emulator, also outside the training range,
then `in_domain: false`) or `"simulation"` (always simulate). The emulator's wave shape (base flow 10 % of the
peak) differs slightly from a custom `q_base_m3s` / `t_peak_h`; the maximum depth depends mainly on peak and width.
At start the server fetches the roads of every emulator region in the background, so the instant answers never
wait for OpenStreetMap.

### Danger zones for routing: `GET /api/hazards`

The deep water (≥ 0.5 m, impassable on foot and by car) of the latest finished simulation as GeoJSON polygons,
e.g. as `avoid_polygons` for openrouteservice. `?job=<id>` picks a simulation, `?min_depth_m=0.1` another depth
zone (the simulations from `/api/simulation` store 0.1 m and 0.5 m). Before the first simulation the
`FeatureCollection` is empty.

### Flooded and cut-off roads: `GET /api/roads`

After every simulation the backend fetches the roads for cars in the area from OpenStreetMap (cached per area)
and cuts them to the parts that lie in water (sampled every 5 m on the depth raster). It also finds the roads
that stay dry but are **cut off**: the roads form a network (connected where they share an OSM node); without
the impassable pieces, every part that no longer connects to a road leaving the area is cut off, e.g. a street
between two flooded sections or a village whose access roads are all under water. Roads that are unconnected
anyway (gaps in the map data) are not counted. One `LineString` per piece, in WGS84:

```json
{"type": "Feature", "geometry": {"type": "LineString", "coordinates": [[7.0441, 50.5339], [7.0452, 50.5342]]},
 "properties": {"name": "Rotweinstraße", "ref": "B 267", "highway": "primary", "osm_id": 387808934,
                "kind": "impassable", "length_m": 240.0, "max_depth_m": 2.3, "impassable": true,
                "flooded_from_min": 95.0, "impassable_from_min": 120.0}}
```

- `kind`: `impassable` (water at least 0.3 m deep somewhere on the piece; most cars stop there), `wet` (flooded,
  shallower) or `cut_off` (dry, but every way out is impassable; `cut_off: true`, no depth).
- `flooded_from_min` / `impassable_from_min`: simulated time when the piece first gets wet / impassable.
- Collection `properties`: `flooded_km`, `impassable_km`, `cut_off_km`, `cut_off_areas` (per cut-off area:
  `length_km`, main `roads`, `center` [lon, lat]), `impassable_roads` (names / numbers), `roads_km_in_area`.
- `?job=<id>` picks a simulation (default: the latest with roads), `?kind=impassable,cut_off` keeps only these
  kinds (`?impassable_only=true` = `kind=impassable`). Also linked as `roads_url` in `/api/simulations/{id}` and in the answer of `/api/simulation`.
- Bridges and tunnels are never marked as flooded (the raster shows the valley floor below a bridge, not the
  deck), so a low bridge reached by the water is not marked; they still connect the network. The analysis uses
  the maximum depth of the whole event (worst case), not one moment. With 20 m cells, a road right next to the river can pick up the
  channel depth. If OpenStreetMap does not answer, the job is still `done`, with `roads_error` set.

On a Leaflet map: `L.geoJSON(roads, {style: f => ({color: {impassable: "#e11d48", wet: "#fb923c", cut_off: "#7c3aed"}[f.properties.kind], weight: 3})})`.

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

Tests: `python -m pytest tests/ -q` (uses the floodplain test raster of flood-modeling; the bbox job test
replaces the downloads by that raster, so it runs offline).
