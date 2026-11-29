"""API tests with FastAPI's TestClient (needs the flood-modeling data next to this project).

    python -m pytest tests/ -q      or      python tests/test_api.py
The bbox job test replaces the data download by the floodplain test raster, so it runs offline.
"""
import time

import pytest
from fastapi.testclient import TestClient

import flood_backend.app as api
from flood_backend.app import app
from flood_backend.jobs import JobManager

client = TestClient(app)


def fake_roads():
    """Two roads in lon/lat over the floodplain test raster: one straight across the valley, one on the dry
    edge (OpenStreetMap is not asked in the tests)."""
    from pathlib import Path
    import rasterio
    from rasterio.warp import transform_bounds
    dem = Path(api.__file__).resolve().parents[2] / "flood-modeling" / "data" / "test_rasters" / "02_floodplain.tif"
    with rasterio.open(dem) as s:
        w, so, e, n = transform_bounds(s.crs, "EPSG:4326", *s.bounds)
    across = [[w + (e - w) * 0.5, so + (n - so) * f] for f in (0.02, 0.5, 0.98)]
    edge = [[w + (e - w) * f, n - (n - so) * 0.01] for f in (0.1, 0.9)]
    return [dict(id=1, coords=across, name="Valley road", ref="B 1", highway="primary"),
            dict(id=2, coords=edge, name="Ridge road", highway="residential"),
            # bridge over the valley, leaving the area on both ends: dry and reachable -> never in the result
            dict(id=3, coords=[[w - 0.01, so + (n - so) * 0.5], [e + 0.01, so + (n - so) * 0.5]], name="Viaduct",
                 highway="motorway", bridge=True)]


@pytest.fixture
def jobs(monkeypatch, tmp_path):
    """Jobs of a test go to a temporary folder: no cached answers from earlier runs, results/ stays clean.
    Roads come from fake_roads() instead of OpenStreetMap."""
    import flood_backend.acquire as acq
    m = JobManager(tmp_path, acquire_settings=api.CONFIG.bbox.acquire)
    monkeypatch.setattr(api, "JOBS", m)
    monkeypatch.setattr(acq, "fetch_roads", lambda bbox, settings=None: fake_roads())
    return m


def test_health_and_regions():
    assert client.get("/api/health").json()["ok"]
    regions = {r["id"]: r for r in client.get("/api/regions").json()}
    assert regions["floodplain_test"]["available"]
    assert len(regions["floodplain_test"]["bounds"]) == 2
    assert regions["floodplain_test"]["emulator"]["parameters"][0]["name"] == "q_peak"


def test_emulator_json_and_png():
    r = client.get("/api/emulator/floodplain_test?q_peak=800&width_h=1.5&n_floodplain=0.04").json()
    assert r["in_domain"] and r["flooded_km2"] > 0 and r["max_depth_m"] > 0
    png = client.get(r["image_url"])
    assert png.status_code == 200 and png.headers["content-type"] == "image/png" and png.content[:4] == b"\x89PNG"
    ext = client.get(r["extent_url"] + "&thresholds=0.1,0.5").json()
    assert ext["type"] == "FeatureCollection" and {f["properties"]["min_depth_m"] for f in ext["features"]} == {0.1, 0.5}
    out = client.get("/api/emulator/floodplain_test?q_peak=5000&width_h=1.5&n_floodplain=0.04").json()
    assert not out["in_domain"]


def test_rejects_bad_requests():
    assert client.post("/api/simulations", json={"region": "nowhere"}).status_code == 404
    # the client must not pass file paths (e.g. a CSV on the server)
    r = client.post("/api/simulations", json={"region": "floodplain_test", "inflow": {"csv": "/etc/passwd"}})
    assert r.status_code == 422
    r = client.post("/api/simulations", json={"region": "floodplain_test", "terrain": {"dem": "x.tif"}})
    assert r.status_code == 422
    r = client.post("/api/simulations", json={"region": "floodplain_test", "simulation": {"duration_h": 500}})
    assert r.status_code == 422
    assert client.get("/api/simulations/nojob/files/../../regions.json").status_code == 404


def test_simulation_job(jobs):
    r = client.post("/api/simulations", json={
        "region": "floodplain_test", "name": "api test",
        "inflow": {"hydrograph": {"q_peak_m3s": 600, "q_base_m3s": 60, "t_peak_h": 1.0, "width_h": 0.5}},
        "modifications": [{"type": "raise", "dz_m": 1.0, "crs": "EPSG:25832", "label": "wall",
                           "polygon": [[362800, 5598300], [363600, 5598300], [363600, 5598000], [362800, 5598000]]}],
        "simulation": {"duration_h": 2, "output_every_min": 30},
        "polygons": {"thresholds_m": [0.1, 0.5], "every_step": True}})
    assert r.status_code == 202, r.text
    jid = r.json()["id"]
    for _ in range(300):
        job = client.get(f"/api/simulations/{jid}").json()
        if job["status"] in ("done", "failed"):
            break
        time.sleep(1)
    assert job["status"] == "done", job.get("error")
    assert job["summary"]["flooded_km2"] > 0 and len(job["frames"]) == 5
    assert client.get(job["frames"][-1]["url"]).content[:4] == b"\x89PNG"
    ext = client.get(job["extent_url"]).json()
    assert ext["features"] and ext["features"][0]["geometry"]["type"] == "Polygon"
    steps = client.get(job["extent_steps_url"]).json()
    assert {f["properties"]["t_min"] for f in steps["features"]} >= {30.0, 120.0}
    meta = client.get(job["result_json_url"]).json()
    assert meta["scenario"]["setup"]["modifications"][0]["label"] == "wall"
    roads = client.get(job["roads_url"]).json()                          # flooded roads: only the valley road
    assert roads["features"] and {f["properties"]["name"] for f in roads["features"]} == {"Valley road"}
    assert {f["properties"]["kind"] for f in roads["features"]} <= {"impassable", "wet", "cut_off"}
    assert "cut_off_km" in roads["properties"] and "cut_off_areas" in roads["properties"]
    p = roads["features"][0]["properties"]
    assert p["max_depth_m"] > 0.1 and p["length_m"] > 0 and p["flooded_from_min"] >= 0 and "impassable" in p
    assert roads["properties"]["flooded_km"] > 0 and job["summary"]["flooded_roads_km"] > 0


AHR_BOX = [7.00, 50.50, 7.25, 50.57]
INFLOW = {"hydrograph": {"q_peak_m3s": 600, "q_base_m3s": 60, "t_peak_h": 1.0, "width_h": 0.5}}


def test_bbox_rejects_bad_requests():
    post = lambda body: client.post("/api/simulations", json=body)  # noqa: E731
    assert post({"bbox": [7.25, 50.50, 7.00, 50.57], "inflow": INFLOW}).status_code == 422     # west > east
    assert post({"bbox": [50.50, 7.00, 50.57, 7.25], "inflow": INFLOW}).status_code == 422     # lat/lon swapped
    assert post({"bbox": AHR_BOX}).status_code == 422                                          # no inflow
    assert post({"bbox": AHR_BOX, "region": "ahr", "inflow": INFLOW}).status_code == 422       # both
    assert post({"region": "ahr", "river": {"name": "Ahr"}}).status_code == 422                # river without bbox
    r = post({"bbox": [6.5, 50.3, 7.5, 50.8], "inflow": INFLOW})                               # 71 x 55 km
    assert r.status_code == 422 and "at most" in r.json()["detail"]
    r = post({"bbox": AHR_BOX, "inflow": INFLOW, "modifications": [
        {"type": "raise", "dz_m": 1, "polygon": [[7.3, 50.5], [7.31, 50.5], [7.31, 50.51]]}]})
    assert r.status_code == 422 and "outside" in r.json()["detail"]


def fake_acquire(calls):
    """Replacement for the data step: the floodplain test raster for any rectangle (no downloads)."""
    from pathlib import Path
    import numpy as np
    import flood_backend.acquire as acq
    data = Path(__file__).resolve().parents[2] / "flood-modeling" / "data" / "test_rasters"

    def acquire(bbox, folder, river=None, settings=None, progress=None):
        calls.append((bbox, river))
        Path(folder).mkdir(parents=True, exist_ok=True)
        progress(0.5, "terrain")
        info = dict(bbox=bbox, dx_m=20.0, terrain="test raster", river=river or "test", channel_depth_m=1.0)
        line = np.array([[bbox[0] - 0.01, bbox[1] + 0.01], [bbox[2] + 0.01, bbox[3] - 0.01]])
        acq._write_region(Path(folder) / "region.geojson", bbox, line, info)
        return dict(dem=str(data / "02_floodplain.tif"), river=str(data / "02_river_mask.npy"), landcover=None,
                    info=info)
    return acquire


def test_bbox_job(monkeypatch, jobs):
    """bbox job end to end with the data step replaced by the floodplain test raster (no downloads)."""
    import json
    import flood_backend.acquire as acq
    calls = []
    monkeypatch.setattr(acq, "acquire", fake_acquire(calls))
    r = client.post("/api/simulations", json={
        "bbox": AHR_BOX, "river": {"name": "Ahr"}, "inflow": INFLOW, "roughness": {"scale": 1.2},
        "simulation": {"duration_h": 2, "output_every_min": 30}, "polygons": {"thresholds_m": [0.1, 0.5]}})
    assert r.status_code == 202, r.text
    jid = r.json()["id"]
    for _ in range(300):
        job = client.get(f"/api/simulations/{jid}").json()
        if job["status"] in ("done", "failed"):
            break
        time.sleep(1)
    assert job["status"] == "done", job.get("error")
    assert calls == [(AHR_BOX, "Ahr")]
    assert job["bbox"] == AHR_BOX and job["progress"] == 1.0 and job["inputs"]["river"] == "Ahr"
    region = client.get(job["region_url"]).json()
    assert [f["properties"]["kind"] for f in region["features"]] == ["area", "river"]
    ext = client.get(job["extent_url"]).json()
    assert ext["features"] and {f["properties"]["min_depth_m"] for f in ext["features"]} == {0.1, 0.5}
    meta = json.loads((jobs.dir / jid / "job.json").read_text())
    assert meta["scenario"]["roughness"]["scale"] == 1.2 and meta["scenario"]["terrain"]["dem"].endswith(".tif")


def test_fit_bbox():
    from flood_backend.acquire import bbox_size_km
    from flood_backend.app import CONFIG, fit_bbox
    big, centre = [6.5, 50.3, 7.5, 50.8], [7.1, 50.55]                 # zoomed out: 71 x 55 km
    b = fit_bbox(big, centre)
    assert max(bbox_size_km(b)) <= CONFIG.bbox.max_side_km and b[0] < centre[0] < b[2] and b[1] < centre[1] < b[3]
    assert abs((b[0] + b[2]) / 2 - centre[0]) < 1e-4                    # cut around the map centre
    assert fit_bbox(AHR_BOX) == AHR_BOX                                 # allowed size: unchanged
    tiny = fit_bbox([7.1, 50.55, 7.101, 50.551])                        # 70 x 110 m
    assert min(bbox_size_km(tiny)) >= CONFIG.bbox.min_side_km


VIEW = {"bbox": [6.5, 50.3, 7.5, 50.8], "center": [7.1, 50.55], "zoom": 10, "mode": "simulation",
        "simulation": {"duration_h": 2, "output_every_min": 30}}


def test_view_emulator(monkeypatch, jobs):
    """A map section inside the Ahr region with slider values in the training range is answered by the emulator
    at once (no data download, no simulation), with the same answer format and links as a simulation."""
    import flood_backend.acquire as acq
    calls = []
    monkeypatch.setattr(acq, "acquire", fake_acquire(calls))
    body = {"bbox": [7.06, 50.525, 7.16, 50.56], "center": [7.11, 50.5425], "zoom": 14,
            "inflow": {"hydrograph": {"q_peak_m3s": 950, "q_base_m3s": 20, "t_peak_h": 8, "width_h": 3}},
            "roughness": {"scale": 1.0}}
    t0 = time.time()
    r = client.post("/api/viewport", json=body)
    assert r.status_code == 200, r.text
    fc = r.json()
    sim = fc["simulation"]
    assert sim["method"] == "emulator" and not calls and time.time() - t0 < 20
    assert fc["features"] and sim["summary"]["flooded_km2"] > 0.5 and sim["summary"]["in_domain"]
    job = client.get(sim["url"]).json()
    assert job["method"] == "emulator" and job["frames"][0]["label"] == "maximum"
    assert client.get(job["frames"][0]["url"]).content[:4] == b"\x89PNG"
    assert client.get(sim["roads_url"]).json()["type"] == "FeatureCollection"
    assert client.get(sim["hazards_url"]).json()["type"] == "FeatureCollection"
    again = client.post("/api/viewport", json=body).json()["simulation"]
    assert again["cached"] and again["id"] == sim["id"]
    # outside the training range (wave width 0.5 h): mode "emulator" still answers but says so (auto would simulate)
    body["inflow"]["hydrograph"]["width_h"] = 0.5
    out = client.post("/api/viewport", json=dict(body, mode="emulator")).json()["simulation"]
    assert out["method"] == "emulator" and not out["summary"]["in_domain"]


def test_view_simulation_and_hazards(monkeypatch, jobs):
    """The frontend's button: map section in, flood GeoJSON out (waits for the job), cached on repeat; the deep
    water of the latest simulation is served as routing hazards."""
    import flood_backend.acquire as acq
    from flood_backend.app import CONFIG
    calls = []
    monkeypatch.setattr(acq, "acquire", fake_acquire(calls))
    monkeypatch.setitem(CONFIG.bbox.defaults, "inflow", INFLOW)          # default inflow (the request has none)

    r = client.post("/api/simulation", json=VIEW)
    assert r.status_code == 200, r.text
    fc = r.json()
    assert fc["type"] == "FeatureCollection" and fc["features"]
    assert {f["properties"]["min_depth_m"] for f in fc["features"]} == {0.1}
    sim = fc["simulation"]
    assert sim["bbox"] != VIEW["bbox"] and sim["inflow"] == INFLOW and not sim["cached"]
    assert calls == [(sim["bbox"], None)]

    again = client.post("/api/viewport", json=VIEW).json()               # same request (frontend's URL): cached
    assert again["simulation"]["cached"] and again["simulation"]["id"] == sim["id"] and len(calls) == 1

    hz = client.get("/api/hazards").json()
    assert hz["simulation"]["id"] == sim["id"] and hz["features"]
    assert {f["properties"]["min_depth_m"] for f in hz["features"]} == {0.5}
    assert client.get(f"/api/hazards?job={sim['id']}&min_depth_m=0.1").json()["features"][0]["properties"][
        "min_depth_m"] == 0.1
    assert client.get("/api/hazards?job=nojob").status_code == 404

    rd = client.get(sim["roads_url"]).json()                             # flooded roads of this simulation
    assert rd["features"] and rd["simulation"]["id"] == sim["id"] and sim["roads_summary"]["flooded_km"] > 0
    assert client.get("/api/roads").json()["simulation"]["id"] == sim["id"]     # latest simulation
    imp = client.get("/api/roads?impassable_only=true").json()
    assert all(f["properties"]["impassable"] for f in imp["features"])
    sel = client.get("/api/roads?kind=wet,cut_off").json()
    assert all(f["properties"]["kind"] in ("wet", "cut_off") for f in sel["features"])


def test_view_simulation_timeout_and_errors(monkeypatch, jobs):
    import flood_backend.acquire as acq
    from flood_backend.app import CONFIG
    calls = []
    monkeypatch.setattr(acq, "acquire", fake_acquire(calls))
    monkeypatch.setitem(CONFIG.bbox.defaults, "inflow", INFLOW)
    view = VIEW
    monkeypatch.setattr(CONFIG, "sync_timeout_s", 0.0)
    r = client.post("/api/simulation", json=view)
    assert r.status_code == 504 and r.json()["detail"]["url"].startswith("/api/simulations/")
    jid = r.json()["detail"]["id"]
    monkeypatch.setattr(CONFIG, "sync_timeout_s", 280.0)
    r = client.post("/api/simulation", json=view)                       # same request: waits for that job
    assert r.status_code == 200 and r.json()["simulation"]["id"] == jid and len(calls) == 1

    assert client.post("/api/simulation", json={"bbox": [7.25, 50.5, 7.0, 50.57]}).status_code == 422  # W > E
    monkeypatch.delitem(CONFIG.bbox.defaults, "inflow")
    r = client.post("/api/simulation", json={"bbox": AHR_BOX})
    assert r.status_code == 422 and "inflow" in r.json()["detail"]


if __name__ == "__main__":
    import sys
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
