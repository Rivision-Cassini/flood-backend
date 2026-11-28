"""API tests with FastAPI's TestClient (needs the flood-modeling data next to this project).

    python -m pytest tests/ -q      or      python tests/test_api.py
The bbox job test replaces the data download by the floodplain test raster, so it runs offline.
"""
import time

from fastapi.testclient import TestClient

from flood_backend.app import app

client = TestClient(app)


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


def test_simulation_job():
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


def test_bbox_job(monkeypatch):
    """bbox job end to end with the data step replaced by the floodplain test raster (no downloads)."""
    import json
    from pathlib import Path
    import numpy as np
    import flood_backend.acquire as acq
    data = Path(__file__).resolve().parents[2] / "flood-modeling" / "data" / "test_rasters"
    calls = []

    def fake_acquire(bbox, folder, river=None, settings=None, progress=None):
        calls.append((bbox, river))
        Path(folder).mkdir(parents=True, exist_ok=True)
        progress(0.5, "terrain")
        info = dict(bbox=bbox, dx_m=20.0, terrain="test raster", river=river or "test", channel_depth_m=1.0)
        line = np.array([[bbox[0] - 0.01, bbox[1] + 0.01], [bbox[2] + 0.01, bbox[3] - 0.01]])
        acq._write_region(Path(folder) / "region.geojson", bbox, line, info)
        return dict(dem=str(data / "02_floodplain.tif"), river=str(data / "02_river_mask.npy"), landcover=None,
                    info=info)

    monkeypatch.setattr(acq, "acquire", fake_acquire)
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
    meta = json.loads((Path(acq.__file__).parents[1] / "results" / jid / "job.json").read_text())
    assert meta["scenario"]["roughness"]["scale"] == 1.2 and meta["scenario"]["terrain"]["dem"].endswith(".tif")


if __name__ == "__main__":
    import sys
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
