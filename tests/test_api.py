"""API tests with FastAPI's TestClient (needs the flood-modeling data next to this project).

    python -m pytest tests/ -q      or      python tests/test_api.py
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


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
