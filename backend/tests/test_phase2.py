"""Phase 1 calibration & Phase 2 reliability / CAP-v1.2 / Indian district tests."""

import xml.etree.ElementTree as ET

import numpy as np
import pytest

from app.constants import H, W
from app.ml.calibration import PlattCalibrator
from app.ml.reliability import FRI_DISCLAIMER, classify_fri, summarize_fri_grid
from app.services import export_service
from app.services.district_service import INDIA_DISTRICTS, summarize_districts

API = "/api/v1"


def test_platt_calibrator_identity_and_logit_shift():
    raw = np.full((10, 4, 8, 8), 0.7, dtype=np.float32)

    ident = PlattCalibrator()
    assert not ident.is_active
    assert np.allclose(ident.calibrate(raw), raw)

    # Negative intercept shifts elevated Focal-loss logits downward.
    shifted = PlattCalibrator({"tp": {"a": 1.0, "b": -2.0}})
    assert shifted.is_active
    out = shifted.calibrate(raw)
    assert out.shape == raw.shape
    assert np.allclose(out[:, 0], 0.7, atol=1e-5)
    assert float(out[:, 1].mean()) < 0.35


def test_fri_tiers_and_grid_summary():
    assert classify_fri(0.10)["code"] == "HIGH_CONFIDENCE"
    assert classify_fri(0.30)["code"] == "GUARDED"
    assert classify_fri(0.55)["code"] == "ELEVATED_UNCERTAINTY"
    assert classify_fri(0.85)["code"] == "CRITICAL_DIVERGENCE"

    grid = np.zeros((H, W), dtype=np.float32)
    grid[20:40, 20:40] = 0.80
    summary = summarize_fri_grid(grid)
    assert summary["disclaimer"] == FRI_DISCLAIMER
    assert summary["peak_p_bust"] == pytest.approx(0.8, abs=1e-4)
    assert summary["tiers"]["CRITICAL_DIVERGENCE"]["cells"] == 400
    assert sum(t["cells"] for t in summary["tiers"].values()) == H * W


def test_export_cap_v12_xml():
    p_bust = np.zeros((H, W), dtype=np.float32)
    p_bust[30:42, 60:74] = 0.78
    conf = np.full((H, W), 62.0, dtype=np.float32)

    raw = export_service.export_cap_xml("run-cap-1", "tp", 3, p_bust, conf)
    root = ET.fromstring(raw)
    assert root.tag == "{urn:oasis:names:tc:emergency:cap:1.2}alert"
    ns = {"cap": "urn:oasis:names:tc:emergency:cap:1.2"}
    assert root.findtext("cap:sender", namespaces=ns) == "aether-bust@moes.gov.in"
    assert root.findtext("cap:info/cap:category", namespaces=ns) == "Met"
    assert root.findtext("cap:info/cap:severity", namespaces=ns) == "Extreme"
    areas = root.findall("cap:info/cap:area", namespaces=ns)
    assert len(areas) >= 1
    assert areas[0].findtext("cap:polygon", namespaces=ns)

    # Empty grid still produces a valid CAP alert without failing.
    empty_xml = export_service.export_cap_xml("run-cap-2", "t2m", 1, np.zeros((H, W), dtype=np.float32), conf)
    assert ET.fromstring(empty_xml).findtext("cap:info/cap:severity", namespaces=ns) == "Minor"


def test_district_summary_covers_all_registered_hubs():
    p_bust = np.full((H, W), 0.12, dtype=np.float32)
    conf = np.full((H, W), 80.0, dtype=np.float32)
    err = np.full((H, W), 1.5, dtype=np.float32)
    rows = summarize_districts(p_bust, conf, err)
    assert len(rows) == len(INDIA_DISTRICTS)
    assert all(r["n_cells"] >= 1 for r in rows)
    assert all(r["fri_code"] == "HIGH_CONFIDENCE" for r in rows)


async def test_phase2_endpoints_and_cap_export(client, demo_run_id):
    r_fri = await client.get(
        f"{API}/reliability-summary",
        params={"run_id": demo_run_id, "variable": "tp", "lead_time": 3},
    )
    assert r_fri.status_code == 200
    fri = r_fri.json()
    assert fri["dominant_tier"] in ("HIGH_CONFIDENCE", "GUARDED", "ELEVATED_UNCERTAINTY", "CRITICAL_DIVERGENCE")
    assert "not an official IMD" in fri["disclaimer"]

    r_dist = await client.get(
        f"{API}/district-summary",
        params={"run_id": demo_run_id, "variable": "tp", "lead_time": 3, "limit": 10},
    )
    assert r_dist.status_code == 200
    dist = r_dist.json()
    assert len(dist["items"]) == 10
    assert dist["total"] == len(INDIA_DISTRICTS)

    r_cap = await client.get(
        f"{API}/export",
        params={"run_id": demo_run_id, "variable": "tp", "layer": "p_bust", "lead_time": 3, "format": "cap"},
    )
    assert r_cap.status_code == 200
    assert "xml" in r_cap.headers["content-type"]
    assert ET.fromstring(r_cap.content).tag.endswith("alert")

    r_metrics = await client.get(
        f"{API}/telemetry/run-metrics",
        params={"run_id": demo_run_id, "variable": "tp"},
    )
    assert r_metrics.status_code == 200
    met = r_metrics.json()
    assert len(met["confidence_curve"]) == 10


def test_deterministic_inference_and_chat_provenance(run_service):
    from app.services.chat_service import ChatAgent

    x = np.zeros((1, 10, 10, H, W), dtype=np.float32)
    r1 = run_service.runner.run_tensor(x)
    r2 = run_service.runner.run_tensor(x)
    assert np.allclose(r1.confidence, r2.confidence)
    assert np.array_equal(r1.severity, r2.severity)

    agent = ChatAgent(run_service, client=None)  # type: ignore[arg-type]
    if run_service.runner.is_loaded:
        prov_unverified = agent._get_provenance("gfs_20261209_12z")
        assert "verified trained BustNet" in prov_unverified
        assert "SYNTHETIC/unverified input" in prov_unverified
        assert "2019 extreme" not in prov_unverified
        assert "SYNTHETIC/unverified input" in agent._get_provenance("55afd9c6-cac1-5e8e-ae77-1ca36da64ce8")
