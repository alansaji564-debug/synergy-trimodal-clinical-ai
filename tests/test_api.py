import pytest
from fastapi.testclient import TestClient
from backend.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health_and_options(client):
    h_res = client.get("/api/health")
    assert h_res.status_code == 200
    h_data = h_res.json()
    assert h_data["status"] == "online"
    assert h_data["device"] in {"cuda", "cpu"}

    o_res = client.get("/api/options")
    assert o_res.status_code == 200
    o_data = o_res.json()
    assert len(o_data["drugs"]) == 86
    assert len(o_data["cells"]) == 168


def test_predict_and_side_effects(client):
    payload = {"drug_a_id": 0, "drug_b_id": 1, "cell_id": 0}
    res = client.post("/api/predict", json=payload)
    assert res.status_code == 200
    data = res.json()

    # Check core synergy and modality gate outputs
    assert isinstance(data["synergy_score"], float)
    gates = data["gate_weights"]
    gate_sum = gates["structure"] + gates["drug_signature_ds"] + gates["resistance_signature_drs"]
    assert abs(gate_sum - 1.0) < 1e-2

    # Check clinical safety and specific side-effect phenotypes
    assert 0.0 <= data["safety"]["risk_probability"] <= 1.0
    assert data["clinical_decision"]["tier"] in {"optimal", "warning", "neutral", "danger"}
    assert "side_effects" in data
    assert len(data["side_effects"]["combined"]) > 0


def test_order_invariance_symmetry(client):
    res_ab = client.post("/api/predict", json={"drug_a_id": 2, "drug_b_id": 15, "cell_id": 5})
    res_ba = client.post("/api/predict", json={"drug_a_id": 15, "drug_b_id": 2, "cell_id": 5})
    assert res_ab.status_code == 200
    assert res_ba.status_code == 200

    data_ab = res_ab.json()
    data_ba = res_ba.json()
    assert abs(data_ab["synergy_score"] - data_ba["synergy_score"]) < 1e-4
    assert abs(data_ab["safety"]["risk_probability"] - data_ba["safety"]["risk_probability"]) < 1e-4


def test_safe_filtered_screening(client):
    res = client.post("/api/recommend", json={"cell_id": 0, "top_k": 5, "safe_only": True})
    assert res.status_code == 200
    recs = res.json()["recommendations"]
    assert len(recs) == 5

    scores = [r["synergy_score"] for r in recs]
    assert scores == sorted(scores, reverse=True)
    for r in recs:
        assert r["risk_probability"] < 0.30
        assert "top_side_effects" in r


def test_invalid_id_guardrail(client):
    res = client.post("/api/predict", json={"drug_a_id": 9999, "drug_b_id": 1, "cell_id": 0})
    assert res.status_code in {400, 404, 422}
