import json
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from backend.inference import DualOncologyEngine

app = FastAPI(title="Tri-Modal Oncology Synergy & Clinical Safety AI")

with open(r"data\processed\metadata.json", "r") as f:
    META = json.load(f)

DRUG_MAP = {d["id"]: d for d in META["drugs"]}
CELL_MAP = {c["id"]: c for c in META["cells"]}
DRUG_NAME_MAP = {d["id"]: d["name"] for d in META["drugs"]}

engine = DualOncologyEngine()


class PredictRequest(BaseModel):
    drug_a_id: int
    drug_b_id: int
    cell_id: int


class RecommendRequest(BaseModel):
    cell_id: int
    top_k: int = 10
    safe_only: bool = False


@app.get("/")
def serve_frontend():
    return FileResponse(r"frontend\index.html")


@app.get("/api/health")
def health():
    return {"status": "online", "device": str(engine.device)}


@app.get("/api/options")
def get_options():
    return META


@app.post("/api/predict")
def predict(req: PredictRequest):
    if req.drug_a_id == req.drug_b_id:
        raise HTTPException(status_code=400, detail="Please select two different drugs.")
    if req.drug_a_id not in DRUG_MAP or req.drug_b_id not in DRUG_MAP or req.cell_id not in CELL_MAP:
        raise HTTPException(status_code=404, detail="Invalid drug or cell line ID.")

    drug_a = DRUG_MAP[req.drug_a_id]
    drug_b = DRUG_MAP[req.drug_b_id]
    cell = CELL_MAP[req.cell_id]

    result = engine.predict_pair(
        drug_a_id=req.drug_a_id,
        drug_b_id=req.drug_b_id,
        cell_id=req.cell_id,
        drug_a_name=drug_a["name"],
        drug_b_name=drug_b["name"],
        cell_name=cell["name"],
    )
    return {
        "drug_a": drug_a,
        "drug_b": drug_b,
        "cell_line": cell,
        **result,
    }


@app.post("/api/recommend")
def recommend(req: RecommendRequest):
    if req.cell_id not in CELL_MAP:
        raise HTTPException(status_code=404, detail="Invalid cell line ID.")

    cell = CELL_MAP[req.cell_id]
    recs = engine.recommend_top(
        cell_id=req.cell_id,
        cell_name=cell["name"],
        drug_map=DRUG_NAME_MAP,
        top_k=req.top_k,
        safe_only=req.safe_only,
    )
    return {
        "cell_line": cell,
        "recommendations": recs,
    }
