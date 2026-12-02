import itertools
import json
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent

from models.trimodal_net import FastTriModalSynergyNet

app = FastAPI(title="Tri-Modal Cancer Drug Synergy API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

with open(BASE_DIR / "data" / "processed" / "metadata.json", "r", encoding="utf-8") as f:
    META = json.load(f)

DRUG_BY_ID = {d["id"]: d for d in META["drugs"]}
CELL_BY_ID = {c["id"]: c for c in META["cells"]}

store = torch.load(BASE_DIR / "data" / "processed" / "trimodal_store.pt", weights_only=True)
drug_list = sorted(store["struct_tokens"].keys())
cell_list = sorted(store["cell"].keys())

tables = {
    "struct_tokens": torch.stack([store["struct_tokens"][d] for d in drug_list]).to(device),
    "struct_mask":   torch.stack([store["struct_mask"][d] for d in drug_list]).to(device),
    "ds_expr":       torch.stack([store["ds_expr"][d] for d in drug_list]).to(device),
    "ds_mask":       torch.stack([store["ds_mask"][d] for d in drug_list]).to(device),
    "drs_expr":      torch.stack([store["drs_expr"][d] for d in drug_list]).to(device),
    "drs_mask":      torch.stack([store["drs_mask"][d] for d in drug_list]).to(device),
    "cell":          torch.stack([store["cell"][c] for c in cell_list]).to(device),
}

model = FastTriModalSynergyNet(hidden_dim=128, dropout=0.25, mode="trimodal").to(device)
model.load_state_dict(
    torch.load(BASE_DIR / "checkpoints" / "trimodal_production.pt", map_location=device, weights_only=True)
)
model.eval()

ALL_PAIRS = list(itertools.combinations(range(len(drug_list)), 2))
p1_ids, p2_ids = zip(*ALL_PAIRS)
P1_ALL = torch.tensor(p1_ids, dtype=torch.long, device=device)
P2_ALL = torch.tensor(p2_ids, dtype=torch.long, device=device)


class PredictRequest(BaseModel):
    drug_a_id: int = Field(..., ge=0, le=len(drug_list) - 1)
    drug_b_id: int = Field(..., ge=0, le=len(drug_list) - 1)
    cell_id: int = Field(..., ge=0, le=len(cell_list) - 1)


class RecommendRequest(BaseModel):
    cell_id: int = Field(..., ge=0, le=len(cell_list) - 1)
    top_k: int = Field(10, ge=1, le=50)


@app.get("/")
def serve_frontend():
    return FileResponse(BASE_DIR / "frontend" / "index.html")


@app.get("/api/health")
def health_check():
    return {"status": "online", "device": str(device), "drugs": len(drug_list), "cells": len(cell_list)}


@app.get("/api/options")
def get_options():
    return META


@app.post("/api/predict")
def predict_pair(req: PredictRequest):
    if req.drug_a_id == req.drug_b_id:
        raise HTTPException(status_code=400, detail="Please select two different drugs.")

    with torch.no_grad():
        d1 = torch.tensor([req.drug_a_id], dtype=torch.long, device=device)
        d2 = torch.tensor([req.drug_b_id], dtype=torch.long, device=device)
        c = torch.tensor([req.cell_id], dtype=torch.long, device=device)
        score, weights = model(d1, d2, c, tables)

    s_val = float(score.item())
    w_s, w_ds, w_drs = [round(float(x), 4) for x in weights.view(-1).cpu().tolist()]

    return {
        "drug_a": DRUG_BY_ID[req.drug_a_id],
        "drug_b": DRUG_BY_ID[req.drug_b_id],
        "cell_line": CELL_BY_ID[req.cell_id],
        "synergy_score": round(s_val, 3),
        "classification": "Synergistic" if s_val > 10.0 else "Additive / Non-Synergistic",
        "gate_weights": {
            "structure": w_s,
            "drug_signature_ds": w_ds,
            "resistance_signature_drs": w_drs,
        },
    }


@app.post("/api/recommend")
def recommend_combinations(req: RecommendRequest):
    with torch.no_grad():
        c_tensor = torch.full((len(ALL_PAIRS),), req.cell_id, dtype=torch.long, device=device)
        scores, weights = model(P1_ALL, P2_ALL, c_tensor, tables)

    scores_np = scores.cpu().numpy()
    weights_np = weights.cpu().numpy()
    top_idx = scores_np.argsort()[::-1][: req.top_k]

    recommendations = []
    for rank, idx in enumerate(top_idx, start=1):
        da_id, db_id = ALL_PAIRS[idx]
        w_s, w_ds, w_drs = [round(float(x), 4) for x in weights_np[idx]]
        recommendations.append({
            "rank": rank,
            "drug_a": DRUG_BY_ID[da_id]["name"],
            "drug_b": DRUG_BY_ID[db_id]["name"],
            "synergy_score": round(float(scores_np[idx]), 3),
            "gate_weights": {"structure": w_s, "ds": w_ds, "drs": w_drs},
        })

    return {"cell_line": CELL_BY_ID[req.cell_id], "recommendations": recommendations}