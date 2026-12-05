import json
import os
import re
import warnings
import joblib
import pandas as pd
import torch
from sklearn.exceptions import InconsistentVersionWarning
from models.trimodal_net import FastTriModalSynergyNet

warnings.filterwarnings("ignore", category=InconsistentVersionWarning)

RISK_THRESHOLD = 0.30  # Calibrated above 0.2833 base prior (max observed = 0.3733)


def _norm_key(val: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(val).strip().lower())


def canonical_pair(drug_a: str, drug_b: str):
    return tuple(sorted([str(drug_a).strip(), str(drug_b).strip()], key=str.casefold))


def get_clinical_verdict(synergy_score: float, risk_prob: float) -> dict:
    is_synergistic = synergy_score > 10.0
    is_high_risk = risk_prob >= RISK_THRESHOLD

    if is_synergistic and not is_high_risk:
        return {
            "verdict": "Optimal Candidate",
            "tier": "optimal",
            "action": "High synergy with low predicted adverse-event risk; prioritize for validation.",
        }
    if is_synergistic and is_high_risk:
        return {
            "verdict": "Synergistic — Toxicity Warning",
            "tier": "warning",
            "action": "Strong synergy predicted, but elevated side-effect risk requires dose adjustment.",
        }
    if not is_synergistic and not is_high_risk:
        return {
            "verdict": "Additive / Low Efficacy",
            "tier": "neutral",
            "action": "Low toxicity risk, but combination does not exceed single-agent baseline.",
        }
    return {
        "verdict": "Contraindicated / Avoid",
        "tier": "danger",
        "action": "Elevated adverse-event risk without synergistic benefit.",
    }


def _to_tensor(val, device):
    return val.to(device) if isinstance(val, torch.Tensor) else torch.tensor(val, device=device)


class DualOncologyEngine:
    def __init__(
        self,
        synergy_ckpt: str = r"checkpoints\trimodal_production.pt",
        safety_ckpt: str = r"checkpoints\safety_pair_classifier.joblib",
        store_path: str = r"data\processed\trimodal_store.pt",
        meta_path: str = r"data\processed\metadata.json",
        side_effect_path: str = r"data\processed\side_effect_map.json",
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 1. Load Metadata to preserve exact ID -> SMILES / DepMap ordering
        with open(meta_path, "r") as f:
            meta = json.load(f)

        drugs_sorted = sorted(meta["drugs"], key=lambda d: d["id"])
        cells_sorted = sorted(meta["cells"], key=lambda c: c["id"])
        self.num_drugs = len(drugs_sorted)

        # 2. Build Batched GPU Feature Tables from trimodal_store.pt
        store = torch.load(store_path, map_location="cpu", weights_only=False)
        smiles_list = [d["smiles"] for d in drugs_sorted]
        depmap_list = [c["depmap_id"] for c in cells_sorted]

        self.tables = {
            "struct_tokens": torch.stack([_to_tensor(store["struct_tokens"][s], self.device) for s in smiles_list]),
            "struct_mask": torch.stack([_to_tensor(store["struct_mask"][s], self.device) for s in smiles_list]),
            "ds_expr": torch.stack([_to_tensor(store["ds_expr"][s], self.device) for s in smiles_list]),
            "ds_mask": torch.stack([_to_tensor(store["ds_mask"][s], self.device) for s in smiles_list]),
            "drs_expr": torch.stack([_to_tensor(store["drs_expr"][s], self.device) for s in smiles_list]),
            "drs_mask": torch.stack([_to_tensor(store["drs_mask"][s], self.device) for s in smiles_list]),
            "cell": torch.stack([_to_tensor(store["cell"][cid], self.device) for cid in depmap_list]),
        }

        # 3. Load Tri-Modal Synergy Model onto GPU
        state = torch.load(synergy_ckpt, map_location=self.device, weights_only=False)
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]

        self.synergy_model = FastTriModalSynergyNet(hidden_dim=128).to(self.device)
        self.synergy_model.load_state_dict(state)
        self.synergy_model.eval()

        # 4. Load Side-Effect Safety Classifier & build case/hyphen-insensitive lookup maps
        self.safety_model = joblib.load(safety_ckpt)
        ohe = self.safety_model.named_steps["prep"].transformers_[0][1]
        self.drug_vocab = {_norm_key(cat): str(cat) for cat in list(ohe.categories_[0]) + list(ohe.categories_[1])}
        self.cell_vocab = {_norm_key(cat): str(cat) for cat in ohe.categories_[2]}

        # 5. Load Specific Adverse-Event Phenotype Map
        if os.path.exists(side_effect_path):
            with open(side_effect_path, "r", encoding="utf-8") as f:
                self.side_effect_map = json.load(f)
        else:
            self.side_effect_map = {}
    def _resolve_drug(self, name: str) -> str:
        s = str(name).strip()
        return self.drug_vocab.get(_norm_key(s), s)

    def _resolve_cell(self, name: str) -> str:
        s = str(name).strip()
        return self.cell_vocab.get(_norm_key(s), s)

    def get_pair_side_effects(self, drug_a_name: str, drug_b_name: str) -> dict:
        info_a = self.side_effect_map.get(_norm_key(drug_a_name), {})
        info_b = self.side_effect_map.get(_norm_key(drug_b_name), {})
        rx_a = info_a.get("reactions", [])
        rx_b = info_b.get("reactions", [])

        set_b = {r.lower() for r in rx_b}
        overlapping = [r for r in rx_a if r.lower() in set_b]

        seen = set()
        combined = []
        for r in overlapping + rx_a[:3] + rx_b[:3]:
            if r.lower() not in seen:
                seen.add(r.lower())
                combined.append(r)

        return {
            "overlapping": overlapping,
            "combined": combined[:5],
            "drug_a_reactions": rx_a[:4],
            "drug_b_reactions": rx_b[:4],
            "source": f"{info_a.get('source', 'Clinical Profile')} / {info_b.get('source', 'Clinical Profile')}",
        }

    def predict_safety_batch(self, pairs: list[tuple[str, str, str]]) -> list[float]:
        rows = []
        for da, db, cell in pairs:
            d_low, d_high = canonical_pair(self._resolve_drug(da), self._resolve_drug(db))
            rows.append({
                "drug_low": d_low,
                "drug_high": d_high,
                "cell_line": self._resolve_cell(cell),
            })
        df = pd.DataFrame(rows, columns=["drug_low", "drug_high", "cell_line"])
        probs = self.safety_model.predict_proba(df)[:, 1]
        return [float(p) for p in probs]

    @torch.no_grad()
    def predict_pair(
        self,
        drug_a_id: int,
        drug_b_id: int,
        cell_id: int,
        drug_a_name: str,
        drug_b_name: str,
        cell_name: str,
    ) -> dict:
        da = torch.tensor([drug_a_id], dtype=torch.long, device=self.device)
        db = torch.tensor([drug_b_id], dtype=torch.long, device=self.device)
        ci = torch.tensor([cell_id], dtype=torch.long, device=self.device)

        score_t, gate_t = self.synergy_model(da, db, ci, self.tables)
        score = float(score_t.item())
        gates = gate_t[0].cpu().tolist()
        risk_prob = self.predict_safety_batch([(drug_a_name, drug_b_name, cell_name)])[0]
        decision = get_clinical_verdict(score, risk_prob)
        side_effects = self.get_pair_side_effects(drug_a_name, drug_b_name)

        return {
            "synergy_score": round(score, 4),
            "classification": "Synergistic" if score > 10.0 else "Non-Synergistic",
            "gate_weights": {
                "structure": round(gates[0], 4),
                "drug_signature_ds": round(gates[1], 4),
                "resistance_signature_drs": round(gates[2], 4),
            },
            "safety": {
                "risk_probability": round(risk_prob, 4),
                "risk_percent": round(risk_prob * 100, 1),
                "status": "High Risk" if risk_prob >= RISK_THRESHOLD else "Low Risk",
            },
            "clinical_decision": decision,
            "side_effects": side_effects,
        }

    @torch.no_grad()
    def recommend_top(
        self,
        cell_id: int,
        cell_name: str,
        drug_map: dict[int, str],
        top_k: int = 10,
        safe_only: bool = False,
    ) -> list[dict]:
        idx_a, idx_b = torch.triu_indices(self.num_drugs, self.num_drugs, offset=1, device=self.device)
        ci = torch.full((idx_a.shape[0],), cell_id, dtype=torch.long, device=self.device)

        scores_t, gates_t = self.synergy_model(idx_a, idx_b, ci, self.tables)

        sorted_indices = torch.argsort(scores_t, descending=True)[:60].cpu().tolist()
        candidates = []
        pair_names = []

        for idx in sorted_indices:
            a_id = int(idx_a[idx].item())
            b_id = int(idx_b[idx].item())
            da_name = drug_map[a_id]
            db_name = drug_map[b_id]
            candidates.append((a_id, b_id, da_name, db_name, float(scores_t[idx].item()), gates_t[idx].cpu().tolist()))
            pair_names.append((da_name, db_name, cell_name))

        risk_probs = self.predict_safety_batch(pair_names)
        results = []

        for (a_id, b_id, da_name, db_name, score, gates), r_prob in zip(candidates, risk_probs):
            if safe_only and r_prob >= RISK_THRESHOLD:
                continue
            decision = get_clinical_verdict(score, r_prob)
            se = self.get_pair_side_effects(da_name, db_name)
            results.append({
                "rank": len(results) + 1,
                "drug_a": da_name,
                "drug_b": db_name,
                "synergy_score": round(score, 4),
                "gate_weights": {
                    "structure": round(gates[0], 4),
                    "ds": round(gates[1], 4),
                    "drs": round(gates[2], 4),
                },
                "risk_probability": round(r_prob, 4),
                "risk_percent": round(r_prob * 100, 1),
                "clinical_verdict": decision["verdict"],
                "clinical_tier": decision["tier"],
                "top_side_effects": se["combined"][:3],
            })
            if len(results) >= top_k:
                break

        return results
