---
title: Synergy Trimodal AI
sdk: gradio
app_file: app.py
pinned: false
---
# Tri-Modal Oncology Synergy & Clinical Safety AI

An end-to-end precision oncology decision-support platform that jointly predicts **anti-cancer drug combination efficacy (`S-Score`)** and **adverse-event toxicity risk (`Risk %`)** across **3,655 drug pairs per cancer cell line**.

Unlike conventional synergy models that optimize solely for efficacy using single-modality chemical features, this framework combines a **Tri-Modal Gated Attention Synergy Network (`FastTriModalSynergyNet`)** with a **calibrated clinical safety classifier** inside a GPU-accelerated **FastAPI + HTML/JS** dashboard.

---

## Key Features

* **Tri-Modal Drug Representation:** Fuses **Chemical Structure (SMILES)**, **Drug-Induced Gene Expression Signatures (`DS`)**, and **Drug Resistance Signatures (`DRS`)** into a shared `128`-dimensional latent space.
* **Interpretable Cross-Modal Gated Fusion:** Outputs per-prediction modality attention weights (`Structure %`, `DS %`, `DRS %`) to explain which biological or chemical signal drove each prediction.
* **Order-Invariant Pair & Multi-Omics Cell Modeling:** Combines drug embeddings symmetrically via \([z_a + z_b,\; \vert{}z_a - z_b\vert{},\; z_a \odot z_b]\) alongside DepMap multi-omics cell line profiles.
* **Calibrated Clinical Safety Triage (`< 30%` Risk Threshold):** Pairs synergy predictions (`S-Score > 10.0`) with an adverse-event classifier calibrated above the `28.3%` baseline prior (`threshold = 0.30`) to separate safe candidates from high-toxicity combinations.
* **Vectorized GPU All-Pairs Screening:** Screens all **3,655 combinations** for any selected cell line in a single vectorized forward pass.

---

## Clinical Decision Readiness Tiers

| Clinical Verdict | Synergy Condition | Toxicity Condition | Recommended Action |
| :--- | :--- | :--- | :--- |
| **Optimal Candidate** | `S-Score > 10.0` | `Risk < 30.0%` | High synergy with low predicted adverse-event risk; prioritize for validation. |
| **Synergistic — Toxicity Warning** | `S-Score > 10.0` | `Risk >= 30.0%` | Strong synergy predicted, but elevated side-effect risk requires dose adjustment. |
| **Additive / Low Efficacy** | `S-Score <= 10.0` | `Risk < 30.0%` | Low toxicity risk, but combination does not exceed single-agent baseline. |
| **Contraindicated / Avoid** | `S-Score <= 10.0` | `Risk >= 30.0%` | Elevated adverse-event risk without synergistic benefit. |

---

## Repository Structure

synergy_trimodal/
├── backend/
│   ├── inference.py                        # DualOncologyEngine (GPU tri-modal synergy + calibrated safety)
│   └── main.py                             # FastAPI REST endpoints & static dashboard server
├── checkpoints/
│   ├── safety_pair_classifier.joblib       # Calibrated adverse-event pair classifier
│   └── trimodal_production.pt              # Trained FastTriModalSynergyNet weights
├── data/
│   ├── processed/
│   │   ├── splits/
│   │   │   ├── AlmanacLINCS_PRISM.csv
│   │   │   ├── drugcomb_clean.csv
│   │   │   ├── DrugComb_LINCS_PRISM.csv
│   │   │   ├── DrugCombDBLINCS_PRISM.csv
│   │   │   ├── metadata.json
│   │   │   ├── OncologyScreenLINCS_PRISM.csv
│   │   │   └── OneillLINCS_PRISM.csv
│   │   ├── side_effect_map.json
│   │   ├── study_*.csv                     # 20 processed combination study datasets
│   │   ├── trimodal_features.pt
│   │   └── trimodal_store.pt
│   └── raw/
│       ├── github_drs/
│       │   └── DrugCombinationPrediction_DRS-main/
│       │       ├── data/                   # Normalized cell graphs & drug embeddings (.npy)
│       │       ├── dbs/                    # Raw PRISM benchmark CSVs
│       │       ├── models/                 # Baseline ML models & SynergyX reference architecture
│       │       └── README.md
│       ├── DrugComb_cell_line_identifiers.xlsx
│       └── summary_v_1_5.csv
├── experiments/
│   ├── __init__.py
│   ├── clinical_safety_benchmark.csv
│   ├── cold_split_eval.py
│   ├── evaluate_combined_safety.py
│   ├── plot_results.py
│   ├── predict_breast_cancer.py
│   ├── run_experiments.py
│   └── top_optimal_candidates.csv
├── frontend/
│   └── index.html                          # Static web dashboard UI
├── models/
│   ├── __init__.py
│   └── trimodal_net.py                     # FastTriModalSynergyNet model architecture
├── pipeline/
│   ├── __init__.py
│   ├── build_side_effect_map.py
│   ├── export_production_model.py
│   ├── resolve_all_drugs.py
│   └── safety_adapter.py
├── results/
│   ├── benchmark_summary.csv
│   ├── breast_cancer_top_pairs_named.csv
│   ├── breast_cancer_top_pairs.csv
│   ├── cold_split_summary.csv
│   ├── fig1_ablation_mse.png
│   └── fig2_gate_weights.png
├── tests/
│   └── test_api.py                         # FastAPI endpoint tests
├── .gitignore
├── .python-version
├── README.md
└── requirements.txt
---

## Quick Start

### 1. Activate Virtual Environment
```cmd
cd /d D:\synergy_trimodal
.venv\Scripts\activate.bat
```

### 2. Run the Full-Dataset Clinical Safety Benchmark (Optional)
Evaluates all **3,655 drug pairs** across every cell line and exports summary CSVs to `experiments\`:
```cmd
python -m experiments.evaluate_combined_safety
```

### 3. Launch the FastAPI Web Dashboard
Start Uvicorn on port **`8080`** (without `--reload` so `.venv` file timestamps do not trigger restart loops):
```cmd
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8080
```
Open **`http://127.0.0.1:8080/`** in Chrome or Edge.

---

## Representative Benchmark Results (3,655 Pairs / Cell Line)

| Cell Line | Tissue | Optimal Candidates | Toxicity Warnings (`Risk >= 30%`) | Synergistic Pairs Filtered | Contraindicated Avoided |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **MCF7** | Breast | 222 | 35 | 13.6% | 430 |
| **BT-549** | Breast | 271 | 113 | 29.4% | 352 |
| **NCI-H838** | Lung | 834 | 226 | 21.3% | 239 |
| **OVCAR3** | Ovary | 678 | 148 | 17.9% | 317 |
| **COLO 800** | Skin | 1,913 | 312 | 14.0% | 153 |

---

## REST API Reference

* `GET /` — Serves the interactive web dashboard (`frontend/index.html`).
* `GET /api/health` — Returns server status and active compute device (`cuda` or `cpu`).
* `GET /api/options` — Returns available drugs and cancer cell lines from `metadata.json`.
* `POST /api/predict` — Evaluates a single `(drug_a_id, drug_b_id, cell_id)` combination for synergy score, modality weights, adverse-event risk, and clinical verdict.
* `POST /api/recommend` — Screens all `3,655` pairs for a given `cell_id` with optional `safe_only` (`Risk < 30%`) filtering.
