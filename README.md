# Tri-Modal Gated Attention Network for Cancer Drug Synergy Prediction

An end-to-end Deep Learning research pipeline and full-stack web application that predicts synergistic anticancer drug combinations by fusing **Chemical Substructures**, **Drug-Induced Gene Signatures (DS)**, and **Drug Resistance Signatures (DRS)** alongside **Multi-Omics Cancer Cell-Line Profiles**.

## Key Research Contributions
1. **Symmetric Gated Tri-Modal Fusion (`models/trimodal_net.py`):** Integrates Chemical Structure, DS, and DRS simultaneously using Multi-Head Self-Attention and adaptive Softmax gating, enforcing permutation symmetry (`Synergy(A,B) == Synergy(B,A)`).
2. **Triple-Channel DEG Encoding:** Combines significance-masked gene expression (`expr * mask`), raw fold-change (`expr`), and binary significance indicators (`mask`).
3. **Comprehensive Validation (`run_experiments.py` & `cold_split_eval.py`):** Evaluated across 5 benchmark datasets (`DrugComb`, `ALMANAC`, `DrugCombDB`, `O'Neil`, `OncologyScreen`) under both 5-fold CV and strict entity-disjoint `GroupKFold` splits (`Cold-Pair`, `Cold-Drug`, `Cold-Cell`).
4. **Full-Stack Inference App (`backend/main.py` & `frontend/index.html`):** Real-time GPU-accelerated FastAPI service and interactive web dashboard for drug-pair scoring and combinatorial screening.

## Quick Start
```bash
# 1. Activate environment & install dependencies
.venv\Scripts\activate.bat
pip install -r requirements.txt

# 2. Run benchmark & ablation experiments
python run_experiments.py

# 3. Launch the Full-Stack Web Dashboard
python -m uvicorn backend.main:app --reload --port 8000
```
Open `http://127.0.0` in your browser.
