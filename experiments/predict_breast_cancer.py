import itertools
import json
import urllib.parse
import urllib.request
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from run_experiments import tables, drug_list, drug2idx, cell2idx, device, SEED
from models.trimodal_net import FastTriModalSynergyNet

torch.manual_seed(SEED)

# 1. Resolve MCF7 and T47D DepMap IDs from DrugComb_cell_line_identifiers.xlsx
id_df = pd.read_excel(r"data\raw\DrugComb_cell_line_identifiers.xlsx")
target_cells = {}
for cname in ["MCF7", "T47D"]:
    match = id_df[id_df["name"].astype(str).str.replace("-", "").str.upper() == cname]
    if not match.empty:
        depmap = str(match["depmap_id"].iloc[0]).strip()
        if depmap in cell2idx:
            target_cells[cname] = depmap

print("Matched Breast Cancer Cell Lines:", target_cells)

# 2. Helper to resolve SMILES -> Drug Name via PubChem
def get_drug_name(smiles: str) -> str:
    try:
        q = urllib.parse.quote(smiles)
        url = f"https://nih.gov{q}/property/Title/JSON"
        req = urllib.request.urlopen(url, timeout=5)
        data = json.loads(req.read().decode())
        return data["PropertyTable"]["Properties"][0]["Title"]
    except Exception:
        return smiles[:25] + "..."

# 3. Train Tri-Modal Fusion model on full DrugComb dataset
df = pd.read_csv(r"data\processed\DrugComb_LINCS_PRISM.csv")
d1_all = torch.tensor([drug2idx[d] for d in df["drugname1"]], dtype=torch.long)
d2_all = torch.tensor([drug2idx[d] for d in df["drugname2"]], dtype=torch.long)
c_all = torch.tensor([cell2idx[c] for c in df["cellline"]], dtype=torch.long)
y_all = torch.tensor(df["score"].values, dtype=torch.float32)

loader = DataLoader(TensorDataset(d1_all, d2_all, c_all, y_all), batch_size=512, shuffle=True)
model = FastTriModalSynergyNet(hidden_dim=128, dropout=0.25, mode="trimodal").to(device)
opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
crit = nn.HuberLoss(delta=10.0)

print("Training Tri-Modal Fusion on DrugComb (35 epochs)...")
for ep in range(35):
    model.train()
    for d1, d2, c, y in loader:
        d1, d2, c, y = d1.to(device), d2.to(device), c.to(device), y.to(device)
        opt.zero_grad()
        pred, _ = model(d1, d2, c, tables)
        loss = crit(pred, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

# 4. Predict all 3,655 unique drug pairs for MCF7 and T47D
pairs = list(itertools.combinations(range(len(drug_list)), 2))
p1 = torch.tensor([p[0] for p in pairs], dtype=torch.long, device=device)
p2 = torch.tensor([p[1] for p in pairs], dtype=torch.long, device=device)

model.eval()
all_case_rows = []
name_cache = {}

with torch.no_grad():
    for cname, depmap_id in target_cells.items():
        c_tensor = torch.full((len(pairs),), cell2idx[depmap_id], dtype=torch.long, device=device)
        scores, weights = model(p1, p2, c_tensor, tables)
        scores = scores.cpu().numpy()
        weights = weights.cpu().numpy()

        top_idx = scores.argsort()[::-1][:10]
        print(f"\n=== TOP 10 PREDICTED SYNERGISTIC PAIRS FOR {cname} ({depmap_id}) ===")
        for rank, idx in enumerate(top_idx, start=1):
            s1, s2 = drug_list[pairs[idx][0]], drug_list[pairs[idx][1]]
            if s1 not in name_cache:
                name_cache[s1] = get_drug_name(s1)
            if s2 not in name_cache:
                name_cache[s2] = get_drug_name(s2)

            w_s, w_ds, w_drs = weights[idx]
            print(f"  Rank {rank:02d}: {name_cache[s1]} + {name_cache[s2]} | "
                  f"Pred Score: {scores[idx]:.2f} | Gate [Struct, DS, DRS]: [{w_s:.2f}, {w_ds:.2f}, {w_drs:.2f}]")
            all_case_rows.append({
                "Cell_Line": cname,
                "Rank": rank,
                "Drug_A": name_cache[s1],
                "Drug_B": name_cache[s2],
                "Pred_Score": round(float(scores[idx]), 4),
                "w_struct": round(float(w_s), 3),
                "w_ds": round(float(w_ds), 3),
                "w_drs": round(float(w_drs), 3),
            })

pd.DataFrame(all_case_rows).to_csv("results/breast_cancer_top_pairs.csv", index=False)
print("\n[SAVED] results/breast_cancer_top_pairs.csv")
