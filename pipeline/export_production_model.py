import json
import os
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from rdkit import Chem
from run_experiments import tables, drug_list, cell_list, drug2idx, cell2idx, device, SEED
from models.trimodal_net import FastTriModalSynergyNet

torch.manual_seed(SEED)
os.makedirs("checkpoints", exist_ok=True)

# 1. Build human-readable drug names (merging named CSV + RDKit canonical SMILES)
def can_smi(s):
    m = Chem.MolFromSmiles(str(s))
    return Chem.MolToSmiles(m, isomericSmiles=False) if m else str(s)

KNOWN_DRUGS = {
    "Vemurafenib": "CCCS(=O)(=O)Nc1ccc(F)c(C(=O)c2c[nH]c3ncc(-c4ccc(Cl)cc4)cc23)c1F",
    "AZD8055": "COc1ccc(-c2ccc3c(N4CCOCC4)nc(N4C[C@H](C)O[C@H](C)C4)nc3n2)cc1CO",
    "Ganetespib": "CC(C)C1=CC(=C2NNC(=O)N2c2ccc3c(c2)n(C)c2ccccc23)C(=O)C=C1O",
    "Cabozantinib": "COc1cc2nccc(Oc3ccc(NC(=O)C4(C(=O)Nc5ccc(F)cc5)CC4)cc3)c2cc1OC",
    "Navitoclax": "CC1(C)CCC(c2ccc(Cl)cc2)=C(CN2CCN(c3ccc(C(=O)NS(=O)(=O)c4ccc(NCC5CCOCC5)c([N+](=O)[O-])c4)cc3)CC2)C1",
    "Tipifarnib": "Cn1cncc1C(N)(c1ccc(Cl)cc1)c1ccc2c(c1)c(-c1cccc(Cl)c1)cc(=O)n2C",
    "Palbociclib": "CC(=O)c1c(C)c2cnc(Nc3ccc(N4CCNCC4)cn3)nc2n(C2CCCC2)c1=O",
    "Elesclomol": "CN(NC(=O)CC(=O)NN(C)C(=S)c1ccccc1)C(=S)c1ccccc1",
    "Selumetinib": "Cn1cnc2c(F)c(Nc3ccc(Br)cc3Cl)c(C(=O)OCCO)cc21",
    "MK-2206": "NC1(c2ccc(-c3nc4ccn5c(=O)[nH]nc5c4cc3-c3ccccc3)cc2)CCC1",
    "Miransertib": "CC1(O)CC(c2nc(-c3ccc4ccc(-c5ccccc5)nc4c3)c3c(N)nccn23)C1",
    "Idelalisib": "CCC(Nc1ncnc2nc[nH]c12)c1nc2cccc(F)c2c(=O)n1-c1ccccc1",
}
can_to_name = {can_smi(v): k for k, v in KNOWN_DRUGS.items()}

drugs_meta = []
for idx, smi in enumerate(drug_list):
    c = can_smi(smi)
    label = can_to_name.get(c, f"Compound-{idx+1:02d} ({smi[:18]}...)")
    drugs_meta.append({"id": idx, "name": label, "smiles": smi})

# 2. Build human-readable cell line names + tissue info from DrugComb Excel
id_df = pd.read_excel(r"data\raw\DrugComb_cell_line_identifiers.xlsx")
depmap_lookup = {}
for _, row in id_df.dropna(subset=["depmap_id"]).iterrows():
    dm = str(row["depmap_id"]).strip()
    ccle = str(row.get("ccle_name", ""))
    tissue = ccle.split("_", 1)[1].title() if "_" in ccle else "Cancer"
    depmap_lookup[dm] = {"name": str(row["name"]).strip(), "tissue": tissue}

cells_meta = []
for idx, dm in enumerate(cell_list):
    info = depmap_lookup.get(dm, {"name": dm, "tissue": "Unknown"})
    cells_meta.append({"id": idx, "depmap_id": dm, "name": info["name"], "tissue": info["tissue"]})

with open(r"data\processed\metadata.json", "w") as f:
    json.dump({"drugs": drugs_meta, "cells": cells_meta}, f, indent=2)

# 3. Train & save final production model on DrugComb
df = pd.read_csv(r"data\processed\DrugComb_LINCS_PRISM.csv")
d1_all = torch.tensor([drug2idx[d] for d in df["drugname1"]], dtype=torch.long)
d2_all = torch.tensor([drug2idx[d] for d in df["drugname2"]], dtype=torch.long)
c_all = torch.tensor([cell2idx[c] for c in df["cellline"]], dtype=torch.long)
y_all = torch.tensor(df["score"].values, dtype=torch.float32)

loader = DataLoader(TensorDataset(d1_all, d2_all, c_all, y_all), batch_size=512, shuffle=True)
model = FastTriModalSynergyNet(hidden_dim=128, dropout=0.25, mode="trimodal").to(device)
opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
crit = nn.HuberLoss(delta=10.0)

print("Training production Tri-Modal model (35 epochs)...")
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

torch.save(model.state_dict(), r"checkpoints\trimodal_production.pt")
print("[SAVED] checkpoints/trimodal_production.pt and data/processed/metadata.json")
