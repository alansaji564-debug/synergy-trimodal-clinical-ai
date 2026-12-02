import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import GroupKFold
from run_experiments import compute_metrics, fast_evaluate, tables, drug2idx, cell2idx, device, SEED
from models.trimodal_net import FastTriModalSynergyNet

torch.manual_seed(SEED)
np.random.seed(SEED)


def run_cold_split(csv_path: str, split_type: str = "cold_cell", mode: str = "trimodal", epochs: int = 35):
    df = pd.read_csv(csv_path)
    d1_all = torch.tensor([drug2idx[d] for d in df["drugname1"]], dtype=torch.long)
    d2_all = torch.tensor([drug2idx[d] for d in df["drugname2"]], dtype=torch.long)
    c_all = torch.tensor([cell2idx[c] for c in df["cellline"]], dtype=torch.long)
    y_all = torch.tensor(df["score"].values, dtype=torch.float32)

    # Group by cell line (unseen cancers) or drug pair / primary drug (unseen drugs)
    if split_type == "cold_cell":
        groups = df["cellline"].values
    elif split_type == "cold_pair":
        groups = (df["drugname1"] + "_" + df["drugname2"]).values
    else:
        groups = df["drugname1"].values

    gkf = GroupKFold(n_splits=5)
    fold_rows = []

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(df, groups=groups), start=1):
        tr_loader = DataLoader(TensorDataset(d1_all[tr_idx], d2_all[tr_idx], c_all[tr_idx], y_all[tr_idx]), batch_size=512, shuffle=True)
        va_loader = DataLoader(TensorDataset(d1_all[va_idx], d2_all[va_idx], c_all[va_idx], y_all[va_idx]), batch_size=1024, shuffle=False)

        model = FastTriModalSynergyNet(hidden_dim=128, dropout=0.3, mode=mode).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
        crit = nn.HuberLoss(delta=10.0)

        best_mse = float("inf")
        best_res = None

        for _ in range(epochs):
            model.train()
            for d1, d2, c, y in tr_loader:
                d1, d2, c, y = d1.to(device), d2.to(device), c.to(device), y.to(device)
                opt.zero_grad()
                pred, _ = model(d1, d2, c, tables)
                loss = crit(pred, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            res, _ = fast_evaluate(model, va_loader)
            if res["MSE"] < best_mse:
                best_mse = res["MSE"]
                best_res = res

        fold_rows.append(best_res)

    fdf = pd.DataFrame(fold_rows)
    row = {"Split": split_type, "Mode": mode}
    for m in ["MSE", "RMSE", "R2", "Pearson", "Spearman", "AUC"]:
        row[f"{m}_mean"] = round(fdf[m].mean(), 4)
        row[f"{m}_std"] = round(fdf[m].std(), 4)
    print(f"[{split_type.upper()} | {mode.upper()}] -> RMSE: {row['RMSE_mean']:.2f} ± {row['RMSE_std']:.2f} | "
          f"Pearson: {row['Pearson_mean']:.3f} | Spearman: {row['Spearman_mean']:.3f} | AUC: {row['AUC_mean']:.3f}")
    return row


if __name__ == "__main__":
    drugcomb_csv = r"data\processed\DrugComb_LINCS_PRISM.csv"
    cold_results = []
    for split in ["cold_pair", "cold_cell", "cold_drug"]:
        for mode in ["drs", "trimodal"]:
            cold_results.append(run_cold_split(drugcomb_csv, split_type=split, mode=mode, epochs=35))

    out_path = "results/cold_split_summary.csv"
    pd.DataFrame(cold_results).to_csv(out_path, index=False)
    print(f"\n[SAVED] {out_path}")
