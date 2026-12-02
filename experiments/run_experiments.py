import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, r2_score, roc_auc_score
from scipy.stats import pearsonr, spearmanr
from models.trimodal_net import FastTriModalSynergyNet

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Training on device:", device)

os.makedirs("results", exist_ok=True)
store = torch.load(r"data\processed\trimodal_store.pt", weights_only=True)

# Build contiguous lookup tables once (86 drugs, 168 cells)
drug_list = sorted(store["struct_tokens"].keys())
cell_list = sorted(store["cell"].keys())
drug2idx = {d: i for i, d in enumerate(drug_list)}
cell2idx = {c: i for i, c in enumerate(cell_list)}

tables = {
    "struct_tokens": torch.stack([store["struct_tokens"][d] for d in drug_list]).to(device),
    "struct_mask":   torch.stack([store["struct_mask"][d] for d in drug_list]).to(device),
    "ds_expr":       torch.stack([store["ds_expr"][d] for d in drug_list]).to(device),
    "ds_mask":       torch.stack([store["ds_mask"][d] for d in drug_list]).to(device),
    "drs_expr":      torch.stack([store["drs_expr"][d] for d in drug_list]).to(device),
    "drs_mask":      torch.stack([store["drs_mask"][d] for d in drug_list]).to(device),
    "cell":          torch.stack([store["cell"][c] for c in cell_list]).to(device),
}


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    pr = float(pearsonr(y_true, y_pred)[0])
    sr = float(spearmanr(y_true, y_pred)[0])
    y_bin = (y_true > 10.0).astype(int)
    auc = roc_auc_score(y_bin, y_pred) if len(np.unique(y_bin)) > 1 else 0.0
    return {"MSE": mse, "RMSE": rmse, "R2": r2, "Pearson": pr, "Spearman": sr, "AUC": auc}



@torch.no_grad()
def fast_evaluate(model, loader):
    model.eval()
    preds, targets, weights_list = [], [], []
    for d1, d2, c, y in loader:
        d1, d2, c = d1.to(device), d2.to(device), c.to(device)
        out, w = model(d1, d2, c, tables)
        preds.append(out.cpu().numpy())
        targets.append(y.numpy())
        weights_list.append(w.cpu().numpy())
    y_pred = np.concatenate(preds)
    y_true = np.concatenate(targets)
    avg_w = np.concatenate(weights_list).mean(axis=0)
    return compute_metrics(y_true, y_pred), avg_w


def evaluate_config(csv_path: str, mode: str = "trimodal", max_epochs: int = 40, batch_size: int = 512, patience: int = 7):
    t0 = time.time()
    df = pd.read_csv(csv_path)
    ds_name = os.path.basename(csv_path).replace(".csv", "")
    print(f"\n>>> Running [{mode.upper()}] on {ds_name} ({len(df):,} rows)")

    d1_all = torch.tensor([drug2idx[d] for d in df["drugname1"]], dtype=torch.long)
    d2_all = torch.tensor([drug2idx[d] for d in df["drugname2"]], dtype=torch.long)
    c_all = torch.tensor([cell2idx[c] for c in df["cellline"]], dtype=torch.long)
    y_all = torch.tensor(df["score"].values, dtype=torch.float32)

    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    fold_rows = []

    for fold, (tr_idx, va_idx) in enumerate(kf.split(df), start=1):
        tr_ds = TensorDataset(d1_all[tr_idx], d2_all[tr_idx], c_all[tr_idx], y_all[tr_idx])
        va_ds = TensorDataset(d1_all[va_idx], d2_all[va_idx], c_all[va_idx], y_all[va_idx])

        tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)
        va_loader = DataLoader(va_ds, batch_size=batch_size * 2, shuffle=False)

        model = FastTriModalSynergyNet(hidden_dim=128, dropout=0.25, mode=mode).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3)
        crit = nn.HuberLoss(delta=10.0)

        best_mse = float("inf")
        best_res, best_w = None, None
        no_improve = 0

        for ep in range(1, max_epochs + 1):
            model.train()
            for d1, d2, c, y in tr_loader:
                d1, d2, c, y = d1.to(device), d2.to(device), c.to(device), y.to(device)
                opt.zero_grad()
                pred, _ = model(d1, d2, c, tables)
                loss = crit(pred, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            res, w = fast_evaluate(model, va_loader)
            sched.step(res["MSE"])

            if res["MSE"] < best_mse - 1e-3:
                best_mse = res["MSE"]
                best_res, best_w = res, w
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

        best_res["w_struct"], best_res["w_ds"], best_res["w_drs"] = best_w
        fold_rows.append(best_res)
        print(f"  Fold {fold} (ep {ep:02d}) | MSE={best_res['MSE']:.2f} | R2={best_res['R2']:.3f} | "
              f"Pearson={best_res['Pearson']:.3f} | Spearman={best_res['Spearman']:.3f} | AUC={best_res['AUC']:.3f}")

    fdf = pd.DataFrame(fold_rows)
    summary = {"Dataset": ds_name, "Mode": mode}
    for m in ["MSE", "RMSE", "R2", "Pearson", "Spearman", "AUC", "w_struct", "w_ds", "w_drs"]:
        mean_val = fdf[m].mean()
        std_val = fdf[m].std()
        ci95 = 1.96 * std_val / np.sqrt(5)
        summary[f"{m}_mean"] = round(mean_val, 4)
        summary[f"{m}_std"] = round(std_val, 4)
        summary[f"{m}_ci95"] = round(ci95, 4)
    print(f"--> Finished [{mode.upper()}] on {ds_name} in {time.time() - t0:.1f}s")
    return summary


if __name__ == "__main__":
    out_csv = "results/benchmark_summary.csv"
    all_results = pd.read_csv(out_csv).to_dict("records") if os.path.exists(out_csv) else []
    done = {(r["Dataset"], r["Mode"]) for r in all_results}

    tasks = [
        (r"data\processed\DrugComb_LINCS_PRISM.csv", "struct", 40, 512),
        (r"data\processed\DrugComb_LINCS_PRISM.csv", "ds", 40, 512),
        (r"data\processed\DrugComb_LINCS_PRISM.csv", "drs", 40, 512),
        (r"data\processed\DrugComb_LINCS_PRISM.csv", "trimodal", 40, 512),
        (r"data\processed\AlmanacLINCS_PRISM.csv", "trimodal", 40, 512),
        (r"data\processed\DrugCombDBLINCS_PRISM.csv", "trimodal", 40, 512),
        (r"data\processed\OneilLINCS_PRISM.csv", "trimodal", 50, 128),
        (r"data\processed\OncologyScreenLINCS_PRISM.csv", "trimodal", 50, 128),
    ]

    for path, mode, ep, bs in tasks:
        ds_name = os.path.basename(path).replace(".csv", "")
        if (ds_name, mode) in done:
            print(f"[SKIP] Already completed: {ds_name} ({mode})")
            continue
        all_results.append(evaluate_config(path, mode=mode, max_epochs=ep, batch_size=bs))
        pd.DataFrame(all_results).to_csv(out_csv, index=False)

    print("\n=== ALL EXPERIMENTS COMPLETE! SAVED TO results/benchmark_summary.csv ===")
