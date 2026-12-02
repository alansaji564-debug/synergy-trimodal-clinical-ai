import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv("results/benchmark_summary.csv")

# --- Figure 1: DrugComb Ablation (MSE with 95% CI) ---
abl = df[df["Dataset"] == "DrugComb_LINCS_PRISM"].copy()
labels = ["Structure\nOnly", "Drug Sig\n(DS)", "Resistance Sig\n(DRS)", "Tri-Modal\nFusion (Ours)"]
colors = ["#6c757d", "#4a90e2", "#f5a623", "#2ecc71"]

fig, ax = plt.subplots(figsize=(7, 4.5), dpi=300)
bars = ax.bar(labels, abl["MSE_mean"], yerr=abl["MSE_ci95"], capsize=6, color=colors, edgecolor="black", width=0.55)
ax.set_ylim(115, 136)
ax.set_ylabel("Validation MSE (Lower is Better)", fontsize=11, fontweight="bold")
ax.set_title("Ablation Study on DrugComb (5-Fold CV ± 95% CI)", fontsize=12, fontweight="bold")
ax.grid(axis="y", linestyle="--", alpha=0.4)

for bar, val in zip(bars, abl["MSE_mean"]):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 1.8, f"{val:.2f}", ha="center", fontweight="bold", fontsize=10)

plt.tight_layout()
plt.savefig("results/fig1_ablation_mse.png")
plt.close()

# --- Figure 2: Learned Gate Attention Weights Across All 5 Datasets ---
tri = df[df["Mode"] == "trimodal"].copy()
ds_names = [d.replace("LINCS_PRISM", "").replace("_", "") for d in tri["Dataset"]]

x = np.arange(len(ds_names))
fig, ax = plt.subplots(figsize=(8, 4.5), dpi=300)
ax.bar(x, tri["w_struct_mean"], label="Chemical Structure", color="#6c757d")
ax.bar(x, tri["w_ds_mean"], bottom=tri["w_struct_mean"], label="Drug Signature (DS)", color="#4a90e2")
ax.bar(
    x, tri["w_drs_mean"],
    bottom=tri["w_struct_mean"] + tri["w_ds_mean"],
    label="Drug Resistance Signature (DRS)", color="#2ecc71"
)

ax.set_xticks(x)
ax.set_xticklabels(ds_names, fontsize=10, fontweight="bold")
ax.set_ylabel("Mean Attention Gate Weight", fontsize=11, fontweight="bold")
ax.set_title("Adaptive Modality Importance Across Benchmark Datasets", fontsize=12, fontweight="bold")
ax.set_ylim(0, 1.08)
ax.legend(loc="upper right", frameon=True)
plt.tight_layout()
plt.savefig("results/fig2_gate_weights.png")
plt.close()

print("Saved results/fig1_ablation_mse.png and results/fig2_gate_weights.png!")
