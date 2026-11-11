import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score

plt.rcParams.update({"font.family": "serif",
                     "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})
OUT = "results/figures"
os.makedirs(OUT, exist_ok=True)
FEATS = ["duration_s", "packets", "bytes", "pkts_per_s", "bytes_per_s", "bytes_per_pkt"]
NAMES = {"duration_s": "Duration", "packets": "Packets", "bytes": "Bytes",
         "pkts_per_s": "Packets/s", "bytes_per_s": "Bytes/s", "bytes_per_pkt": "Bytes/packet"}
SUB = {"all 6": "All 6 features", "counts only": "Counts only", "rates and ratio": "Rates and ratio", "bytes_per_pkt only": "Bytes/packet only", "pkts_per_s only": "Packets/s only"}
SETTINGS = ["within InSDN", "InSDN -> Ahuja", "within Ahuja", "Ahuja -> InSDN"]
LABELS = ["Within\nInSDN", "InSDN to\nAhuja", "Within\nAhuja", "Ahuja to\nInSDN"]
MODELS = ["LogReg", "RandomForest", "XGBoost"]

# Figure 1: MCC within vs cross
raw = pd.read_csv("results/baselines2_raw.csv")
g = raw.groupby(["setting", "model"])["mcc"].agg(["mean", "std"])
x = np.arange(len(SETTINGS))
w = 0.26
fig, ax = plt.subplots(figsize=(6.5, 3.2))
for i, m in enumerate(MODELS):
    ax.bar(x + (i - 1) * w, [g.loc[(s, m), "mean"] for s in SETTINGS], w,
           yerr=[g.loc[(s, m), "std"] for s in SETTINGS], capsize=2, label=m)
ax.axhline(0, color="black", lw=0.8)
ax.set_xticks(x)
ax.set_xticklabels(LABELS)
ax.set_ylabel("MCC (mean and std over 5 seeds)")
ax.set_ylim(-0.25, 1.05)
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.15))
fig.savefig(OUT + "/fig1_mcc_within_vs_cross.png")
plt.close(fig)


def load(path):
    df = pd.read_csv(path)[FEATS + ["label"]].drop_duplicates()
    return df[~df.duplicated(subset=FEATS, keep=False)]


I = load("data/processed/insdn_shared.csv")
A = load("data/processed/ahuja_shared.csv")

# Figure 2: single-feature AUC
ai = [roc_auc_score(I["label"], I[f]) for f in FEATS]
aa = [roc_auc_score(A["label"], A[f]) for f in FEATS]
y = np.arange(len(FEATS))
fig, ax = plt.subplots(figsize=(6.5, 3.2))
ax.barh(y - 0.2, ai, 0.4, label="InSDN")
ax.barh(y + 0.2, aa, 0.4, label="Ahuja")
ax.axvline(0.5, color="black", lw=0.8, ls="--")
ax.set_yticks(y)
ax.set_yticklabels([NAMES[f] for f in FEATS])
ax.invert_yaxis()
ax.set_xlim(0.3, 0.9)
ax.set_xlabel("Single-feature AUC (above 0.5: attacks have higher values)")
ax.legend(frameon=False, loc="lower right")
fig.savefig(OUT + "/fig2_single_feature_auc.png")
plt.close(fig)

# Figure 3: KS shift between datasets
kb = [ks_2samp(I[I.label == 0][f], A[A.label == 0][f]).statistic for f in FEATS]
ka = [ks_2samp(I[I.label == 1][f], A[A.label == 1][f]).statistic for f in FEATS]
x = np.arange(len(FEATS))
fig, ax = plt.subplots(figsize=(6.5, 3.0))
ax.bar(x - 0.2, kb, 0.4, label="Benign vs benign")
ax.bar(x + 0.2, ka, 0.4, label="Attack vs attack")
ax.set_xticks(x)
ax.set_xticklabels([NAMES[f] for f in FEATS], rotation=20, ha="right")
ax.set_ylim(0, 1.05)
ax.set_ylabel("KS statistic, InSDN vs Ahuja")
ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.12))
fig.savefig(OUT + "/fig3_ks_shift.png")
plt.close(fig)

# Figure 4: MCC heatmap for feature subsets
sh = pd.read_csv("results/shift_raw.csv")
subsets = list(dict.fromkeys(sh["subset"]))
piv = sh.groupby(["subset", "model", "setting"])["mcc"].mean().unstack("setting")[SETTINGS]
rows = [(s, m) for s in subsets for m in ["RandomForest", "XGBoost"]]
piv = piv.loc[rows]
fig, ax = plt.subplots(figsize=(6.5, 5.0))
im = ax.imshow(piv.values, cmap="RdBu", vmin=-1, vmax=1, aspect="auto")
for i in range(piv.shape[0]):
    for j in range(piv.shape[1]):
        v = piv.values[i, j]
        ax.text(j, i, "%.2f" % (0.0 if abs(v) < 0.005 else v), ha="center", va="center", fontsize=8,
                color="white" if abs(v) > 0.6 else "black")
ax.set_xticks(range(len(SETTINGS)))
ax.set_xticklabels(LABELS)
ax.set_yticks(range(len(rows)))
ax.set_yticklabels(["%s, %s" % (SUB[s], m) for s, m in rows])
ax.spines[:].set_visible(False)
fig.colorbar(im, ax=ax, label="MCC (mean over 5 seeds)")
fig.savefig(OUT + "/fig4_subset_mcc_heatmap.png")
plt.close(fig)

print("saved:", sorted(os.listdir(OUT)))
