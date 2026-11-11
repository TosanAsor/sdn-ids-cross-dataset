import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, matthews_corrcoef, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

SEEDS = [0, 1, 2, 3, 4]
FEATS = ["duration_s", "packets", "bytes", "pkts_per_s", "bytes_per_s", "bytes_per_pkt"]
SUBSETS = {
    "all 6": FEATS,
    "counts only": ["duration_s", "packets", "bytes"],
    "rates and ratio": ["pkts_per_s", "bytes_per_s", "bytes_per_pkt"],
    "bytes_per_pkt only": ["bytes_per_pkt"],
    "pkts_per_s only": ["pkts_per_s"],
}


def load(path):
    df = pd.read_csv(path)[FEATS + ["label"]].drop_duplicates()
    df = df[~df.duplicated(subset=FEATS, keep=False)].copy()
    df[FEATS] = np.log10(df[FEATS].clip(lower=0) + 1e-6)
    return df.reset_index(drop=True)


data = {"InSDN": load("data/processed/insdn_shared.csv"),
        "Ahuja": load("data/processed/ahuja_shared.csv")}
I, A = data["InSDN"], data["Ahuja"]

print("=== 1. Single-feature AUC for attack vs benign (0.5 = no separation; below 0.5 = attacks have LOWER values)")
rows = []
for f in FEATS:
    ai, aa = roc_auc_score(I["label"], I[f]), roc_auc_score(A["label"], A[f])
    rows.append({"feature": f, "AUC InSDN": round(ai, 3), "AUC Ahuja": round(aa, 3),
                 "same direction": bool((ai - 0.5) * (aa - 0.5) > 0)})
print(pd.DataFrame(rows).to_string(index=False))

print("\n=== 2. KS statistic between InSDN and Ahuja (0 = same distribution, 1 = no overlap)")
rows = []
for f in FEATS:
    rows.append({"feature": f,
                 "benign vs benign": round(ks_2samp(I[I.label == 0][f], A[A.label == 0][f]).statistic, 3),
                 "attack vs attack": round(ks_2samp(I[I.label == 1][f], A[A.label == 1][f]).statistic, 3)})
print(pd.DataFrame(rows).to_string(index=False))


def make(name, seed):
    if name == "RandomForest":
        return RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=seed)
    return XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                         n_jobs=-1, random_state=seed, eval_metric="logloss")


def score(y, proba):
    pred = (proba >= 0.5).astype(int)
    return {"f1": f1_score(y, pred, zero_division=0), "auc": roc_auc_score(y, proba),
            "mcc": matthews_corrcoef(y, pred)}


rows = []
for sname, feats in SUBSETS.items():
    for mname in ["RandomForest", "XGBoost"]:
        for seed in SEEDS:
            for d, df in data.items():
                Xtr, Xte, ytr, yte = train_test_split(df[feats].values, df["label"].values, test_size=0.3,
                                                      stratify=df["label"].values, random_state=seed)
                m = make(mname, seed).fit(Xtr, ytr)
                rows.append(dict(subset=sname, model=mname, setting="within " + d, seed=seed,
                                 **score(yte, m.predict_proba(Xte)[:, 1])))
            for a, b in [("InSDN", "Ahuja"), ("Ahuja", "InSDN")]:
                Xs, _, ys, _ = train_test_split(data[a][feats].values, data[a]["label"].values, train_size=0.7,
                                                stratify=data[a]["label"].values, random_state=seed)
                m = make(mname, seed).fit(Xs, ys)
                rows.append(dict(subset=sname, model=mname, setting="%s -> %s" % (a, b), seed=seed,
                                 **score(data[b]["label"].values, m.predict_proba(data[b][feats].values)[:, 1])))
res = pd.DataFrame(rows)
res.to_csv("results/shift_raw.csv", index=False)
out = []
for (s, m, st), g in res.groupby(["subset", "model", "setting"], sort=False):
    out.append(dict(subset=s, model=m, setting=st,
                    **{c: "%.3f (%.3f)" % (g[c].mean(), g[c].std()) for c in ["auc", "mcc", "f1"]}))
summary = pd.DataFrame(out)
summary.to_csv("results/shift_summary.csv", index=False)
pd.set_option("display.width", 250)
print("\n=== 3. Feature subsets, mean (std) over 5 seeds\n")
print(summary.to_string(index=False))
