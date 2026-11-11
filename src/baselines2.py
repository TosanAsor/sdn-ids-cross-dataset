import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, matthews_corrcoef,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

SEEDS = [0, 1, 2, 3, 4]
FEATS = ["duration_s", "packets", "bytes", "pkts_per_s", "bytes_per_s", "bytes_per_pkt"]
COLS = ["f1", "auc", "mcc", "recall", "fpr"]


def load(path):
    df = pd.read_csv(path)[FEATS + ["label"]].drop_duplicates()
    df = df[~df.duplicated(subset=FEATS, keep=False)]
    X = np.log10(df[FEATS].clip(lower=0) + 1e-6)
    return X.values, df["label"].values


def models(seed):
    return {
        "LogReg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed)),
        "RandomForest": RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=seed),
        "XGBoost": XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                                 n_jobs=-1, random_state=seed, eval_metric="logloss"),
    }


def score(y, proba):
    pred = (proba >= 0.5).astype(int)
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="binary", pos_label=1, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"f1": f, "auc": roc_auc_score(y, proba), "mcc": matthews_corrcoef(y, pred),
            "recall": r, "fpr": fp / max(fp + tn, 1)}


data = {"InSDN": load("data/processed/insdn_shared.csv"),
        "Ahuja": load("data/processed/ahuja_shared.csv")}

print("Trivial baselines (always predict attack):")
for n, (X, y) in data.items():
    p = y.mean()
    print("  %s: rows=%d, share of attacks=%.3f, always-attack F1=%.3f, AUC=0.5, MCC=0"
          % (n, len(y), p, 2 * p / (1 + p)))

rows = []
for seed in SEEDS:
    for mname in ["LogReg", "RandomForest", "XGBoost"]:
        for dname, (X, y) in data.items():
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)
            m = models(seed)[mname].fit(Xtr, ytr)
            rows.append(dict(model=mname, setting="within " + dname, seed=seed,
                             **score(yte, m.predict_proba(Xte)[:, 1])))
        for a, b in [("InSDN", "Ahuja"), ("Ahuja", "InSDN")]:
            Xs, _, ys, _ = train_test_split(data[a][0], data[a][1], train_size=0.7,
                                            stratify=data[a][1], random_state=seed)
            m = models(seed)[mname].fit(Xs, ys)
            rows.append(dict(model=mname, setting="%s -> %s" % (a, b), seed=seed,
                             **score(data[b][1], m.predict_proba(data[b][0])[:, 1])))

res = pd.DataFrame(rows)
res.to_csv("results/baselines2_raw.csv", index=False)
out = []
for (s, m), g in res.groupby(["setting", "model"]):
    out.append(dict(setting=s, model=m, **{c: "%.3f (%.3f)" % (g[c].mean(), g[c].std()) for c in COLS}))
summary = pd.DataFrame(out)
summary.to_csv("results/baselines2_summary.csv", index=False)
pd.set_option("display.width", 250)
print("\nmean (std) over 5 seeds, 6 shared features, no protocol:\n")
print(summary.to_string(index=False))
