import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

SEEDS = [0, 1, 2, 3, 4]
NUMERIC = ["duration_s", "packets", "bytes", "pkts_per_s", "bytes_per_s", "bytes_per_pkt"]
FEATURE_SETS = {
    "main (6 features, no protocol)": NUMERIC,
    "with protocol (7 features)": NUMERIC + ["protocol"],
}


def load(path, feats):
    df = pd.read_csv(path)[feats + ["label"]].drop_duplicates()
    amb = df.duplicated(subset=feats, keep=False)
    print("   %s: %d unique rows, %d contradictory rows removed" % (path, len(df), int(amb.sum())))
    df = df[~amb]
    X = df[feats].copy()
    for c in NUMERIC:
        X[c] = np.log10(X[c].clip(lower=0) + 1e-6)
    return X.values, df["label"].values


def models(seed):
    return {
        "LogReg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed)),
        "RandomForest": RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=seed),
        "XGBoost": XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                                 n_jobs=-1, random_state=seed, eval_metric="logloss"),
    }


def metrics(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="binary",
                                                 pos_label=1, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {"precision": p, "recall": r, "f1": f, "fpr": fp / max(fp + tn, 1)}


rows = []
for fs_name, feats in FEATURE_SETS.items():
    print("\n=== feature set:", fs_name)
    Xi, yi = load("data/processed/insdn_shared.csv", feats)
    Xa, ya = load("data/processed/ahuja_shared.csv", feats)
    data = {"InSDN": (Xi, yi), "Ahuja": (Xa, ya)}
    for seed in SEEDS:
        for mname in ["LogReg", "RandomForest", "XGBoost"]:
            for dname, (X, y) in data.items():
                Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)
                m = models(seed)[mname].fit(Xtr, ytr)
                rows.append(dict(features=fs_name, model=mname, setting="within " + dname,
                                 seed=seed, **metrics(yte, m.predict(Xte))))
            for a, b in [("InSDN", "Ahuja"), ("Ahuja", "InSDN")]:
                m = models(seed)[mname].fit(*data[a])
                rows.append(dict(features=fs_name, model=mname, setting="%s -> %s" % (a, b),
                                 seed=seed, **metrics(data[b][1], m.predict(data[b][0]))))
    print("   done")

res = pd.DataFrame(rows)
res.to_csv("results/baselines_raw.csv", index=False)
summary = res.groupby(["features", "model", "setting"])[["precision", "recall", "f1", "fpr"]].agg(["mean", "std"]).round(3)
summary.to_csv("results/baselines_summary.csv")
pd.set_option("display.width", 250)
print("\n", summary.to_string())
