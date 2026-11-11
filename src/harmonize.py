import glob
import os
import numpy as np
import pandas as pd

INSDN_GLOB = "data/insdn/InSDN_DatasetCSV/*.csv"
AHUJA_FILE = "data/ahuja/SDN Dataset/dataset_sdn.csv"
OUT_DIR = "data/processed"
PROTO = {"ICMP": 1, "TCP": 6, "UDP": 17}
EPS = 1e-6
FEATURES = ["duration_s", "packets", "bytes", "protocol",
            "pkts_per_s", "bytes_per_s", "bytes_per_pkt"]


def add_derived(df):
    dur = df["duration_s"].clip(lower=EPS)
    df["pkts_per_s"] = df["packets"] / dur
    df["bytes_per_s"] = df["bytes"] / dur
    df["bytes_per_pkt"] = df["bytes"] / df["packets"].clip(lower=1)
    return df


def clean(name, df):
    df = df.replace([np.inf, -np.inf], np.nan)
    print("\n--- " + name + " ---")
    print("missing values in used columns:")
    print(df[FEATURES + ["label"]].isna().sum().to_string())
    before = len(df)
    df = df.dropna(subset=FEATURES + ["label"]).copy()
    print("rows dropped for missing values:", before - len(df))
    df["label"] = df["label"].astype(int)
    print("rows:", len(df))
    print("class counts (0 = benign, 1 = attack):")
    print(df["label"].value_counts().sort_index().to_string())
    uniq = df.drop_duplicates(subset=FEATURES + ["label"])
    print("unique rows on shared features + label:", len(uniq))
    print("unique rows per class:")
    print(uniq["label"].value_counts().sort_index().to_string())
    print("protocol values:", sorted(df["protocol"].unique().tolist()))
    print("median per class:")
    print(df.groupby("label")[FEATURES].median().T.to_string())
    print("max per feature:")
    print(df[FEATURES].max().to_string())
    return df


# InSDN: keep Normal, DoS and DDoS only
frames = []
for f in sorted(glob.glob(INSDN_GLOB)):
    d = pd.read_csv(f, low_memory=False)
    d.columns = [c.strip() for c in d.columns]
    frames.append(d)
ins = pd.concat(frames, ignore_index=True)
ins["Label"] = ins["Label"].str.strip()
print("InSDN labels before filtering:")
print(ins["Label"].value_counts().to_string())
ins = ins[ins["Label"].isin(["Normal", "DoS", "DDoS"])].copy()
ins_out = pd.DataFrame({
    "duration_s": ins["Flow Duration"] / 1e6,
    "packets": ins["Tot Fwd Pkts"] + ins["Tot Bwd Pkts"],
    "bytes": ins["TotLen Fwd Pkts"] + ins["TotLen Bwd Pkts"],
    "protocol": ins["Protocol"],
    "label": (ins["Label"] != "Normal").astype(int),
    "attack_type": ins["Label"],
})
ins_out = clean("InSDN (Normal, DoS, DDoS)", add_derived(ins_out))

# Ahuja
ah = pd.read_csv(AHUJA_FILE, low_memory=False)
ah.columns = [c.strip() for c in ah.columns]
print("\nAhuja missing values per column (all columns):")
print(ah.isna().sum()[ah.isna().sum() > 0].to_string())
ah_out = pd.DataFrame({
    "duration_s": ah["dur"] + ah["dur_nsec"] / 1e9,
    "packets": ah["pktcount"],
    "bytes": ah["bytecount"],
    "protocol": ah["Protocol"].astype(str).str.strip().str.upper().map(PROTO),
    "label": ah["label"],
})
ah_out = clean("Ahuja", add_derived(ah_out))

os.makedirs(OUT_DIR, exist_ok=True)
ins_out.to_csv(OUT_DIR + "/insdn_shared.csv", index=False)
ah_out.to_csv(OUT_DIR + "/ahuja_shared.csv", index=False)
print("\nsaved to", OUT_DIR)
