import pandas as pd

FEATURES = ["duration_s", "packets", "bytes", "protocol",
            "pkts_per_s", "bytes_per_s", "bytes_per_pkt"]
CORE = ["duration_s", "packets", "bytes", "bytes_per_pkt", "pkts_per_s"]

for name, path in [("InSDN", "data/processed/insdn_shared.csv"),
                   ("Ahuja", "data/processed/ahuja_shared.csv")]:
    df = pd.read_csv(path)
    print("=" * 70)
    print(name, "rows:", len(df))
    print("\nprotocol by label (0 = benign, 1 = attack):")
    print(pd.crosstab(df["protocol"], df["label"]).to_string())
    print("\nshare of rows with zero bytes, by label:")
    print((df["bytes"] == 0).groupby(df["label"]).mean().round(3).to_string())
    if "attack_type" in df.columns:
        print("\nprotocol by original InSDN class:")
        print(pd.crosstab(df["protocol"], df["attack_type"]).to_string())
        print("\nshare of rows with zero bytes, by original class:")
        print((df["bytes"] == 0).groupby(df["attack_type"]).mean().round(3).to_string())
    df["n_labels"] = df.groupby(FEATURES)["label"].transform("nunique")
    print("\nrows whose exact feature values appear with both labels:",
          int((df["n_labels"] > 1).sum()))
    print("\nquantiles (5%, 50%, 95%) per label:")
    print(df.groupby("label")[CORE].quantile([0.05, 0.5, 0.95]).to_string())
