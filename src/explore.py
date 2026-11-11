import glob
import numpy as np
import pandas as pd

INSDN_FILES = sorted(glob.glob("data/insdn/InSDN_DatasetCSV/*.csv"))
AHUJA_FILE = "data/ahuja/SDN Dataset/dataset_sdn.csv"


def find_label(df):
    for c in df.columns:
        if c.strip().lower() == "label":
            return c
    return None


def describe(name, df):
    print("=" * 70)
    print(name)
    print("shape:", df.shape)
    print("columns:", list(df.columns))
    label = find_label(df)
    print("label column:", label)
    if label is not None:
        print("class counts:")
        print(df[label].value_counts(dropna=False).to_string())
    num = df.select_dtypes(include=[np.number])
    print("numeric columns:", num.shape[1], "of", df.shape[1])
    print("missing values:", int(df.isna().sum().sum()))
    print("infinite values:", int(np.isinf(num).sum().sum()))
    print("duplicate rows:", int(df.duplicated().sum()))
    print("non-numeric columns:", list(df.select_dtypes(exclude=[np.number]).columns))


for f in INSDN_FILES:
    df = pd.read_csv(f, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    describe("InSDN: " + f.split("/")[-1], df)

df = pd.read_csv(AHUJA_FILE, low_memory=False)
df.columns = [c.strip() for c in df.columns]
describe("Ahuja: dataset_sdn.csv", df)
print("=" * 70)
print("first 3 rows of the Ahuja dataset:")
print(df.head(3).to_string())
