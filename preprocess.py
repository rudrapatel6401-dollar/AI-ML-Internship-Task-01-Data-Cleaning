"""Task 1: Data Cleaning & Preprocessing (Titanic dataset).

Usage:  python preprocess.py [path_to_csv]
Default input: data/Titanic-Dataset.csv
Outputs (written to ./outputs): titanic_cleaned.csv, boxplots_before.png, boxplots_after.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import StandardScaler

CSV = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/Titanic-Dataset.csv")
OUT = Path("outputs")
OUT.mkdir(exist_ok=True)

# ---- 1. Import & explore ---------------------------------------------------
df = pd.read_csv(CSV)
print("Shape:", df.shape)
print("\nData types:\n", df.dtypes)
print("\nMissing values:\n", df.isnull().sum())
print("\nMissing %:\n", (df.isnull().mean() * 100).round(1))
print("\nSummary:\n", df.describe(include="all").T)

# ---- 2. Missing values -----------------------------------------------------
# Cabin is mostly missing (~77%) -> drop. Age is skewed -> median.
# Embarked has only a couple of gaps -> mode.
df = df.drop(columns=["Cabin"])
df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
# Identifier / free-text columns carry no usable signal for a basic model
df = df.drop(columns=["PassengerId", "Name", "Ticket"])
assert df.isnull().sum().sum() == 0

# ---- 3. Encode categoricals ------------------------------------------------
df["Sex"] = df["Sex"].map({"male": 0, "female": 1})  # binary -> label encoding
df = pd.get_dummies(df, columns=["Embarked"], drop_first=True, dtype=int)  # nominal -> one-hot

# ---- 4. Outliers (IQR rule) ------------------------------------------------
# Done before scaling so the scaler's mean/std aren't distorted by extreme values.
num_cols = ["Age", "Fare", "SibSp", "Parch"]


def boxplots(data, title, fname):
    fig, axes = plt.subplots(1, len(num_cols), figsize=(14, 4))
    for ax, c in zip(axes, num_cols):
        sns.boxplot(y=data[c], ax=ax)
        ax.set_title(c)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(OUT / fname, dpi=120)
    plt.close(fig)


boxplots(df, "Before outlier removal", "boxplots_before.png")

# Only Age and Fare are treated as continuous. SibSp/Parch are small counts,
# so IQR would wrongly flag legitimate large families.
before = len(df)
for c in ["Age", "Fare"]:
    q1, q3 = df[c].quantile([0.25, 0.75])
    iqr = q3 - q1
    df = df[df[c].between(q1 - 1.5 * iqr, q3 + 1.5 * iqr)]
print(f"\nOutlier removal: {before} -> {len(df)} rows ({before - len(df)} removed)")
boxplots(df, "After outlier removal", "boxplots_after.png")

# ---- 5. Standardize numeric features ---------------------------------------
df[num_cols] = StandardScaler().fit_transform(df[num_cols])
print("\nScaled means (~0):\n", df[num_cols].mean().round(3))
print("Scaled stds (~1):\n", df[num_cols].std().round(3))

df.to_csv(OUT / "titanic_cleaned.csv", index=False)
print("\nSaved", OUT / "titanic_cleaned.csv", df.shape)
