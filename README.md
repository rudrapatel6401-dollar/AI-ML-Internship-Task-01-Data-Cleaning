# Task 1: Data Cleaning & Preprocessing (Titanic)

AI & ML Internship, Elevate Labs. Cleans the raw Titanic dataset and prepares it for ML.

## Setup
1. Download the Titanic dataset (the link in the task PDF) and save it as `data/Titanic-Dataset.csv`.
2. `pip install -r requirements.txt`
3. `python preprocess.py`

Outputs go to `outputs/`: `titanic_cleaned.csv`, `boxplots_before.png`, `boxplots_after.png`.

## What the script does
| Step | Action | Why |
|---|---|---|
| 1. Explore | shape, dtypes, null counts, summary stats | find what needs fixing |
| 2. Missing values | drop `Cabin` (~77% null); `Age` -> median; `Embarked` -> mode | too sparse to impute / median is robust to skew / only 2 gaps |
| 2b. Drop IDs | `PassengerId`, `Name`, `Ticket` | no predictive signal as raw text/IDs |
| 3. Encoding | `Sex` -> 0/1; `Embarked` -> one-hot (drop first) | binary vs. nominal, no fake order |
| 4. Outliers | boxplots before/after; IQR (1.5x) removal on `Age`, `Fare` | `SibSp`/`Parch` are small counts, so large families are real, not errors |
| 5. Scaling | `StandardScaler` on `Age`, `Fare`, `SibSp`, `Parch` | zero mean, unit variance |

Outliers are removed *before* scaling so extreme values don't skew the scaler's mean and std.
`Survived` (target) and `Pclass` are left unscaled.

## Interview questions

**1. Types of missing data?**
MCAR (missing completely at random, unrelated to anything), MAR (missing depends on other observed columns, e.g. Age missing more for 3rd class), MNAR (missing depends on the missing value itself, e.g. Cabin missing because low-fare passengers had none).

**2. Handling categorical variables?**
Encode them: label/ordinal encoding for binary or ordered categories, one-hot for nominal ones, target/frequency encoding for high-cardinality columns.

**3. Normalization vs. standardization?**
Normalization (min-max) rescales to a fixed range, usually [0, 1]. Standardization subtracts the mean and divides by the std (mean 0, std 1). Min-max is sensitive to outliers; standardization suits algorithms assuming roughly Gaussian features (linear/logistic regression, SVM, PCA).

**4. Detecting outliers?**
Boxplots / IQR rule (outside Q1-1.5 IQR, Q3+1.5 IQR), z-score (|z| > 3), scatter plots, and model-based methods such as Isolation Forest.

**5. Why is preprocessing important?**
Models can't use nulls or strings, scale-sensitive algorithms get dominated by large-valued features, and noise/outliers hurt generalization. "Garbage in, garbage out."

**6. One-hot vs. label encoding?**
Label encoding maps categories to integers (compact, but implies an order that nominal data doesn't have). One-hot creates a 0/1 column per category (no false order, but more columns).

**7. Handling data imbalance?**
Resample (oversample minority, e.g. SMOTE; or undersample majority), use class weights, pick suitable metrics (precision/recall/F1/PR-AUC rather than accuracy), stratified splits, or threshold tuning.

**8. Can preprocessing affect accuracy?**
Yes, significantly: scaling, encoding choices, imputation and outlier handling all change what the model learns. Fit scalers/imputers on the training split only, to avoid data leakage.
