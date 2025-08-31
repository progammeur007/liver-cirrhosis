# train_stage_classifier.py
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# -----------------------------
# 1) Load data
# -----------------------------
# Put your CSV file next to this script, or set a full path here
DATA_PATH = "liver_cirrhosis.csv"
df = pd.read_csv(DATA_PATH)

# -----------------------------
# 2) Basic cleaning & target
# -----------------------------
# Keep only stages 1/2/3 if dataset contains others (rare)
df = df[df["Stage"].isin([1, 2, 3])].copy()

# Drop high-leakage survival columns for a fair staging classifier
LEAKY_COLS = ["N_Days", "Status"]
for c in LEAKY_COLS:
    if c in df.columns:
        df.drop(columns=c, inplace=True)

target = "Stage"

# Feature list (present in your description)
# Adjust names if your CSV uses slightly different casing/spelling
num_features = [
    "Age", "Bilirubin", "Cholesterol", "Albumin", "Copper",
    "Alk_Phos", "SGOT", "Tryglicerides", "Platelets", "Prothrombin"
]
cat_onehot = ["Drug", "Sex", "Ascites", "Hepatomegaly", "Spiders"]
cat_ordinal = ["Edema"]  # ordered: N < S < Y

# Ensure all requested columns exist
missing = [c for c in num_features + cat_onehot + cat_ordinal + [target] if c not in df.columns]
if missing:
    raise ValueError(f"Missing expected columns in CSV: {missing}")

X = df[num_features + cat_onehot + cat_ordinal].copy()
y = df[target].astype(int)

# -----------------------------
# 3) Train/Val split (stratified)
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# -----------------------------
# 4) Preprocessing pipelines
# -----------------------------
numeric_transform = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    # Scaling helps LR (trees don’t need it, but leaving here is fine)
    ("scaler", StandardScaler())
])

# Edema is ordered: N (no edema) < S (edema present/resolved by diuretics) < Y (edema despite diuretics)
edema_encoder = OrdinalEncoder(categories=[["N", "S", "Y"]], handle_unknown="use_encoded_value", unknown_value=np.nan)
edema_transform = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("ordinal", edema_encoder)
])

cat_transform = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])

preprocess = ColumnTransformer(
    transformers=[
        ("num", numeric_transform, num_features),
        ("edema", edema_transform, cat_ordinal),
        ("cat", cat_transform, cat_onehot),
    ],
    remainder="drop"
)

# -----------------------------
# 5) Models
# -----------------------------
# A) Linear baseline
lr_clf = Pipeline(steps=[
    ("prep", preprocess),
    ("clf", LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        n_jobs=None  # LR doesn't use n_jobs
    ))
])

# B) Strong tree baseline
rf_clf = Pipeline(steps=[
    ("prep", preprocess),
    ("clf", RandomForestClassifier(
        n_estimators=500,
        max_depth=None,
        min_samples_split=4,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])

# -----------------------------
# 6) Cross-validation (quick)
# -----------------------------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

def evaluate_cv(model, name):
    acc = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1)
    f1m = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=-1)
    print(f"[CV] {name}  Acc: {acc.mean():.3f} ± {acc.std():.3f} | Macro-F1: {f1m.mean():.3f} ± {f1m.std():.3f}")

print("Cross-validation results:")
evaluate_cv(lr_clf, "LogReg")
evaluate_cv(rf_clf, "RandomForest")

# -----------------------------
# 7) Fit best model & evaluate
# -----------------------------
best_model = rf_clf  # pick RF by default; swap to lr_clf if needed
best_model.fit(X_train, y_train)

y_pred = best_model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
f1m = f1_score(y_test, y_pred, average="macro")

print("\nTest Results:")
print(f"Accuracy:  {acc:.3f}")
print(f"Macro F1:  {f1m:.3f}\n")
print("Classification Report:")
print(classification_report(y_test, y_pred, digits=3))

print("Confusion Matrix (rows=true, cols=pred):")
print(confusion_matrix(y_test, y_pred))

# -----------------------------
# 8) Save artifacts
# -----------------------------
OUT_DIR = "artifacts"
os.makedirs(OUT_DIR, exist_ok=True)
joblib.dump(best_model, os.path.join(OUT_DIR, "pbc_stage_model.joblib"))
print(f"\nSaved trained model to {os.path.join(OUT_DIR, 'pbc_stage_model.joblib')}")

# Optional: save feature names after preprocessing for interpretability
# (ColumnTransformer doesn’t expose final names cleanly; here’s a quick export)
with open(os.path.join(OUT_DIR, "feature_info.txt"), "w") as f:
    f.write("Numerical features:\n")
    f.write("\n".join(num_features) + "\n\n")
    f.write("Ordinal categorical (Edema): N<S<Y\n\n")
    f.write("One-hot categorical:\n")
    f.write("\n".join(cat_onehot) + "\n")
    
    import matplotlib.pyplot as plt
import seaborn as sns


# ---------------- Confusion Matrix ----------------
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=[1,2,3], yticklabels=[1,2,3])
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix")
plt.show()
