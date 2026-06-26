"""
PlaceIQ - ML Model Training Script
Trains a Gradient Boosting Classifier on placement data.
Run once before starting the Flask app: python train_model.py
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os

# ── Paths ──────────────────────────────────────────────────────────────────────
DATA_PATH    = os.path.join(os.path.dirname(__file__), "data", "placement_data_enhanced.csv")
COMPANY_PATH = os.path.join(os.path.dirname(__file__), "data", "Company_skills.csv")
MODEL_DIR    = os.path.join(os.path.dirname(__file__), "models")
os.makedirs(MODEL_DIR, exist_ok=True)

# ── Load & clean ───────────────────────────────────────────────────────────────
df = pd.read_csv(DATA_PATH)

# Normalise company names (strip spaces, title-case)
df["COMPANY"] = df["COMPANY"].str.strip().str.title()

# Drop rows with missing target
df.dropna(subset=["COMPANY"], inplace=True)

# Keep only companies with >= 2 samples for stratified split
company_counts = df["COMPANY"].value_counts()
valid_companies = company_counts[company_counts >= 2].index
df = df[df["COMPANY"].isin(valid_companies)].copy()
print(f"Training on {len(df)} records across {df['COMPANY'].nunique()} companies")

# Feature columns
FEATURES = ["CGPA", "Coding_Score", "Communication_Score",
            "Internships", "Projects", "Certifications"]

X = df[FEATURES].copy()
y_raw = df["COMPANY"]

# Encode company labels
le = LabelEncoder()
y = le.fit_transform(y_raw)

# Scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ── Train / test split ─────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# ── Train GBC ──────────────────────────────────────────────────────────────────
gbc = GradientBoostingClassifier(
    n_estimators=200, learning_rate=0.1,
    max_depth=4, random_state=42
)
gbc.fit(X_train, y_train)

# ── Evaluate ───────────────────────────────────────────────────────────────────
y_pred = gbc.predict(X_test)
acc = accuracy_score(y_test, y_pred)
cv_scores = cross_val_score(gbc, X_scaled, y, cv=5, scoring="accuracy")
print(f"Test Accuracy : {acc:.4f}")
print(f"CV Accuracy   : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
print("\nClassification Report:")
present_labels = np.unique(np.concatenate([y_test, y_pred]))
present_names = le.classes_[present_labels]
print(
    classification_report(
        y_test,
        y_pred,
        labels=present_labels,
        target_names=present_names
    )
)

# ── Save artefacts ─────────────────────────────────────────────────────────────
joblib.dump(gbc,    os.path.join(MODEL_DIR, "placement_model.pkl"))
joblib.dump(le,     os.path.join(MODEL_DIR, "label_encoder.pkl"))
joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
print("\nModel artefacts saved to ./models/")

# ── Feature-importance summary (for analytics endpoint) ───────────────────────
fi = pd.Series(gbc.feature_importances_, index=FEATURES).sort_values(ascending=False)
fi.to_json(os.path.join(MODEL_DIR, "feature_importance.json"))
print("Feature importances saved.")

# ── Company stats summary ──────────────────────────────────────────────────────
company_stats = df.groupby("COMPANY")[FEATURES + ["PACKAGE(CTC)"]].mean().round(2)
company_stats.to_json(os.path.join(MODEL_DIR, "company_stats.json"))
print("Company stats saved.")
