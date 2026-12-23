from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

FEATURES = ["Soil_Type", "Soil_pH", "Nitrogen_Level", "Phosphorus_Level", "Potassium_Level", "Crop_Type"]
NUMERIC = ["Soil_pH", "Nitrogen_Level", "Phosphorus_Level", "Potassium_Level"]
CATEGORICAL = ["Soil_Type", "Crop_Type"]
TARGET = "Recommended_Fertilizer"


def train(dataset_path: Path, model_path: Path) -> dict:
    data = pd.read_csv(dataset_path)
    required = FEATURES + [TARGET]
    missing = set(required) - set(data.columns)
    if missing:
        raise ValueError(f"Fertilizer dataset is missing columns: {', '.join(sorted(missing))}")
    data = data[required].dropna(subset=[TARGET])
    x_train, x_test, y_train, y_test = train_test_split(
        data[FEATURES], data[TARGET], test_size=0.2, random_state=42, stratify=data[TARGET]
    )
    preprocessor = ColumnTransformer([
        ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median"))]), NUMERIC),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]), CATEGORICAL),
    ])
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(n_estimators=350, min_samples_leaf=2, random_state=42, n_jobs=-1)),
    ])
    pipeline.fit(x_train, y_train)
    accuracy = accuracy_score(y_test, pipeline.predict(x_test))
    baselines = data.groupby("Crop_Type")[["Nitrogen_Level", "Phosphorus_Level", "Potassium_Level"]].median().round(1).to_dict("index")
    bundle = {
        "model": pipeline, "accuracy": round(float(accuracy), 4), "baselines": baselines,
        "crops": sorted(data["Crop_Type"].dropna().unique().tolist()),
        "soil_types": sorted(data["Soil_Type"].dropna().unique().tolist()),
        "fertilizers": sorted(data[TARGET].dropna().unique().tolist()),
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)
    return bundle


def predict(bundle: dict, values: dict) -> dict:
    row = pd.DataFrame([{key: values[key] for key in FEATURES}])
    model = bundle["model"]
    probabilities = model.predict_proba(row)[0]
    recommendation = str(model.classes_[probabilities.argmax()])
    baseline = bundle["baselines"].get(values["Crop_Type"], {})
    labels = {"Nitrogen_Level": "Nitrogen", "Phosphorus_Level": "Phosphorus", "Potassium_Level": "Potassium"}
    notes = []
    for key, label in labels.items():
        typical = baseline.get(key)
        if typical is None:
            continue
        difference = float(values[key]) - float(typical)
        if difference < -5:
            notes.append(f"{label} is below the dataset median for {values['Crop_Type']} ({typical}).")
        elif difference > 5:
            notes.append(f"{label} is above the dataset median for {values['Crop_Type']} ({typical}).")
        else:
            notes.append(f"{label} is near the dataset median for {values['Crop_Type']} ({typical}).")
    return {
        "fertilizer": recommendation,
        "confidence": round(float(probabilities.max()) * 100, 1),
        "nutrient_notes": notes,
        "reason": "The recommendation is the model's highest-probability fertilizer category for the submitted soil and crop features.",
        "precautions": "This is decision support only. Confirm with a local soil test and qualified agronomist; follow the product label and local regulations. No application dosage is provided.",
    }
