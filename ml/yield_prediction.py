from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

FEATURES = ["state", "district", "crop", "year", "area_hectares"]
NUMERIC = ["year", "area_hectares"]
CATEGORICAL = ["state", "district", "crop"]


def load_long_yield_data(dataset_path: Path) -> pd.DataFrame:
    raw = pd.read_csv(dataset_path, header=[0, 1, 2])
    columns = list(raw.columns)
    result = []
    state_col, district_col, year_col = columns[:3]
    crops = sorted({str(column[0]).strip() for column in columns[3:]})
    for crop in crops:
        area_col = next((column for column in columns if str(column[0]).strip() == crop and str(column[2]).strip() == "Area (Hectare)"), None)
        yield_col = next((column for column in columns if str(column[0]).strip() == crop and str(column[2]).strip() == "Yield (Tonne/Hectare)"), None)
        if not area_col or not yield_col:
            continue
        subset = pd.DataFrame({
            "state": raw[state_col], "district": raw[district_col], "year_label": raw[year_col],
            "area_hectares": pd.to_numeric(raw[area_col], errors="coerce"),
            "yield_tonnes_per_hectare": pd.to_numeric(raw[yield_col], errors="coerce"),
        })
        subset["crop"] = crop
        result.append(subset)
    data = pd.concat(result, ignore_index=True)
    data["year"] = pd.to_numeric(data["year_label"].astype(str).str.extract(r"(\d{4})")[0], errors="coerce")
    data = data.drop(columns="year_label").dropna()
    # Excludes crops reported in nuts/ha or bales/ha so every prediction has tonnes/ha units.
    return data[(data["area_hectares"] > 0) & (data["yield_tonnes_per_hectare"] >= 0)].copy()


def train(dataset_path: Path, model_path: Path) -> dict:
    data = load_long_yield_data(dataset_path)
    x_train, x_test, y_train, y_test = train_test_split(
        data[FEATURES], data["yield_tonnes_per_hectare"], test_size=0.2, random_state=42
    )
    preprocessor = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), NUMERIC),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]), CATEGORICAL),
    ])
    candidates = {
        "Random Forest": RandomForestRegressor(n_estimators=350, min_samples_leaf=2, random_state=42, n_jobs=-1),
        "Decision Tree": DecisionTreeRegressor(min_samples_leaf=2, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    }
    scores, best_name, best_pipeline, best_rmse = {}, None, None, float("inf")
    for name, estimator in candidates.items():
        pipeline = Pipeline([("preprocessor", clone(preprocessor)), ("regressor", estimator)])
        pipeline.fit(x_train, y_train)
        prediction = pipeline.predict(x_test)
        mse = mean_squared_error(y_test, prediction)
        metrics = {"mae": round(float(mean_absolute_error(y_test, prediction)), 4), "mse": round(float(mse), 4), "rmse": round(float(np.sqrt(mse)), 4), "r2": round(float(r2_score(y_test, prediction)), 4)}
        scores[name] = metrics
        if metrics["rmse"] < best_rmse:
            best_name, best_pipeline, best_rmse = name, pipeline, metrics["rmse"]
    bundle = {
        "model": best_pipeline, "model_name": best_name, "metrics": scores[best_name], "comparison": scores,
        "crops": sorted(data.crop.unique().tolist()), "states": sorted(data.state.unique().tolist()),
        "districts": sorted(data.district.unique().tolist()), "year_range": [int(data.year.min()), int(data.year.max())],
        "records": int(len(data)),
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)
    return bundle


def predict(bundle: dict, values: dict) -> dict:
    row = pd.DataFrame([{key: values[key] for key in FEATURES}])
    predicted_yield = max(0.0, float(bundle["model"].predict(row)[0]))
    area = float(values["area_hectares"])
    return {
        "yield_tonnes_per_hectare": round(predicted_yield, 3),
        "estimated_production_tonnes": round(predicted_yield * area, 3),
        "model": bundle["model_name"], "metrics": bundle["metrics"],
        "notice": "This is an estimate based on historical records and is not a guaranteed harvest.",
    }
