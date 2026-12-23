from __future__ import annotations

import logging
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

from database.db import connect, recent, save
from ml import fertilizer_prediction, yield_prediction
from model import FEATURES, train_and_save_model

BASE_DIR = Path(__file__).resolve().parent
MODELS = BASE_DIR / "models"
DATABASE_PATH = BASE_DIR / "data" / "predictions.db"
CROP_MODEL_PATH = MODELS / "crop_model.joblib"
FERTILIZER_MODEL_PATH = MODELS / "fertilizer_recommendation_model.joblib"
YIELD_MODEL_PATH = MODELS / "crop_yield_model.joblib"

app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False
logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))


def load_models() -> dict:
    if not CROP_MODEL_PATH.exists():
        train_and_save_model(CROP_MODEL_PATH)
    return {"crop": joblib.load(CROP_MODEL_PATH), "fertilizer": joblib.load(FERTILIZER_MODEL_PATH) if FERTILIZER_MODEL_PATH.exists() else None, "yield": joblib.load(YIELD_MODEL_PATH) if YIELD_MODEL_PATH.exists() else None}


MODELS_CACHE = load_models()


def number(payload: dict, key: str, low: float, high: float) -> float:
    try:
        value = float(payload[key])
    except (KeyError, TypeError, ValueError):
        raise ValueError(f"Please enter a valid {key.replace('_', ' ')}.")
    if not low <= value <= high:
        raise ValueError(f"{key.replace('_', ' ').title()} must be between {low} and {high}.")
    return value


def text(payload: dict, key: str, allowed: list[str] | None = None) -> str:
    value = str(payload.get(key, "")).strip()
    if not value:
        raise ValueError(f"Please select a {key.replace('_', ' ')}.")
    if allowed is not None and value not in allowed:
        raise ValueError(f"Please select a supported {key.replace('_', ' ')}.")
    return value


def crop_values(payload: dict) -> dict:
    limits = {"nitrogen": (0, 200), "phosphorus": (0, 200), "potassium": (0, 250), "temperature": (-10, 60), "humidity": (0, 100), "ph": (0, 14), "rainfall": (0, 500)}
    return {key: number(payload, key, *limits[key]) for key in FEATURES}


def fertilizer_values(payload: dict) -> dict:
    bundle = MODELS_CACHE["fertilizer"]
    if bundle is None:
        raise RuntimeError("Fertilizer model is not trained. Run: python train_models.py")
    return {"Crop_Type": text(payload, "crop", bundle["crops"]), "Soil_Type": text(payload, "soil_type", bundle["soil_types"]), "Soil_pH": number(payload, "ph", 0, 14), "Nitrogen_Level": number(payload, "nitrogen", 0, 300), "Phosphorus_Level": number(payload, "phosphorus", 0, 300), "Potassium_Level": number(payload, "potassium", 0, 300)}


def yield_values(payload: dict) -> dict:
    bundle = MODELS_CACHE["yield"]
    if bundle is None:
        raise RuntimeError("Yield model is not trained. Run: python train_models.py")
    return {"crop": text(payload, "crop", bundle["crops"]), "state": text(payload, "state", bundle["states"]), "district": text(payload, "district", bundle["districts"]), "year": number(payload, "year", bundle["year_range"][0], bundle["year_range"][1]), "area_hectares": number(payload, "area_hectares", 0.001, 10000000)}


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/health")
def health():
    return jsonify({"status": "ok", "models": {name: model is not None for name, model in MODELS_CACHE.items()}})


@app.get("/api/options")
def options():
    fertilizer = MODELS_CACHE["fertilizer"] or {}
    yield_bundle = MODELS_CACHE["yield"] or {}
    return jsonify({"fertilizer": {"crops": fertilizer.get("crops", []), "soil_types": fertilizer.get("soil_types", [])}, "yield": {"crops": yield_bundle.get("crops", []), "states": yield_bundle.get("states", []), "districts": yield_bundle.get("districts", []), "year_range": yield_bundle.get("year_range", [])}})


@app.post("/predict-crop")
@app.post("/api/predict")
def predict_crop():
    try:
        values = crop_values(request.get_json(silent=True) or {})
        model = MODELS_CACHE["crop"]
        probabilities = model.predict_proba(pd.DataFrame([values], columns=FEATURES))[0]
        ranked = sorted(zip(model.classes_, probabilities), key=lambda item: item[1], reverse=True)
        crop, confidence = ranked[0]
        result = {"crop": crop, "confidence": round(float(confidence) * 100, 1), "alternatives": [{"crop": name, "confidence": round(float(probability) * 100, 1)} for name, probability in ranked[1:4]]}
        with connect(DATABASE_PATH) as db:
            save(db, "crop", crop, values, result, {"confidence": result["confidence"]})
        return jsonify(result)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        app.logger.exception("Crop prediction failed")
        return jsonify({"error": "Crop prediction could not be completed."}), 500


@app.post("/predict-fertilizer")
def predict_fertilizer():
    try:
        values = fertilizer_values(request.get_json(silent=True) or {})
        result = fertilizer_prediction.predict(MODELS_CACHE["fertilizer"], values)
        with connect(DATABASE_PATH) as db:
            save(db, "fertilizer", values["Crop_Type"], values, result, {"confidence": result["confidence"]})
        return jsonify(result)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 503
    except Exception:
        app.logger.exception("Fertilizer prediction failed")
        return jsonify({"error": "Fertilizer prediction could not be completed."}), 500


@app.post("/predict-yield")
def predict_yield():
    try:
        values = yield_values(request.get_json(silent=True) or {})
        result = yield_prediction.predict(MODELS_CACHE["yield"], values)
        with connect(DATABASE_PATH) as db:
            save(db, "yield", values["crop"], values, result, result["metrics"])
        return jsonify({**result, "region": f"{values['district']}, {values['state']}", "crop": values["crop"], "year": int(values["year"]), "area_hectares": values["area_hectares"]})
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except RuntimeError as exc:
        return jsonify({"error": str(exc)}), 503
    except Exception:
        app.logger.exception("Yield prediction failed")
        return jsonify({"error": "Yield prediction could not be completed."}), 500


@app.get("/api/history")
def history():
    with connect(DATABASE_PATH) as db:
        return jsonify(recent(db))


if __name__ == "__main__":
    connect(DATABASE_PATH).close()
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=os.environ.get("FLASK_DEBUG") == "1")
