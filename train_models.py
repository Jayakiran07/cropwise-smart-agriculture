"""Run once after installing dependencies to build the fertilizer and yield model artifacts."""
from pathlib import Path

from ml import fertilizer_prediction, yield_prediction

BASE_DIR = Path(__file__).resolve().parent
MODELS = BASE_DIR / "models"
DATASETS = BASE_DIR / "datasets"

if __name__ == "__main__":
    fertilizer = fertilizer_prediction.train(DATASETS / "fertilizer_recommendation.csv", MODELS / "fertilizer_recommendation_model.joblib")
    yield_bundle = yield_prediction.train(DATASETS / "horizontal_crop_vertical_year_report.csv", MODELS / "crop_yield_model.joblib")
    print(f"Fertilizer model trained; validation accuracy: {fertilizer['accuracy']:.2%}")
    print(f"Yield model trained on {yield_bundle['records']} records; best model: {yield_bundle['model_name']}; metrics: {yield_bundle['metrics']}")
