# CropWise — Smart Agriculture

A Flask application with three independent decision-support modules:

- **Crop recommendation:** predicts a crop from NPK, temperature, humidity, pH, and rainfall.
- **Fertilizer recommendation:** predicts a fertilizer category from crop, soil type, NPK, and pH.
- **Crop yield prediction:** estimates tonnes/hectare and total tonnes from crop, state, district, report year, and cultivated area.

## Data and model limitations

- `datasets/fertilizer_recommendation.csv` contains 10,000 records and supports `Soil_Type`, `Soil_pH`, NPK levels, `Crop_Type`, and `Recommended_Fertilizer`. Its model reports a held-out accuracy after training; this is a fertilizer-category prediction, **not a dosage prescription**.
- `datasets/horizontal_crop_vertical_year_report.csv` is a three-header-row agricultural report. It is transformed into long records using state, district, report year, crop, area, and yield. Only `Yield (Tonne/Hectare)` columns are used; crops reported in nuts/hectare or bales/hectare are excluded to preserve units. The file does not include season, rainfall, temperature, or soil type, so the yield form does not request them.
- The original crop model remains a demonstration model generated from representative profiles. Use validated regional data before making real farming decisions.

## Run locally

```powershell
cd "C:\Users\allaj\OneDrive\Desktop\crop prediction"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python train_models.py
python app.py
```

Open `http://127.0.0.1:5000`.

`train_models.py` trains the fertilizer and yield models once and saves them in `models/`. The Flask app loads them once at startup; it does not retrain them for prediction requests.

## APIs

- `POST /predict-crop`
- `POST /predict-fertilizer`
- `POST /predict-yield`
- `GET /api/history`
- `GET /api/options`
- `GET /api/health`

## Deployment

The `Procfile` uses `gunicorn app:app` for Render or Railway. SQLite is suitable for local development only. On Render, mount a persistent disk for the `data/` directory; otherwise prediction history will disappear after a restart or deployment. For multi-instance production use, migrate the history store to a managed PostgreSQL database.
