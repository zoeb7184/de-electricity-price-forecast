# German Day-Ahead Electricity Price Forecaster

A forecasting system for German day-ahead electricity prices: real public market data, a baseline-vs-gradient-boosting-vs-LSTM model comparison, a FastAPI serving layer, and a Streamlit UI -- built as a portfolio project to demonstrate end-to-end applied ML, not just notebook-stage modeling.

**Live demo (UI):** [de-electricity-forecaster.streamlit.app](https://de-electricity-forecaster.streamlit.app)
**API (live):** [de-electricity-price-forecast.onrender.com](https://de-electricity-price-forecast.onrender.com)
**API docs:** [de-electricity-price-forecast.onrender.com/docs](https://de-electricity-price-forecast.onrender.com/docs)

## Why this problem is genuinely hard

German day-ahead electricity prices are a deceptively difficult forecasting target. Three things make naive approaches fail in ways that matter:

1. **Prices go negative.** When wind and solar output is high and demand is low (sunny, windy weekends), supply can exceed demand at any positive price, and the market clears below zero. A model that's never seen this can't predict it.
2. **Strong, multi-scale seasonality.** Daily (morning/evening demand peaks), weekly (weekday vs weekend), and yearly (winter demand, summer solar) patterns all overlap.
3. **Spikes from supply/demand shocks** (e.g. a cold snap combined with low wind) are rare but high-impact -- exactly the hours where an accurate forecast matters most for trading or consumption decisions, and exactly the hours a model optimized purely for average error tends to under-predict.

A model can post an impressively low overall MAE while being essentially useless during the hours that actually matter. This project evaluates models on overall error *and* on error specifically during price spikes and negative-price hours, to avoid that trap.

## Scope and honest limitations

This section exists because it's easy for a portfolio project description to drift into overclaiming. Here's what this project is, and isn't:

- **What's real:** the data pipeline (when pointed at the real SMARD/Open-Meteo APIs) fetches genuine German market data; the model comparison and evaluation are real, computed on held-out data; the FastAPI service genuinely serves the trained LightGBM model; the Docker setup genuinely containerizes both services.
- **What's simplified:** weather is sampled from a single representative location (Frankfurt) rather than aggregated across Germany's actual generation geography. The LSTM comparison is a small, single-layer model trained briefly -- a fair comparison point against LightGBM on this dataset, not an attempt at a state-of-the-art deep learning forecaster.
- **What this is *not*:** a production monitoring/retraining/drift-detection system. Building real automated retraining infrastructure (drift detection, scheduled retraining triggers, model versioning and rollback) is genuinely a multi-week platform-engineering effort at companies with dedicated MLOps teams, not something that belongs in a student portfolio project pretending otherwise. This project trains once, evaluates honestly, and serves a static model -- which is an accurate description of what "Option 1: Model + FastAPI + UI" scope means, and is exactly what's claimed about it, nothing more.

## Why LightGBM is served, not the LSTM

Both models are trained and compared (see `models/train.py` and the model comparison tab in the UI). LightGBM is the one actually served by the API. This is a real engineering decision, not a cop-out:

- On tabular, feature-engineered time series like this (lag features, calendar features, rolling statistics), gradient boosting models routinely match or beat small RNN/LSTM models.
- LightGBM trains in seconds, predicts in milliseconds, and has no GPU dependency -- all of which matter far more for a deployed service than a marginal accuracy gain would.
- The Docker image and cold-start time for the API stay small without a deep learning framework as a runtime dependency.

The full comparison numbers are in the report and in the "Model Comparison" tab of the Streamlit app, so the LSTM's actual performance is shown transparently rather than hidden because it wasn't chosen.

## Project structure

```
.
├── data/
│   ├── fetch_smard.py              # Real data: SMARD (Bundesnetzagentur) API
│   ├── fetch_weather.py            # Real data: Open-Meteo historical weather API
│   ├── generate_synthetic_data.py  # Realistic synthetic fallback/dev dataset
│   ├── features.py                 # Shared feature engineering (train + serve)
│   └── electricity_data_synthetic.csv
├── models/
│   ├── train.py                    # Trains & compares naive / LightGBM / LSTM
│   └── artifacts/                  # Generated: trained model, evaluation results
├── app/
│   └── main.py                     # FastAPI serving layer
├── streamlit_app.py                # Streamlit UI (calls the FastAPI backend)
├── requirements.txt
├── Dockerfile.api
├── Dockerfile.streamlit
└── docker-compose.yml
```

## Run locally

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 1. Generate data (synthetic, works immediately with no API access needed)
python data/generate_synthetic_data.py

# 2. (Optional) Fetch real data instead
python data/fetch_smard.py
python data/fetch_weather.py

# 3. Train models (add --skip-lstm to skip the optional PyTorch comparison)
python models/train.py --data data/electricity_data_synthetic.csv

# 4. Start the API (in one terminal)
uvicorn app.main:app --reload --port 8000

# 5. Start the UI (in a second terminal)
streamlit run streamlit_app.py
```

Visit `http://localhost:8501` for the dashboard and `http://localhost:8000/docs` for the interactive API documentation.

## Run with Docker

```bash
docker compose up --build
```

This builds and runs both the API (port 8000) and the UI (port 8501) together, with the UI configured to call the API by its service name.

## Deploying

- **API**: any container host that runs a Dockerfile (Render, Fly.io, Google Cloud Run all have free tiers).
- **UI**: Streamlit Community Cloud (same workflow as the companion [German Tech Salary Explorer](https://github.com/zoeb7184/de-tech-salary-dashboard-) project), pointed at the deployed API's URL via the `API_BASE_URL` environment variable.

## Data sources & licensing

- **SMARD** (Bundesnetzagentur): day-ahead prices, grid load, wind and solar generation. Public API, no key required. Licensed CC BY 4.0.
- **Open-Meteo**: historical weather (temperature, cloud cover, wind speed, solar radiation). Public API, no key required.

## Author

Zoeb Ali Khan -- M.Sc. Data Science, Universität Bielefeld
[GitHub](https://github.com/zoeb7184) · [LinkedIn](https://linkedin.com/in/zoeb-ali-khan)
