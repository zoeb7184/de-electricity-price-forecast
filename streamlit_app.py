"""
streamlit_app.py
------------------
Streamlit front-end for the German Day-Ahead Electricity Price Forecaster.
Calls the FastAPI backend (app/main.py) for live predictions, and reads
the saved evaluation results to show the model comparison from training.

Run locally (after starting the FastAPI backend separately):
    uvicorn app.main:app --port 8000 &
    streamlit run streamlit_app.py
"""

import json
import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

st.set_page_config(
    page_title="DE Electricity Price Forecaster",
    page_icon="⚡",
    layout="wide",
)

PRIMARY = "#1F3864"
ACCENT = "#E8A33D"
BG_CARD = "#F4F6FA"

API_BASE_URL = os.environ.get("API_BASE_URL", "https://de-electricity-price-forecast.onrender.com")
ARTIFACTS_DIR = Path(__file__).resolve().parent / "models" / "artifacts"
HISTORY_PATH = Path(__file__).resolve().parent / "data" / "electricity_data_synthetic.csv"

st.markdown(
    f"""
    <style>
        h1, h2, h3 {{ color: {PRIMARY}; }}
        .metric-card {{ background-color: {BG_CARD}; border-radius: 12px; padding: 1rem; border: 1px solid #E3E7EE; }}
        .api-status-ok {{ color: #2E7D32; font-weight: 600; }}
        .api-status-down {{ color: #C62828; font-weight: 600; }}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("⚡ German Day-Ahead Electricity Price Forecaster")
st.markdown(
    "A LightGBM model forecasting next-hour German day-ahead electricity prices, "
    "served via FastAPI. Built to explore a genuinely hard forecasting problem: "
    "renewables can push prices negative, and demand/supply shocks cause spikes "
    "that a naive model misses entirely."
)

try:
    health = requests.get(f"{API_BASE_URL}/health", timeout=5).json()
    api_ok = health.get("model_loaded", False)
except requests.RequestException:
    api_ok = False

status_col, _ = st.columns([1, 3])
with status_col:
    if api_ok:
        st.markdown('<span class="api-status-ok">● API connected, model loaded</span>', unsafe_allow_html=True)
    else:
        st.markdown(
            '<span class="api-status-down">● API not reachable</span> -- '
            f'start it with `uvicorn app.main:app --port 8000` (expected at {API_BASE_URL})',
            unsafe_allow_html=True,
        )

st.markdown("---")

tab1, tab2, tab3 = st.tabs(["🔮 Live Prediction", "📊 Model Comparison", "📈 Historical Prices"])

with tab1:
    st.subheader("Predict the next hour's day-ahead price")
    st.caption(
        "Uses the most recent data bundled with the API to forecast the immediately following hour."
    )

    if st.button("Get prediction", type="primary", disabled=not api_ok):
        try:
            resp = requests.get(f"{API_BASE_URL}/predict/next-hour", timeout=10)
            resp.raise_for_status()
            result = resp.json()

            c1, c2 = st.columns(2)
            with c1:
                st.metric("Forecast for", result["target_datetime"])
            with c2:
                st.metric("Predicted price", f"€{result['predicted_price_eur_mwh']:.2f} / MWh")
            st.info(result["note"])
        except requests.RequestException as e:
            st.error(f"Request failed: {e}")

    if not api_ok:
        st.warning("Start the FastAPI backend to enable live predictions (see caption above).")

with tab2:
    st.subheader("Seasonal Naive vs. LightGBM vs. LSTM")
    st.caption(
        "Evaluated on a held-out test period (last ~15% of the series, never seen during training). "
        "Spike-MAE and Negative-Price-MAE isolate error specifically on the hardest, most consequential hours."
    )

    eval_path = ARTIFACTS_DIR / "evaluation_results.json"
    if not eval_path.exists():
        st.warning(
            "No evaluation results found yet. Run `python models/train.py` to train the models "
            "and generate this comparison."
        )
    else:
        with open(eval_path) as f:
            results = json.load(f)

        rows = []
        for model_name, metrics in results.items():
            if metrics:
                rows.append({"model": model_name, **metrics})
        comp_df = pd.DataFrame(rows)

        display_names = {
            "seasonal_naive": "Seasonal Naive (baseline)",
            "lightgbm": "LightGBM (served in production)",
            "lstm": "LSTM (comparison only)",
        }
        comp_df["model_label"] = comp_df["model"].map(display_names).fillna(comp_df["model"])

        c1, c2 = st.columns(2)
        with c1:
            fig = px.bar(
                comp_df, x="model_label", y=["mae", "rmse"], barmode="group",
                color_discrete_sequence=[PRIMARY, ACCENT],
                labels={"value": "Error (€/MWh)", "model_label": "", "variable": "Metric"},
                title="Overall accuracy",
            )
            fig.update_layout(plot_bgcolor="white")
            st.plotly_chart(fig, width="stretch")
        with c2:
            fig2 = px.bar(
                comp_df, x="model_label", y=["spike_mae_top5pct", "negative_price_mae"], barmode="group",
                color_discrete_sequence=[PRIMARY, ACCENT],
                labels={"value": "Error (€/MWh)", "model_label": "", "variable": "Metric"},
                title="Accuracy where it's hardest (spikes & negative prices)",
            )
            fig2.update_layout(plot_bgcolor="white")
            st.plotly_chart(fig2, width="stretch")

        st.markdown("#### Full results table")
        st.dataframe(comp_df.drop(columns=["model"]), width="stretch", hide_index=True)

        st.markdown(
            """
            **Reading this table:** if LightGBM's overall MAE is only slightly better than the
            naive baseline but its Spike-MAE and Negative-Price-MAE are substantially better,
            that's the real story -- the model earns its complexity specifically on the hours
            that matter most for actual trading/consumption decisions, not on the easy, predictable
            overnight hours that dominate the overall average.
            """
        )

with tab3:
    st.subheader("Historical day-ahead prices")

    if not HISTORY_PATH.exists():
        st.warning("No historical data file found.")
    else:
        hist = pd.read_csv(HISTORY_PATH, parse_dates=["datetime"])
        hist_recent = hist.tail(24 * 30)

        fig3 = go.Figure()
        fig3.add_trace(
            go.Scatter(
                x=hist_recent["datetime"], y=hist_recent["day_ahead_price"],
                mode="lines", line=dict(color=PRIMARY, width=1.4), name="Day-ahead price",
            )
        )
        fig3.add_hline(y=0, line_dash="dash", line_color="#999999")
        fig3.update_layout(
            plot_bgcolor="white", height=420,
            xaxis_title="", yaxis_title="€/MWh",
            title="Last 30 days",
        )
        st.plotly_chart(fig3, width="stretch")

        neg_hours = (hist["day_ahead_price"] < 0).sum()
        spike_hours = (hist["day_ahead_price"] >= hist["day_ahead_price"].quantile(0.95)).sum()

        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Mean price", f"€{hist['day_ahead_price'].mean():.2f}/MWh")
        with c2:
            st.metric("Negative-price hours", f"{neg_hours:,} ({neg_hours / len(hist) * 100:.1f}%)")
        with c3:
            st.metric("Spike hours (top 5%)", f"{spike_hours:,}")

st.markdown("---")
st.caption(
    "Data sourced from SMARD (Bundesnetzagentur) and Open-Meteo where real data is configured; "
    "synthetic data, statistically modeled on real German market dynamics, otherwise. "
    "Built by Zoeb Ali Khan."
)
