"""
data/generate_synthetic_data.py
---------------------------------
Generates a synthetic but realistically-shaped hourly German electricity
dataset, for developing and testing the full pipeline (features, models,
API, UI) before -- or independently of -- the real SMARD/Open-Meteo fetch.

This is explicitly a STAND-IN for development purposes, not a claim of
real data. It encodes the well-documented structural properties of the
German day-ahead market so that models trained on it behave realistically:

- Strong daily seasonality (low prices overnight, peaks in morning/evening)
- Weekly seasonality (lower demand on weekends)
- Seasonal trend (higher winter demand, more summer solar)
- Solar generation suppressing midday prices, occasionally to negative
  values during high-renewable, low-demand periods
- Random demand/supply shocks producing occasional price spikes
- Realistic noise level so that no method gets unrealistically low error

Once real data is available (via fetch_smard.py + fetch_weather.py), the
downstream feature engineering and modeling code is identical -- only the
CSV being read changes.
"""

import numpy as np
import pandas as pd

np.random.seed(7)


def generate_synthetic_dataset(start="2022-01-01", end="2024-12-31") -> pd.DataFrame:
    idx = pd.date_range(start=start, end=end, freq="h", tz="UTC")
    n = len(idx)

    hour = idx.hour.values
    dow = idx.dayofweek.values  # 0=Mon ... 6=Sun
    day_of_year = idx.dayofyear.values

    # --- Load (demand) ---
    # Daily shape: low overnight, two peaks (morning, evening)
    daily_shape = (
        0.6
        + 0.25 * np.sin((hour - 7) / 24 * 2 * np.pi)
        + 0.20 * np.sin((hour - 18) / 12 * 2 * np.pi)
    )
    weekend_factor = np.where(dow >= 5, 0.85, 1.0)
    seasonal_factor = 1.0 + 0.15 * np.cos((day_of_year - 15) / 365 * 2 * np.pi)  # higher in winter
    base_load = 55000  # MW, roughly Germany-scale
    load = base_load * daily_shape * weekend_factor * seasonal_factor
    load += np.random.normal(0, 1200, n)
    load = np.clip(load, 25000, None)

    # --- Solar generation ---
    # Bell curve centered at midday, zero at night, stronger in summer
    solar_daily = np.clip(np.sin((hour - 6) / 12 * np.pi), 0, None)
    solar_seasonal = 0.5 + 0.5 * np.cos((day_of_year - 172) / 365 * 2 * np.pi + np.pi)  # peak ~June
    solar = 28000 * solar_daily * solar_seasonal
    solar *= np.random.uniform(0.5, 1.0, n)  # cloud cover noise
    solar = np.clip(solar, 0, None)

    # --- Wind generation ---
    # Less predictable: autocorrelated noise process, mild winter boost
    wind_noise = np.zeros(n)
    wind_noise[0] = 0.5
    for i in range(1, n):
        wind_noise[i] = 0.92 * wind_noise[i - 1] + np.random.normal(0, 0.12)
    wind_noise = (wind_noise - wind_noise.min()) / (wind_noise.max() - wind_noise.min())
    wind_seasonal = 1.0 + 0.25 * np.cos((day_of_year - 15) / 365 * 2 * np.pi)
    wind = 18000 * wind_noise * wind_seasonal

    # --- Residual load (demand not covered by wind+solar) ---
    residual_load = load - solar - wind

    # --- Day-ahead price ---
    # Roughly linear in residual load with a floor effect from must-run
    # generation, plus occasional negative-price events when renewables
    # dramatically exceed demand, plus occasional spikes from supply shocks.
    base_price = 25 + residual_load / 1100
    price = base_price + np.random.normal(0, 6, n)

    # Negative-price events: high renewables + low demand (common on
    # sunny/windy weekend afternoons)
    high_renewable_low_demand = (solar + wind > load * 0.55) & (hour >= 10) & (hour <= 16)
    price = np.where(
        high_renewable_low_demand,
        price - np.random.uniform(10, 45, n),
        price,
    )

    # Random scarcity spikes (e.g. low wind + cold snap), rare events
    spike_mask = np.random.random(n) < 0.004
    price = np.where(spike_mask, price + np.random.uniform(80, 250, n), price)

    df = pd.DataFrame(
        {
            "datetime": idx,
            "day_ahead_price": np.round(price, 2),
            "total_load": np.round(load, 1),
            "wind_onshore": np.round(wind, 1),
            "solar": np.round(solar, 1),
        }
    )
    return df


def generate_synthetic_weather(start="2022-01-01", end="2024-12-31") -> pd.DataFrame:
    idx = pd.date_range(start=start, end=end, freq="h", tz="UTC")
    day_of_year = idx.dayofyear.values
    hour = idx.hour.values

    seasonal_temp = 9 + 9 * np.cos((day_of_year - 200) / 365 * 2 * np.pi)
    daily_temp = 3 * np.sin((hour - 9) / 24 * 2 * np.pi)
    temperature = seasonal_temp + daily_temp + np.random.normal(0, 2.5, len(idx))

    cloudcover = np.clip(np.random.normal(55, 25, len(idx)), 0, 100)
    windspeed = np.clip(np.random.gamma(2.0, 6.0, len(idx)), 0, None)
    direct_radiation = np.clip(
        np.sin((hour - 6) / 12 * np.pi) * (100 - cloudcover) * 6, 0, None
    )

    return pd.DataFrame(
        {
            "datetime": idx,
            "temperature_2m": np.round(temperature, 1),
            "cloudcover": np.round(cloudcover, 1),
            "windspeed_10m": np.round(windspeed, 1),
            "direct_radiation": np.round(direct_radiation, 1),
        }
    )


if __name__ == "__main__":
    elec = generate_synthetic_dataset()
    weather = generate_synthetic_weather()

    elec.to_csv("data/electricity_data_synthetic.csv", index=False)
    weather.to_csv("data/weather_data_synthetic.csv", index=False)

    print(f"Generated {len(elec)} hourly electricity rows -> data/electricity_data_synthetic.csv")
    print(f"Generated {len(weather)} hourly weather rows  -> data/weather_data_synthetic.csv")
    print("\nPrice summary statistics:")
    print(elec["day_ahead_price"].describe())
    print(f"\nNegative-price hours: {(elec['day_ahead_price'] < 0).sum()} "
          f"({(elec['day_ahead_price'] < 0).mean() * 100:.2f}%)")
