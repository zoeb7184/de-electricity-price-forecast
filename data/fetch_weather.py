"""
data/fetch_weather.py
-----------------------
Fetches historical hourly weather data for Germany from Open-Meteo's free
historical weather API. No API key required.

We use a single representative coordinate (roughly central Germany, near
Frankfurt) as a pragmatic simplification -- a production system would
aggregate weather across multiple grid regions weighted by generation
capacity, but for a portfolio-scale forecasting project a single
representative station captures the broad seasonal/daily temperature and
cloud-cover signal that matters most for demand and solar generation.
This simplification is called out explicitly in the accompanying report.
"""

import pandas as pd
import requests

OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"

# Frankfurt am Main -- central, populous, reasonable proxy for national
# weather patterns relevant to electricity demand and solar generation.
LATITUDE = 50.1109
LONGITUDE = 8.6821

HOURLY_VARS = [
    "temperature_2m",
    "cloudcover",
    "windspeed_10m",
    "direct_radiation",
]


def fetch_weather(start_date: str, end_date: str) -> pd.DataFrame:
    """
    start_date / end_date: 'YYYY-MM-DD' strings.
    Returns an hourly dataframe with a 'datetime' column (UTC) plus the
    weather variables in HOURLY_VARS.
    """
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(HOURLY_VARS),
        "timezone": "UTC",
    }
    resp = requests.get(OPEN_METEO_URL, params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    hourly = data.get("hourly")
    if not hourly:
        raise RuntimeError(f"Unexpected Open-Meteo response: {data}")

    df = pd.DataFrame(hourly)
    df["datetime"] = pd.to_datetime(df["time"], utc=True)
    df = df.drop(columns=["time"])
    return df


if __name__ == "__main__":
    import sys

    start = sys.argv[1] if len(sys.argv) > 1 else "2023-01-01"
    end = sys.argv[2] if len(sys.argv) > 2 else "2024-12-31"

    print(f"Fetching weather data for Frankfurt, {start} to {end}...")
    df = fetch_weather(start, end)
    df.to_csv("data/weather_data.csv", index=False)
    print(f"Saved {len(df)} rows to data/weather_data.csv")
    print(df.head())
