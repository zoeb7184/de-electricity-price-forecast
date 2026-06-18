"""
data/fetch_smard.py
--------------------
Fetches real German electricity market data from SMARD (Strommarktdaten),
the public data platform operated by the Bundesnetzagentur (Germany's
Federal Network Agency).

API documentation: https://github.com/bundesAPI/smard-api
No API key or registration required. Data is published under the CC BY 4.0
licence (free to use, modify, and redistribute, with attribution).

API structure
-------------
Two-step request pattern:
1. Fetch available timestamps for a given filter/region/resolution.
2. Fetch the actual time series starting from one of those timestamps.

    https://www.smard.de/app/chart_data/{filter}/{region}/index_{resolution}.json
    https://www.smard.de/app/chart_data/{filter}/{region}/{filter}_{region}_{resolution}_{timestamp}.json

Filter IDs used in this project
--------------------------------
- 4169  : Day-ahead wholesale electricity price, DE/LU bidding zone (EUR/MWh)
- 410   : Total grid load / consumption, Germany (MW)
- 4067  : Wind onshore generation, Germany (MWh)
- 4068  : Photovoltaic (solar) generation, Germany (MWh)

IMPORTANT — if a filter ID below returns an empty or unexpected response,
the SMARD API occasionally renumbers filters. Cross-check the live filter
list at https://www.smard.de/en/downloadcenter/download-market-data (use
the browser network tab while selecting "Day-ahead prices" to see the
filter ID actually requested) and update FILTERS below accordingly.
"""

import time
from datetime import datetime, timezone

import pandas as pd
import requests

BASE_URL = "https://www.smard.de/app/chart_data"
REGION = "DE-LU"

FILTERS = {
    "day_ahead_price": "4169",
    "total_load": "410",
    "wind_onshore": "4067",
    "solar": "4068",
}

RESOLUTION = "hour"
REQUEST_TIMEOUT = 30
RETRY_COUNT = 3
RETRY_DELAY_SECONDS = 2


def _get_with_retry(url: str) -> dict:
    """GET a URL with simple retry logic. Raises on final failure."""
    last_exc = None
    for attempt in range(1, RETRY_COUNT + 1):
        try:
            resp = requests.get(url, timeout=REQUEST_TIMEOUT)
            resp.raise_for_status()
            return resp.json()
        except (requests.RequestException, ValueError) as exc:
            last_exc = exc
            if attempt < RETRY_COUNT:
                time.sleep(RETRY_DELAY_SECONDS)
    raise RuntimeError(f"Failed to fetch {url} after {RETRY_COUNT} attempts: {last_exc}")


def _available_timestamps(filter_id: str, region: str = REGION) -> list:
    url = f"{BASE_URL}/{filter_id}/{region}/index_{RESOLUTION}.json"
    data = _get_with_retry(url)
    timestamps = data.get("timestamps", [])
    if not timestamps:
        raise RuntimeError(
            f"No timestamps returned for filter {filter_id}, region {region}. "
            "The filter ID may be outdated -- see the module docstring for how to verify it."
        )
    return timestamps


def _fetch_series(filter_id: str, timestamp: int, region: str = REGION) -> pd.DataFrame:
    url = f"{BASE_URL}/{filter_id}/{region}/{filter_id}_{region}_{RESOLUTION}_{timestamp}.json"
    data = _get_with_retry(url)
    series = data.get("series", [])
    if not series:
        raise RuntimeError(f"Empty series for filter {filter_id} at timestamp {timestamp}.")
    df = pd.DataFrame(series, columns=["timestamp_ms", "value"])
    df["datetime"] = pd.to_datetime(df["timestamp_ms"], unit="ms", utc=True)
    return df[["datetime", "value"]]


def fetch_filter(filter_key: str, lookback_timestamps: int = 1) -> pd.DataFrame:
    """
    Fetch a full available history for a given filter key (see FILTERS).
    lookback_timestamps: how many of the most recent "index" timestamps to
    pull series for. SMARD's index splits history into chunks; using the
    earliest available chunk index pulls the longest possible history.
    """
    filter_id = FILTERS[filter_key]
    timestamps = _available_timestamps(filter_id)
    # Earliest timestamp chunk gives the longest backward history.
    chosen = timestamps[: max(1, lookback_timestamps)]

    frames = []
    for ts in chosen:
        frames.append(_fetch_series(filter_id, ts))
        time.sleep(0.5)  # be polite to the public API

    df = pd.concat(frames, ignore_index=True).drop_duplicates(subset="datetime").sort_values("datetime")
    df = df.rename(columns={"value": filter_key})
    return df.reset_index(drop=True)


def fetch_all(lookback_timestamps: int = 3) -> pd.DataFrame:
    """
    Fetch and merge day-ahead price, load, wind, and solar into a single
    hourly dataframe indexed by datetime (UTC).
    """
    frames = []
    for key in FILTERS:
        print(f"Fetching {key} (filter {FILTERS[key]})...")
        frames.append(fetch_filter(key, lookback_timestamps=lookback_timestamps))

    merged = frames[0]
    for frame in frames[1:]:
        merged = merged.merge(frame, on="datetime", how="outer")

    merged = merged.sort_values("datetime").reset_index(drop=True)
    return merged


if __name__ == "__main__":
    print("Fetching real SMARD data. This calls the live public API and may take a minute...")
    try:
        df = fetch_all(lookback_timestamps=3)
        df.to_csv("data/electricity_data_real.csv", index=False)
        print(f"Saved {len(df)} rows to data/electricity_data_real.csv")
        print(df.tail())
    except RuntimeError as e:
        print(f"\nERROR: {e}")
        print(
            "\nIf this is a filter-ID mismatch, check the live filter ID for "
            "'Day-ahead prices' at https://www.smard.de/en/downloadcenter/download-market-data "
            "(open browser dev tools -> Network tab while selecting the series) and update "
            "FILTERS in this file. In the meantime, run generate_synthetic_data.py to develop "
            "and test the rest of the pipeline."
        )
