"""
models/train.py
-----------------
Trains and compares three forecasting approaches for German day-ahead
electricity prices:

1. Seasonal naive baseline   -- "tomorrow's price = same hour, same day
   type, one week ago." This is the bar any real model has to clear.
2. LightGBM (gradient boosting) -- the model actually served by the API.
3. A simple LSTM             -- included for comparison/discussion in the
   report, not served in the API (see README/report for the reasoning:
   LightGBM matches or beats it on this tabular-style problem at a
   fraction of the latency, memory, and deployment complexity).

All three are evaluated on an out-of-time test split (the last ~15% of
the series, never seen during training) using:
  - MAE / RMSE (overall accuracy)
  - MAE restricted to "spike" hours (top 5% of true prices) and
    "negative" hours, since a model can have excellent average error
    while being useless exactly when accurate forecasts matter most.

Usage:
    python models/train.py --data data/electricity_data_synthetic.csv
    python models/train.py --data data/electricity_data_real.csv
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data.features import build_feature_frame, get_feature_columns  # noqa: E402

TARGET = "day_ahead_price"
TEST_FRACTION = 0.15


def seasonal_naive_predict(df: pd.DataFrame, target_col: str = TARGET) -> np.ndarray:
    """Predict using the price exactly 168 hours (1 week) earlier."""
    return df[f"{target_col}_lag_168h"].values


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    err = y_true - y_pred
    mae = np.mean(np.abs(err))
    rmse = np.sqrt(np.mean(err**2))

    spike_threshold = np.quantile(y_true, 0.95)
    spike_mask = y_true >= spike_threshold
    spike_mae = np.mean(np.abs(err[spike_mask])) if spike_mask.sum() > 0 else float("nan")

    neg_mask = y_true < 0
    neg_mae = np.mean(np.abs(err[neg_mask])) if neg_mask.sum() > 0 else float("nan")

    return {
        "mae": round(float(mae), 3),
        "rmse": round(float(rmse), 3),
        "spike_mae_top5pct": round(float(spike_mae), 3),
        "n_spike_hours": int(spike_mask.sum()),
        "negative_price_mae": round(float(neg_mae), 3),
        "n_negative_hours": int(neg_mask.sum()),
    }


def train_lightgbm(X_train, y_train, X_val, y_val):
    import lightgbm as lgb

    train_set = lgb.Dataset(X_train, label=y_train)
    val_set = lgb.Dataset(X_val, label=y_val, reference=train_set)

    params = {
        "objective": "regression",
        "metric": "mae",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_data_in_leaf": 30,
        "feature_fraction": 0.85,
        "bagging_fraction": 0.85,
        "bagging_freq": 5,
        "verbosity": -1,
        "seed": 42,
    }

    model = lgb.train(
        params,
        train_set,
        num_boost_round=2000,
        valid_sets=[val_set],
        callbacks=[lgb.early_stopping(stopping_rounds=75, verbose=False)],
    )
    return model


def train_lstm(X_train, y_train, X_val, y_val, n_epochs: int = 25):
    """
    A deliberately simple LSTM: a handful of lag/rolling/calendar features
    per timestep, single LSTM layer, single dense output. This is included
    for honest comparison, not as the production model -- see the report
    for why LightGBM is what's actually served.
    """
    import torch
    import torch.nn as nn

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_train_t = torch.tensor(X_train.values, dtype=torch.float32).unsqueeze(1).to(device)
    y_train_t = torch.tensor(y_train.values, dtype=torch.float32).unsqueeze(1).to(device)
    X_val_t = torch.tensor(X_val.values, dtype=torch.float32).unsqueeze(1).to(device)
    y_val_t = torch.tensor(y_val.values, dtype=torch.float32).unsqueeze(1).to(device)

    class PriceLSTM(nn.Module):
        def __init__(self, n_features, hidden_size=64):
            super().__init__()
            self.lstm = nn.LSTM(n_features, hidden_size, batch_first=True)
            self.fc = nn.Linear(hidden_size, 1)

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.fc(out[:, -1, :])

    model = PriceLSTM(n_features=X_train.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.L1Loss()  # MAE, consistent with the LightGBM metric

    best_val_loss = float("inf")
    best_state = None
    patience, patience_counter = 5, 0

    for epoch in range(n_epochs):
        model.train()
        optimizer.zero_grad()
        pred = model(X_train_t)
        loss = loss_fn(pred, y_train_t)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_pred = model(X_val_t)
            val_loss = loss_fn(val_pred, y_val_t).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    model.load_state_dict(best_state)
    return model, device


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/electricity_data_synthetic.csv")
    parser.add_argument("--skip-lstm", action="store_true", help="Skip LSTM training (faster, e.g. for CI)")
    args = parser.parse_args()

    print(f"Loading {args.data} ...")
    raw = pd.read_csv(args.data, parse_dates=["datetime"])

    print("Building features ...")
    feat = build_feature_frame(raw, target_col=TARGET, dropna=True)
    feature_cols = get_feature_columns(target_col=TARGET)

    split_idx = int(len(feat) * (1 - TEST_FRACTION))
    train_val = feat.iloc[:split_idx]
    test = feat.iloc[split_idx:]

    val_split_idx = int(len(train_val) * 0.85)
    train = train_val.iloc[:val_split_idx]
    val = train_val.iloc[val_split_idx:]

    print(f"Train: {len(train)} rows | Val: {len(val)} rows | Test: {len(test)} rows")

    X_train, y_train = train[feature_cols], train[TARGET]
    X_val, y_val = val[feature_cols], val[TARGET]
    X_test, y_test = test[feature_cols], test[TARGET]

    results = {}

    print("\n--- Seasonal naive baseline ---")
    naive_pred = seasonal_naive_predict(test, target_col=TARGET)
    results["seasonal_naive"] = evaluate(y_test.values, naive_pred)
    print(json.dumps(results["seasonal_naive"], indent=2))

    print("\n--- LightGBM ---")
    lgb_model = train_lightgbm(X_train, y_train, X_val, y_val)
    lgb_pred = lgb_model.predict(X_test)
    results["lightgbm"] = evaluate(y_test.values, lgb_pred)
    print(json.dumps(results["lightgbm"], indent=2))

    Path("models/artifacts").mkdir(parents=True, exist_ok=True)
    lgb_model.save_model("models/artifacts/lightgbm_model.txt")
    with open("models/artifacts/feature_columns.json", "w") as f:
        json.dump(feature_cols, f)
    print("Saved LightGBM model -> models/artifacts/lightgbm_model.txt")

    if not args.skip_lstm:
        print("\n--- LSTM (comparison only, not served) ---")
        try:
            lstm_model, device = train_lstm(X_train, y_train, X_val, y_val)
            import torch

            X_test_t = torch.tensor(X_test.values, dtype=torch.float32).unsqueeze(1).to(device)
            lstm_model.eval()
            with torch.no_grad():
                lstm_pred = lstm_model(X_test_t).cpu().numpy().flatten()
            results["lstm"] = evaluate(y_test.values, lstm_pred)
            print(json.dumps(results["lstm"], indent=2))
        except ImportError:
            print("PyTorch not installed -- skipping LSTM comparison. Install with `pip install torch`.")
            results["lstm"] = None

    with open("models/artifacts/evaluation_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved full comparison -> models/artifacts/evaluation_results.json")

    print("\n=== Summary (lower is better) ===")
    for name, res in results.items():
        if res:
            print(f"{name:18s} MAE={res['mae']:7.2f}  RMSE={res['rmse']:7.2f}  "
                  f"Spike-MAE={res['spike_mae_top5pct']:7.2f}  NegPrice-MAE={res['negative_price_mae']:7.2f}")


if __name__ == "__main__":
    main()
