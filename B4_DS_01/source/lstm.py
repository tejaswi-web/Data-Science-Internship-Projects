
import os
import gc
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

torch.set_num_threads(2)

DEVICE = torch.device("cpu")

DATA_PATH = "data/processed/sales_cleaned.csv"
MODEL_PATH = "models/lstm_m5.pth"

os.makedirs("models", exist_ok=True)

LOOKBACK = 56
HORIZON = 28
BATCH_SIZE = 512
EPOCHS = 10
LEARNING_RATE = 0.001

TRAIN_ORIGINS = [
    1300, 1384, 1468, 1552,
    1636, 1720, 1804, 1850
]

print("=" * 60)
print("LSTM - M5 DEMAND FORECASTING")
print("=" * 60)

# --------------------------------------------------
# 2. LOAD SALES DATA
# --------------------------------------------------

print("\nLoading cleaned sales data...")

df = pd.read_csv(DATA_PATH)

day_cols = sorted(
    [c for c in df.columns if c.startswith("d_")],
    key=lambda x: int(x.split("_")[1])
)

ids = df["id"].astype(str).to_numpy()

sales = df[day_cols].to_numpy(dtype=np.float32)

del df
gc.collect()

n_series, n_days = sales.shape

print("Product-store series:", n_series)
print("Historical days:", n_days)

# --------------------------------------------------
# 3. PREPARE TRAINING WINDOWS
# --------------------------------------------------

print("\nPreparing training sequences...")

X_parts = []
y_parts = []

for origin in TRAIN_ORIGINS:

    if origin < LOOKBACK or origin + HORIZON > 1879:
        continue

    # Input: previous 56 days
    x = sales[:, origin - LOOKBACK:origin].copy()

    # Target: next 28 days
    y = sales[:, origin:origin + HORIZON].copy()

    # Scale each series using its recent demand
    scale = np.mean(x, axis=1, keepdims=True) + 1.0

    x_scaled = np.log1p(x / scale)
    y_scaled = np.log1p(y / scale)

    # Weekly cyclical features
    day_numbers = np.arange(origin - LOOKBACK, origin)

    angles = 2 * np.pi * (day_numbers % 7) / 7

    sin_feature = np.broadcast_to(
        np.sin(angles), (n_series, LOOKBACK)
    )

    cos_feature = np.broadcast_to(
        np.cos(angles), (n_series, LOOKBACK)
    )

    x_final = np.stack(
        [x_scaled, sin_feature, cos_feature],
        axis=2
    )

    X_parts.append(x_final.astype(np.float32))
    y_parts.append(y_scaled.astype(np.float32))

    del x, y, x_scaled, y_scaled, x_final
    gc.collect()

X = np.concatenate(X_parts, axis=0)
Y = np.concatenate(y_parts, axis=0)

del X_parts, y_parts
gc.collect()

print("Training samples:", len(X))
print("Input shape:", X.shape)
print("Target shape:", Y.shape)

# --------------------------------------------------
# 4. CREATE LSTM MODEL
# --------------------------------------------------

class DemandLSTM(nn.Module):

    def __init__(self):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=3,
            hidden_size=64,
            num_layers=2,
            batch_first=True,
            dropout=0.1
        )

        self.fc = nn.Sequential(
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, HORIZON)
        )

    def forward(self, x):

        output, _ = self.lstm(x)

        last_output = output[:, -1, :]

        return self.fc(last_output)


model = DemandLSTM().to(DEVICE)

criterion = nn.HuberLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

# --------------------------------------------------
# 5. TRAIN MODEL
# --------------------------------------------------

print("\nTraining LSTM model...")

dataset = TensorDataset(
    torch.from_numpy(X),
    torch.from_numpy(Y)
)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

for epoch in range(EPOCHS):

    model.train()

    total_loss = 0
    batches = 0

    for batch_x, batch_y in loader:

        batch_x = batch_x.to(DEVICE)
        batch_y = batch_y.to(DEVICE)

        optimizer.zero_grad()

        predictions = model(batch_x)

        loss = criterion(predictions, batch_y)

        loss.backward()

        optimizer.step()

        total_loss += loss.item()
        batches += 1

    average_loss = total_loss / batches

    print(
        f"Epoch {epoch + 1}/{EPOCHS} "
        f"- Loss: {average_loss:.6f}"
    )

# --------------------------------------------------
# 6. SAVE MODEL
# --------------------------------------------------

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "lookback": LOOKBACK,
        "horizon": HORIZON,
        "input_size": 3,
        "hidden_size": 64
    },
    MODEL_PATH
)

print("\nModel saved:", MODEL_PATH)

# Release training tensors
del dataset, loader, X, Y
gc.collect()

# --------------------------------------------------
# 7. PREPARE VALIDATION FORECAST
# --------------------------------------------------

print("\nGenerating 28-day validation forecasts...")

model.eval()

validation_origin = 1885

x_val = sales[
    :, validation_origin - LOOKBACK:validation_origin
].copy()

actual = sales[
    :, validation_origin:validation_origin + HORIZON
].copy()

scale = np.mean(x_val, axis=1, keepdims=True) + 1.0

x_scaled = np.log1p(x_val / scale)

day_numbers = np.arange(
    validation_origin - LOOKBACK,
    validation_origin
)

angles = 2 * np.pi * (day_numbers % 7) / 7

sin_feature = np.broadcast_to(
    np.sin(angles), (n_series, LOOKBACK)
)

cos_feature = np.broadcast_to(
    np.cos(angles), (n_series, LOOKBACK)
)

x_val_final = np.stack(
    [x_scaled, sin_feature, cos_feature],
    axis=2
).astype(np.float32)

predictions = []

with torch.no_grad():

    for start in range(0, n_series, BATCH_SIZE):

        end = min(start + BATCH_SIZE, n_series)

        batch = torch.from_numpy(
            x_val_final[start:end]
        ).to(DEVICE)

        batch_prediction = model(batch)

        predictions.append(
            batch_prediction.numpy()
        )

pred_scaled = np.concatenate(predictions, axis=0)

forecast = np.expm1(pred_scaled) * scale

forecast = np.maximum(forecast, 0)

# --------------------------------------------------
# 8. EVALUATION
# --------------------------------------------------

print("\nCalculating validation metrics...")

errors = actual - forecast

wape = (
    np.sum(np.abs(errors)) /
    (np.sum(actual) + 1e-8)
)

series_mse = np.mean(errors ** 2, axis=1)

history = sales[:, :validation_origin]

denominator = np.mean(
    np.diff(history, axis=1) ** 2,
    axis=1
)

valid_series = denominator > 0

rmsse = np.sqrt(
    np.mean(
        series_mse[valid_series] /
        denominator[valid_series]
    )
)

print("\n" + "=" * 60)
print("LSTM VALIDATION RESULTS")
print("=" * 60)

print(f"WAPE: {wape:.6f} ({wape * 100:.2f}%)")
print(f"RMSSE: {rmsse:.6f}")
print("Series evaluated:", n_series)
print("Forecast horizon:", HORIZON, "days")

# --------------------------------------------------
# 9. SAVE PREDICTIONS
# --------------------------------------------------

print("\nSaving forecast predictions...")

prediction_df = pd.DataFrame({
    "id": np.repeat(ids, HORIZON),
    "day": np.tile(
        [f"d_{i}" for i in range(1886, 1914)],
        n_series
    ),
    "actual": actual.reshape(-1),
    "prediction": forecast.reshape(-1)
})

prediction_df.to_parquet(
    "data/processed/lstm_predictions.parquet",
    index=False
)

metrics_df = pd.DataFrame({
    "model": ["LSTM"],
    "WAPE": [wape],
    "RMSSE": [rmsse]
})

metrics_df.to_csv(
    "data/processed/lstm_metrics.csv",
    index=False
)

# --------------------------------------------------
# 10. SAVE FORECAST CHART
# --------------------------------------------------

plt.figure(figsize=(12, 5))

plt.plot(
    np.sum(actual, axis=0),
    label="Actual Demand"
)

plt.plot(
    np.sum(forecast, axis=0),
    label="LSTM Forecast"
)

plt.title("LSTM - Total Demand Forecast")
plt.xlabel("Validation Day")
plt.ylabel("Units Sold")
plt.legend()
plt.tight_layout()

plt.savefig(
    "models/lstm_forecast.png",
    dpi=150
)

plt.close()

print("\nSaved outputs:")
print("1. models/lstm_m5.pth")
print("2. data/processed/lstm_predictions.parquet")
print("3. data/processed/lstm_metrics.csv")
print("4. models/lstm_forecast.png")

print("\nLSTM PIPELINE COMPLETED!")

del sales, actual, forecast
gc.collect()
