"""
train_model.py
---------------
Trains a Keras (TensorFlow) neural network to predict crop yield
(tonnes/hectare) from soil nutrient, soil pH, weather and farm-area
features, then saves all artifacts needed by the Streamlit GUI:

    model/crop_yield_model.keras   - trained Keras model
    model/scaler.joblib            - fitted StandardScaler (numeric features)
    model/soil_encoder.joblib      - fitted LabelEncoder for Soil_Type
    model/crop_encoder.joblib      - fitted LabelEncoder for Crop_Type
    model/feature_columns.json     - exact column order the model expects
    model/metrics.json             - held-out test metrics (MAE, RMSE, R2)
    model/training_history.png     - loss curve plot

USE_REAL_DATA_IF_PRESENT:
If data/crop_yield_raw.csv exists (the real file downloaded from Kaggle),
it is used automatically instead of the synthetic sample. Only the column
names below need to match; adjust NUMERIC_COLS / CATEGORICAL_COLS /
TARGET_COL if the real file uses different headers.
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

tf.random.set_seed(42)
np.random.seed(42)

NUMERIC_COLS = [
    "Nitrogen", "Phosphorus", "Potassium", "Soil_pH",
    "Temperature_C", "Humidity_pct", "Rainfall_mm", "Area_Hectares",
]
CATEGORICAL_COLS = ["Soil_Type", "Crop_Type"]
TARGET_COL = "Yield_tonnes_per_hectare"

RAW_PATH = "data/crop_yield_raw.csv"
SAMPLE_PATH = "data/crop_yield_sample.csv"

data_path = RAW_PATH if os.path.exists(RAW_PATH) else SAMPLE_PATH
print(f"Loading data from: {data_path}")
df = pd.read_csv(data_path)

# ---- Encode categoricals ----
soil_encoder = LabelEncoder()
crop_encoder = LabelEncoder()
df["Soil_Type_enc"] = soil_encoder.fit_transform(df["Soil_Type"])
df["Crop_Type_enc"] = crop_encoder.fit_transform(df["Crop_Type"])

feature_columns = NUMERIC_COLS + ["Soil_Type_enc", "Crop_Type_enc"]
X = df[feature_columns].values
y = df[TARGET_COL].values

X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=42)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s = scaler.transform(X_val)
X_test_s = scaler.transform(X_test)

# ---- Build Keras model ----
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X_train_s.shape[1],)),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dropout(0.15),
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dense(1, activation="linear"),
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="mse",
    metrics=["mae"],
)

early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss", patience=15, restore_best_weights=True
)
reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
    monitor="val_loss", factor=0.5, patience=6, min_lr=1e-6
)

history = model.fit(
    X_train_s, y_train,
    validation_data=(X_val_s, y_val),
    epochs=200,
    batch_size=32,
    callbacks=[early_stop, reduce_lr],
    verbose=2,
)

# ---- Evaluate ----
y_pred = model.predict(X_test_s).flatten()
mae = mean_absolute_error(y_test, y_pred)
rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
r2 = r2_score(y_test, y_pred)
print(f"\nTest MAE:  {mae:.4f} t/ha")
print(f"Test RMSE: {rmse:.4f} t/ha")
print(f"Test R2:   {r2:.4f}")

# ---- Save artifacts ----
os.makedirs("model", exist_ok=True)
model.save("model/crop_yield_model.keras")
joblib.dump(scaler, "model/scaler.joblib")
joblib.dump(soil_encoder, "model/soil_encoder.joblib")
joblib.dump(crop_encoder, "model/crop_encoder.joblib")

with open("model/feature_columns.json", "w") as f:
    json.dump({
        "numeric_cols": NUMERIC_COLS,
        "categorical_cols": CATEGORICAL_COLS,
        "feature_order": feature_columns,
        "target_col": TARGET_COL,
        "soil_classes": soil_encoder.classes_.tolist(),
        "crop_classes": crop_encoder.classes_.tolist(),
    }, f, indent=2)

with open("model/metrics.json", "w") as f:
    json.dump({
        "mae": mae, "rmse": rmse, "r2": r2,
        "n_train": len(X_train), "n_val": len(X_val), "n_test": len(X_test),
        "epochs_run": len(history.history["loss"]),
    }, f, indent=2)

# ---- Plot training history ----
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(history.history["loss"], label="train")
axes[0].plot(history.history["val_loss"], label="val")
axes[0].set_title("Loss (MSE)")
axes[0].set_xlabel("Epoch")
axes[0].legend()

axes[1].plot(history.history["mae"], label="train")
axes[1].plot(history.history["val_mae"], label="val")
axes[1].set_title("MAE")
axes[1].set_xlabel("Epoch")
axes[1].legend()

plt.tight_layout()
plt.savefig("model/training_history.png", dpi=120)
print("\nSaved model, encoders, scaler, metrics and training plot to model/")
