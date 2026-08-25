"""
generate_dataset.py
--------------------
Builds a representative sample of the "Crop Yield Data with Soil And Weather"
Kaggle dataset schema (N, P, K, temperature, humidity, pH, rainfall, soil
type, crop type, area -> yield) so the modeling and GUI pipeline can be
built, tested and demonstrated end to end.

NOTE FOR THE USER:
Kaggle requires an authenticated API download (kaggle.json credentials) and
this environment cannot reach kaggle.com directly. To train on the REAL
dataset instead of this representative sample:
    1. Download crop-yield-data-with-soil-and-weather-dataset.csv from Kaggle.
    2. Place it at: data/crop_yield_raw.csv
    3. Re-run model/train_model.py — it will automatically detect and use
       the real file (see the USE_REAL_DATA_IF_PRESENT block).
The synthetic generator below mirrors the documented feature set (soil
nutrients N-P-K, soil pH, temperature, humidity, rainfall, soil type, crop
type, farm area) with agronomically plausible relationships, so the rest of
the pipeline (preprocessing, model, GUI) already matches the real schema.
"""

import numpy as np
import pandas as pd

np.random.seed(42)

N_SAMPLES = 6000

SOIL_TYPES = ["Sandy", "Clay", "Loamy", "Silty", "Peaty"]
CROP_TYPES = ["Wheat", "Rice", "Maize", "Sugarcane", "Cotton", "Barley"]

soil_type = np.random.choice(SOIL_TYPES, N_SAMPLES)
crop_type = np.random.choice(CROP_TYPES, N_SAMPLES)

nitrogen = np.random.normal(75, 20, N_SAMPLES).clip(0, 140)
phosphorus = np.random.normal(45, 15, N_SAMPLES).clip(0, 100)
potassium = np.random.normal(55, 18, N_SAMPLES).clip(0, 120)
ph = np.random.normal(6.5, 0.8, N_SAMPLES).clip(3.5, 9.0)
temperature = np.random.normal(26, 6, N_SAMPLES).clip(5, 45)
humidity = np.random.normal(65, 15, N_SAMPLES).clip(10, 100)
rainfall = np.random.gamma(shape=2.5, scale=80, size=N_SAMPLES).clip(0, 1000)
area_hectares = np.random.gamma(shape=2.0, scale=3.0, size=N_SAMPLES).clip(0.2, 50)

crop_base = {
    "Wheat": 3.2, "Rice": 4.1, "Maize": 5.0,
    "Sugarcane": 65.0, "Cotton": 1.8, "Barley": 2.9,
}
soil_factor = {
    "Sandy": 0.85, "Clay": 0.95, "Loamy": 1.15, "Silty": 1.05, "Peaty": 1.0,
}

base = np.array([crop_base[c] for c in crop_type])
sfac = np.array([soil_factor[s] for s in soil_type])

npk_score = (nitrogen / 140 + phosphorus / 100 + potassium / 120) / 3
ph_score = 1 - (np.abs(ph - 6.5) / 3.0)
temp_score = 1 - (np.abs(temperature - 25) / 30)
rain_score = 1 - (np.abs(rainfall - 180) / 500)

yield_tonnes_per_hectare = (
    base
    * sfac
    * (0.5 + 0.5 * npk_score)
    * (0.6 + 0.4 * ph_score.clip(0, 1))
    * (0.6 + 0.4 * temp_score.clip(0, 1))
    * (0.6 + 0.4 * rain_score.clip(0, 1))
    * np.random.normal(1.0, 0.08, N_SAMPLES)
).clip(0.1, None)

df = pd.DataFrame({
    "Nitrogen": nitrogen.round(2),
    "Phosphorus": phosphorus.round(2),
    "Potassium": potassium.round(2),
    "Soil_pH": ph.round(2),
    "Temperature_C": temperature.round(2),
    "Humidity_pct": humidity.round(2),
    "Rainfall_mm": rainfall.round(2),
    "Soil_Type": soil_type,
    "Crop_Type": crop_type,
    "Area_Hectares": area_hectares.round(2),
    "Yield_tonnes_per_hectare": yield_tonnes_per_hectare.round(3),
})

out_path = "data/crop_yield_sample.csv"
df.to_csv(out_path, index=False)
print(f"Wrote {len(df)} rows to {out_path}")
print(df.head())
print(df.describe(include="all").T)
