# Crop Yield Prediction — PyCharm Project

Predicts crop yield (tonnes/hectare) from soil nutrients (N, P, K), soil pH,
weather (temperature, humidity, rainfall) and farm area, using a Keras
neural network, with a Streamlit GUI (`main.py`).

Dataset reference: *Crop yield Data with Soil And Weather Dataset*
(Kaggle — anshumish).

## Project layout
```
PyCharm Project/
├── assets/
│   ├── dataset/
│   │   ├── generate_dataset.py       # builds a representative sample dataset
│   │   └── crop_yield_sample.csv     # generated sample data (6000 rows)
│   ├── srs/
│   │   └── CropYieldPrediction_MuhammadJunaid_SRS.pdf
│   ├── notebook/
│   │   └── crop_yield_analysis.ipynb # EDA + preprocessing + training + evaluation
│   └── model/                        # trained artifacts
│       ├── train_model.py
│       ├── crop_yield_model.keras
│       ├── scaler.joblib
│       ├── soil_encoder.joblib
│       ├── crop_encoder.joblib
│       ├── feature_columns.json
│       ├── metrics.json
│       └── training_history.png
├── main.py             # Streamlit GUI (entry point)
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup
Open this folder as a project in PyCharm, then create/select an
interpreter and install dependencies:
```bash
pip install -r requirements.txt
```

## Run the GUI
From the project root:
```bash
streamlit run main.py
```

## Retrain the model
Either run the notebook (`assets/notebook/crop_yield_analysis.ipynb`) end
to end, or run the script directly:
```bash
cd assets/model
python train_model.py
```
To train on the real Kaggle dataset instead of the bundled representative
sample: download the CSV from Kaggle and save it as
`assets/dataset/crop_yield_raw.csv` — both the notebook and
`train_model.py` detect and use it automatically.

## Version control
This folder is a git repository (`git init` already run). Typical next
steps:
```bash
git add .
git commit -m "Initial commit: crop yield prediction project"
```
