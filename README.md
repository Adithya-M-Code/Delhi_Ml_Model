# Machine Learning Model for Policy Intervention Impact on Delhi Air Quality

## Project Overview
This project builds an ML model to predict Delhi's Air Quality Index (AQI) using multi-pollutant atmospheric data and simulates how policy interventions affect pollution levels.

## Project Structure
```
ML_Model/
├── data/
│   └── delhi_aqi_data.csv          # Generated synthetic dataset
├── models/
│   ├── aqi_model.pkl               # Trained model
│   └── scaler.pkl                  # Feature scaler (for inference)
├── src/
│   ├── __init__.py
│   ├── data_generator.py           # Synthetic data generation
│   ├── aqi_calculator.py           # CPCB AQI calculation
│   ├── data_preprocessing.py       # Data preprocessing
│   ├── model_training.py           # Model training
│   └── model_evaluation.py        # Model evaluation
├── main.py                         # Train model (full pipeline)
├── predict_interventions.py        # Run intervention simulation
├── requirements.txt                # Dependencies
└── README.md                       # This file
```

## Features
- Realistic synthetic Delhi air quality data generation
- CPCB (India) AQI calculation formula
- Multiple ML algorithms: Random Forest, Gradient Boosting, XGBoost
- Policy intervention simulation (odd-even, crackers ban, construction halt)
- Evaluation metrics: MAE, RMSE, R² Score

---

## How to Run the Model

### 1. Install dependencies
From the project root (`ML_Model`):
```bash
pip install -r requirements.txt
```

### 2. Train the model (generate data, train, evaluate, save)
```bash
python main.py
```
This will:
- Generate 10,000 synthetic samples and save `data/delhi_aqi_data.csv`
- Compute AQI using the CPCB formula
- Preprocess, split (80/20), and scale features
- Train a Random Forest regressor and save `models/aqi_model.pkl` and `models/scaler.pkl`
- Print evaluation metrics on the test set

### 3. Run intervention simulation (test predictions)
After training, run:
```bash
python predict_interventions.py
```
This loads the saved model and scaler, uses the example environmental input from the spec, and predicts AQI for five policy scenarios (no policy, only odd-even, only crackers ban, only construction halt, all combined), then reports the most effective scenario.

---

## Expected Output

### From `python main.py`
```
============================================================
DELHI AQI ML PIPELINE
============================================================

[1/5] Generating synthetic Delhi air quality data...
Generating 10000 synthetic Delhi air quality samples...
...

[2/5] Calculating AQI from pollutant concentrations (CPCB)...
      Data saved to data/delhi_aqi_data.csv (shape: (10000, 16))

[3/5] Preprocessing...
...
  - Training samples: 8000
  - Testing samples: 2000

[4/5] Training model...
  - Training completed in ~1–2 seconds
Model saved to models/aqi_model.pkl

[5/5] Evaluating...
==================================================
MODEL EVALUATION METRICS
==================================================
  MAE:  <value>
  RMSE: <value>
  R2:   <value>
============================================================
Pipeline complete. Run predict_interventions.py for simulation.
============================================================
```

### From `python predict_interventions.py`
```
============================================================
INTERVENTION SIMULATION - Delhi AQI
============================================================

Input (environmental):
  pm2_5: 180
  pm10: 250
  co: 1.1
  no2: 60
  o3: 45
  so2: 12
  nh3: 18
  no: 30
  wind_speed: 2.5
  humidity: 65

Scenarios and predicted AQI:
--------------------------------------------------
  No policy                 -> AQI = ...
  Only odd-even             -> AQI = ...
  Only crackers ban         -> AQI = ...
  Only construction halt    -> AQI = ...
  All combined              -> AQI = ...
--------------------------------------------------

Most effective: <scenario> (lowest AQI = ...)
============================================================
```

---

## Model Input
`[pm2_5, pm10, co, no2, o3, so2, nh3, no, wind_speed, humidity, odd_even, crackers_ban, construction_halt]`

## Model Output
Predicted AQI value (single number).

## Evaluation Metrics
- **MAE** – Mean Absolute Error  
- **RMSE** – Root Mean Squared Error  
- **R²** – Coefficient of determination
