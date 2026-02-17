"""
Machine Learning Model for Policy Intervention Impact on Delhi Air Quality
Main pipeline: generate data -> compute AQI -> preprocess -> train -> evaluate -> save
"""
import os
import sys

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_generator import DelhiAQIDataGenerator
from src.aqi_calculator import CPCBAQICalculator
from src.data_preprocessing import DataPreprocessor
from src.model_training import AQIModelTrainer
from src.model_evaluation import AQIModelEvaluator


def ensure_dirs():
    """Create data, models, and plots directories if they don't exist."""
    for d in ['data', 'models', 'plots']:
        os.makedirs(d, exist_ok=True)


def run_pipeline(
    n_samples=10000,
    data_path='data/delhi_aqi_data.csv',
    model_type='random_forest',
    model_path='models/aqi_model.pkl',
    scaler_path='models/scaler.pkl',
):
    ensure_dirs()

    print("=" * 60)
    print("DELHI AQI ML PIPELINE")
    print("=" * 60)

    # 1. Generate synthetic data
    print("\n[1/5] Generating synthetic Delhi air quality data...")
    generator = DelhiAQIDataGenerator(n_samples=n_samples)
    df = generator.generate_dataset()

    # 2. Calculate AQI using CPCB formula
    print("\n[2/5] Calculating AQI from pollutant concentrations (CPCB)...")
    df = CPCBAQICalculator.calculate_aqi_from_dataframe(df)
    df.to_csv(data_path, index=False)
    print(f"      Data saved to {data_path} (shape: {df.shape})")

    # 3. Preprocess
    print("\n[3/5] Preprocessing...")
    preprocessor = DataPreprocessor()
    X_train, X_test, y_train, y_test, _ = preprocessor.preprocess_full_pipeline(data_path)
    preprocessor.save_scaler(scaler_path)

    # 4. Train
    print("\n[4/5] Training model...")
    trainer = AQIModelTrainer(model_type=model_type)
    trainer.create_model()
    trainer.train(X_train, y_train)
    trainer.save_model(model_path)

    # 5. Evaluate (MAE, RMSE, R²)
    print("\n[5/5] Evaluating...")
    evaluator = AQIModelEvaluator()
    metrics = evaluator.evaluate_model(trainer.model, X_test, y_test)
    print(f"      MAE:  {metrics['MAE']:.4f}")
    print(f"      RMSE: {metrics['RMSE']:.4f}")
    print(f"      R²:   {metrics['R2']:.4f}")

    print("\n" + "=" * 60)
    print("Pipeline complete. Run predict_interventions.py for simulation.")
    print("=" * 60)

    return trainer, preprocessor, metrics


if __name__ == "__main__":
    run_pipeline(
        n_samples=10000,
        model_type='random_forest',
    )
