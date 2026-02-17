"""
Intervention simulation: predict AQI under different policy scenarios.
Example use case from project spec.
"""
import argparse
import os
import sys
import numpy as np
import joblib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.aqi_calculator import CPCBAQICalculator
from src.data_preprocessing import DataPreprocessor
from src.model_evaluation import AQIModelEvaluator
from src.model_training import AQIModelTrainer
from src.openaq_client import (
    build_input_from_dataset,
    build_realtime_dataset,
    fetch_latest_measurements,
    fetch_locations,
    filter_locations_by_city,
    normalize_latest_by_location,
)


# Example input (from project spec)
EXAMPLE_INPUT = {
    'pm2_5': 180,
    'pm10': 250,
    'co': 1.1,
    'no2': 60,
    'o3': 45,
    'so2': 12,
    'nh3': 18,
    'no': 30,
    'wind_speed': 2.5,
    'humidity': 65,
}

# Intervention scenarios: (name, odd_even, crackers_ban, construction_halt)
SCENARIOS = [
    ('No policy', 0, 0, 0),
    ('Only odd-even', 1, 0, 0),
    ('Only crackers ban', 0, 1, 0),
    ('Only construction halt', 0, 0, 1),
    ('All combined', 1, 1, 1),
]

FEATURE_ORDER = [
    'pm2_5', 'pm10', 'co', 'no2', 'o3', 'so2', 'nh3', 'no',
    'wind_speed', 'humidity',
    'odd_even', 'crackers_ban', 'construction_halt',
]


def build_feature_vector(pollutants_env, odd_even, crackers_ban, construction_halt):
    """Build a single row feature vector in model order."""
    return np.array([[
        pollutants_env['pm2_5'],
        pollutants_env['pm10'],
        pollutants_env['co'],
        pollutants_env['no2'],
        pollutants_env['o3'],
        pollutants_env['so2'],
        pollutants_env['nh3'],
        pollutants_env['no'],
        pollutants_env['wind_speed'],
        pollutants_env['humidity'],
        odd_even,
        crackers_ban,
        construction_halt,
    ]], dtype=np.float64)


def run_intervention_simulation(
    model_path='models/aqi_model.pkl',
    scaler_path='models/scaler.pkl',
    input_dict=None,
):
    if input_dict is None:
        input_dict = EXAMPLE_INPUT.copy()

    if not os.path.isfile(model_path):
        print(f"Model not found: {model_path}")
        print("Run main.py first to train and save the model.")
        return

    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)

    print("=" * 60)
    print("INTERVENTION SIMULATION - Delhi AQI")
    print("=" * 60)
    print("\nInput (environmental):")
    for k, v in input_dict.items():
        print(f"  {k}: {v}")
    print("\nScenarios and predicted AQI:")
    print("-" * 50)

    results = []
    for name, oe, cr, ch in SCENARIOS:
        X = build_feature_vector(input_dict, oe, cr, ch)
        X_scaled = scaler.transform(X)
        aqi = model.predict(X_scaled)[0]
        aqi = max(0, min(500, round(aqi, 1)))
        results.append((name, aqi))
        print(f"  {name:25s} -> AQI = {aqi:.1f}")

    best = min(results, key=lambda x: x[1])
    print("-" * 50)
    print(f"\nMost effective: {best[0]} (lowest AQI = {best[1]:.1f})")
    print("=" * 60)

    return results


def _run_openaq_pipeline(
    api_key,
    city,
    coordinates,
    radius,
    location_limit,
    latest_limit,
    wind_speed,
    humidity,
    augmentation_per_location,
    retrain,
    model_type,
    debug,
    model_path,
    scaler_path,
    data_path,
):
    locations = fetch_locations(
        api_key=api_key,
        coordinates=coordinates,
        radius=radius,
        limit=location_limit,
        page=1,
    )
    print(f"OpenAQ locations (coordinates): {len(locations)}")
    if debug and locations:
        print(f"OpenAQ sample location: {locations[0]}")
    if not locations:
        print("No locations from coordinates. Trying country ISO filter...")
        locations = fetch_locations(
            api_key=api_key,
            iso="IN",
            limit=location_limit * 5,
            page=1,
        )
        locations = filter_locations_by_city(locations, city)
        print(f"OpenAQ locations (ISO filter): {len(locations)}")

    results = fetch_latest_measurements(
        api_key=api_key,
        locations=locations,
        latest_limit=latest_limit,
    )
    print(f"OpenAQ latest measurements: {len(results)}")
    if results:
        sample_params = []
        for item in results:
            param = item.get("parameter")
            if isinstance(param, dict):
                param = param.get("name") or param.get("id")
            if param is not None:
                sample_params.append(str(param))
        unique_params = sorted(set(sample_params))
        if unique_params and debug:
            preview = ", ".join(unique_params[:10])
            print(f"OpenAQ parameters (sample): {preview}")
    location_rows = normalize_latest_by_location(results)

    if not location_rows:
        print("No OpenAQ measurements found for the requested city.")
        return None

    df = build_realtime_dataset(
        location_rows,
        wind_speed=wind_speed,
        humidity=humidity,
        augmentation_per_location=augmentation_per_location,
    )
    df = df.drop(columns=["location", "datetime_utc"], errors="ignore")
    df = CPCBAQICalculator.calculate_aqi_from_dataframe(df)
    df.to_csv(data_path, index=False)

    print(f"OpenAQ dataset saved to {data_path} (rows: {len(df)})")

    if retrain:
        print("\nRetraining model on OpenAQ data...")
        preprocessor = DataPreprocessor()
        X_train, X_test, y_train, y_test, _ = preprocessor.preprocess_full_pipeline(data_path)
        preprocessor.save_scaler(scaler_path)

        trainer = AQIModelTrainer(model_type=model_type)
        trainer.create_model()
        trainer.train(X_train, y_train)
        trainer.save_model(model_path)

        evaluator = AQIModelEvaluator()
        evaluator.evaluate_model(trainer.model, X_test, y_test)

    return build_input_from_dataset(df)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run AQI intervention simulation.")
    parser.add_argument("--use-openaq", action="store_true", help="Use OpenAQ real-time data")
    parser.add_argument("--api-key", default=None, help="OpenAQ API key")
    parser.add_argument("--city", default="Delhi", help="City name for OpenAQ labeling")
    parser.add_argument(
        "--coordinates",
        default="28.6139,77.2090",
        help="Latitude,longitude for OpenAQ location search",
    )
    parser.add_argument("--radius", type=int, default=25000, help="Search radius in meters")
    parser.add_argument("--location-limit", type=int, default=10, help="Max locations to query")
    parser.add_argument("--latest-limit", type=int, default=50, help="Max latest rows per location")
    parser.add_argument("--wind-speed", type=float, default=2.5, help="Wind speed fallback (m/s)")
    parser.add_argument("--humidity", type=float, default=65.0, help="Humidity fallback (percent)")
    parser.add_argument(
        "--augmentation",
        type=int,
        default=4,
        help="Intervention variants per location",
    )
    parser.add_argument("--retrain", action="store_true", help="Retrain model on OpenAQ data")
    parser.add_argument("--model-type", default="random_forest", help="Model type for retrain")
    parser.add_argument("--debug-openaq", action="store_true", help="Log OpenAQ debug details")
    args = parser.parse_args()

    input_dict = None
    model_path = "models/aqi_model.pkl"
    scaler_path = "models/scaler.pkl"
    data_path = f"data/openaq_{args.city.lower().replace(' ', '_')}_latest.csv"

    if args.use_openaq:
        api_key = args.api_key or os.getenv("OPENAQ_API_KEY")
        if not api_key:
            print("OpenAQ API key not found. Set OPENAQ_API_KEY or pass --api-key.")
            sys.exit(1)

        input_dict = _run_openaq_pipeline(
            api_key=api_key,
            city=args.city,
            coordinates=args.coordinates,
            radius=args.radius,
            location_limit=args.location_limit,
            latest_limit=args.latest_limit,
            wind_speed=args.wind_speed,
            humidity=args.humidity,
            augmentation_per_location=args.augmentation,
            retrain=args.retrain,
            model_type=args.model_type,
            debug=args.debug_openaq,
            model_path=model_path,
            scaler_path=scaler_path,
            data_path=data_path,
        )

    run_intervention_simulation(
        model_path=model_path,
        scaler_path=scaler_path,
        input_dict=input_dict,
    )
