import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random

class DelhiAQIDataGenerator:
    """
    Generates synthetic Delhi air quality data with realistic patterns
    and intervention scenarios for ML model training.
    """

    def __init__(self, n_samples=10000):
        self.n_samples = n_samples

        # Delhi-specific pollutant concentration ranges (based on real data)
        self.pollutant_ranges = {
            'pm2_5': (10, 500),      # µg/m³
            'pm10': (20, 800),       # µg/m³
            'co': (0.1, 3.0),        # mg/m³
            'no2': (5, 120),         # µg/m³
            'o3': (5, 150),          # µg/m³
            'so2': (2, 80),          # µg/m³
            'nh3': (1, 50),          # µg/m³
            'no': (1, 80)            # µg/m³
        }

        # Environmental conditions
        self.env_ranges = {
            'wind_speed': (0.5, 8.0),  # m/s
            'humidity': (20, 90)       # %
        }

    def generate_seasonal_pattern(self, date):
        """Generate seasonal pollution patterns for Delhi"""
        month = date.month
        day = date.day

        # Winter (Dec-Feb): High pollution
        if month in [12, 1, 2]:
            base_multiplier = np.random.uniform(1.5, 2.5)
        # Summer (Mar-May): Moderate pollution
        elif month in [3, 4, 5]:
            base_multiplier = np.random.uniform(1.0, 1.8)
        # Monsoon (Jun-Sep): Lower pollution
        elif month in [6, 7, 8, 9]:
            base_multiplier = np.random.uniform(0.6, 1.2)
        # Autumn (Oct-Nov): Moderate to high
        else:
            base_multiplier = np.random.uniform(1.2, 2.0)

        # Diwali effect (around Nov 4-14)
        if month == 11 and 4 <= day <= 14:
            base_multiplier *= np.random.uniform(2.0, 4.0)

        return base_multiplier

    def generate_intervention_effects(self, interventions):
        """Calculate pollution reduction based on interventions"""
        reduction_factors = {
            'odd_even': np.random.uniform(0.85, 0.95),      # 5-15% reduction
            'crackers_ban': np.random.uniform(0.70, 0.90),  # 10-30% reduction
            'construction_halt': np.random.uniform(0.80, 0.95)  # 5-20% reduction
        }

        combined_factor = 1.0
        for intervention, active in interventions.items():
            if active:
                combined_factor *= reduction_factors[intervention]

        return combined_factor

    def generate_pollutant_data(self, base_concentrations, intervention_factor):
        """Generate pollutant concentrations with realistic correlations"""
        # Apply intervention effects
        adjusted_concentrations = {}
        for pollutant, base_val in base_concentrations.items():
            adjusted_concentrations[pollutant] = base_val * intervention_factor

            # Add some random noise
            noise_factor = np.random.normal(1.0, 0.1)
            adjusted_concentrations[pollutant] *= noise_factor

            # Ensure minimum values
            adjusted_concentrations[pollutant] = max(adjusted_concentrations[pollutant], 0.1)

        return adjusted_concentrations

    def generate_sample(self, date):
        """Generate a single data sample"""
        # Generate interventions randomly
        interventions = {
            'odd_even': random.choice([0, 1]),
            'crackers_ban': random.choice([0, 1]),
            'construction_halt': random.choice([0, 1])
        }

        # Calculate intervention effect
        intervention_factor = self.generate_intervention_effects(interventions)

        # Generate base pollutant concentrations
        base_concentrations = {}
        seasonal_factor = self.generate_seasonal_pattern(date)

        for pollutant, (min_val, max_val) in self.pollutant_ranges.items():
            # Generate base concentration with seasonal variation
            base_val = np.random.uniform(min_val, max_val) * seasonal_factor
            base_concentrations[pollutant] = base_val

        # Apply intervention effects
        final_concentrations = self.generate_pollutant_data(base_concentrations, intervention_factor)

        # Generate environmental conditions
        wind_speed = np.random.uniform(*self.env_ranges['wind_speed'])
        humidity = np.random.uniform(*self.env_ranges['humidity'])

        # Wind effect on pollution dispersion
        wind_factor = max(0.5, 1.0 - (wind_speed - 2.0) * 0.1)
        for pollutant in final_concentrations:
            final_concentrations[pollutant] *= wind_factor

        return {
            **final_concentrations,
            'wind_speed': wind_speed,
            'humidity': humidity,
            **interventions
        }

    def generate_dataset(self):
        """Generate complete dataset"""
        print(f"Generating {self.n_samples} synthetic Delhi air quality samples...")

        data = []
        start_date = datetime(2023, 1, 1)

        for i in range(self.n_samples):
            date = start_date + timedelta(days=np.random.randint(0, 365))
            sample = self.generate_sample(date)
            sample['date'] = date.strftime('%Y-%m-%d')
            data.append(sample)

            if (i + 1) % 1000 == 0:
                print(f"Generated {i + 1}/{self.n_samples} samples...")

        df = pd.DataFrame(data)
        return df

def generate_data(n_samples=10000, output_path='data/delhi_aqi_data.csv'):
    """Main function to generate and save synthetic data"""
    generator = DelhiAQIDataGenerator(n_samples)
    df = generator.generate_dataset()

    # Save to CSV
    df.to_csv(output_path, index=False)
    print(f"Dataset saved to {output_path}")
    print(f"Dataset shape: {df.shape}")
    print("\nSample data:")
    print(df.head())

    return df

if __name__ == "__main__":
    generate_data()
