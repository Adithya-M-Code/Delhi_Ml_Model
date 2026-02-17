import numpy as np
import pandas as pd

class CPCBAQICalculator:
    """
    Calculates Air Quality Index (AQI) using CPCB (India) formula.
    
    CPCB AQI Breakpoints and Formulas:
    - PM2.5 (24-hr): 0-30: Good, 31-60: Satisfactory, 61-90: Moderate, 
                      91-120: Poor, 121-250: Very Poor, 251-350: Severe, >350: Severe+
    - PM10 (24-hr): 0-50: Good, 51-100: Satisfactory, 101-250: Moderate,
                     251-350: Poor, 351-430: Very Poor, 431-530: Severe, >530: Severe+
    - CO (8-hr): 0-1.0: Good, 1.1-2.0: Satisfactory, 2.1-10.0: Moderate,
                 10.1-17.0: Poor, 17.1-34: Very Poor, >34: Severe
    - NO2 (1-hr): 0-40: Good, 41-80: Satisfactory, 81-180: Moderate,
                  181-280: Poor, 281-400: Very Poor, >400: Severe
    - O3 (1-hr): 0-50: Good, 51-100: Satisfactory, 101-168: Moderate,
                 169-208: Poor, 209-748: Very Poor, >748: Severe
    - SO2 (24-hr): 0-40: Good, 41-80: Satisfactory, 81-380: Moderate,
                   381-800: Poor, 801-1600: Very Poor, >1600: Severe
    - NH3 (24-hr): 0-200: Good, 201-400: Satisfactory, 401-800: Moderate,
                   801-1200: Poor, 1201-1800: Very Poor, >1800: Severe
    - NO (1-hr): Similar to NO2
    """

    # AQI breakpoint ranges (CPCB standards). len(aqi) must equal len(breaks).
    AQI_BREAKPOINTS = {
        'pm2_5': {
            'breaks': [0, 31, 61, 91, 121, 251, 351, 500],
            'aqi': [0, 50, 100, 200, 300, 400, 500, 500]
        },
        'pm10': {
            'breaks': [0, 51, 101, 251, 351, 431, 531, 600],
            'aqi': [0, 50, 100, 200, 300, 400, 500, 500]
        },
        'co': {
            'breaks': [0, 1.1, 2.1, 10.1, 17.1, 34, 50],
            'aqi': [0, 50, 100, 200, 300, 400, 500]
        },
        'no2': {
            'breaks': [0, 41, 81, 181, 281, 401, 600],
            'aqi': [0, 50, 100, 200, 300, 400, 500]
        },
        'o3': {
            'breaks': [0, 51, 101, 169, 209, 749, 1000],
            'aqi': [0, 50, 100, 200, 300, 400, 500]
        },
        'so2': {
            'breaks': [0, 41, 81, 381, 801, 1601, 2500],
            'aqi': [0, 50, 100, 200, 300, 400, 500]
        },
        'nh3': {
            'breaks': [0, 201, 401, 801, 1201, 1801, 3000],
            'aqi': [0, 50, 100, 200, 300, 400, 500]
        },
        'no': {
            'breaks': [0, 41, 81, 181, 281, 401, 600],
            'aqi': [0, 50, 100, 200, 300, 400, 500]
        }
    }

    # Sub-index calculation time periods
    SUBINDEX_TIME_PERIODS = {
        'pm2_5': '24-hour',
        'pm10': '24-hour',
        'co': '8-hour',
        'no2': '1-hour',
        'o3': '1-hour',
        'so2': '24-hour',
        'nh3': '24-hour',
        'no': '1-hour'
    }

    @staticmethod
    def calculate_subindex(concentration, pollutant):
        """
        Calculate sub-index for a single pollutant.
        
        Args:
            concentration: Pollutant concentration
            pollutant: Pollutant name
            
        Returns:
            Sub-index value
        """
        if pollutant not in CPCBAQICalculator.AQI_BREAKPOINTS:
            return 0
        
        breaks = CPCBAQICalculator.AQI_BREAKPOINTS[pollutant]['breaks']
        aqi_vals = CPCBAQICalculator.AQI_BREAKPOINTS[pollutant]['aqi']
        
        # Handle edge cases
        if concentration <= 0:
            return 0
        
        # Find the appropriate breakpoint range
        for i in range(len(breaks) - 1):
            if breaks[i] <= concentration <= breaks[i + 1]:
                # Linear interpolation formula
                subindex = ((aqi_vals[i + 1] - aqi_vals[i]) / (breaks[i + 1] - breaks[i])) * \
                           (concentration - breaks[i]) + aqi_vals[i]
                return round(subindex)
        
        # If concentration exceeds all breakpoints
        return aqi_vals[-1]

    @staticmethod
    def calculate_aqi(row):
        """
        Calculate overall AQI from pollutant concentrations.
        
        Args:
            row: Dictionary or DataFrame row with pollutant concentrations
            
        Returns:
            Overall AQI value (maximum of all sub-indices)
        """
        pollutants = ['pm2_5', 'pm10', 'co', 'no2', 'o3', 'so2', 'nh3', 'no']
        
        sub_indices = []
        for pollutant in pollutants:
            if pollutant in row:
                concentration = row[pollutant]
                sub_index = CPCBAQICalculator.calculate_subindex(concentration, pollutant)
                sub_indices.append(sub_index)
        
        # AQI is the maximum sub-index
        return max(sub_indices)

    @staticmethod
    def get_aqi_category(aqi):
        """
        Get AQI category label.
        
        Args:
            aqi: AQI value
            
        Returns:
            Category label string
        """
        if aqi <= 50:
            return "Good"
        elif aqi <= 100:
            return "Satisfactory"
        elif aqi <= 200:
            return "Moderate"
        elif aqi <= 300:
            return "Poor"
        elif aqi <= 400:
            return "Very Poor"
        elif aqi <= 500:
            return "Severe"
        else:
            return "Severe+"

    @staticmethod
    def calculate_aqi_from_dataframe(df):
        """
        Calculate AQI for entire DataFrame.
        
        Args:
            df: DataFrame with pollutant concentrations
            
        Returns:
            DataFrame with added AQI column
        """
        df = df.copy()
        df['AQI'] = df.apply(CPCBAQICalculator.calculate_aqi, axis=1)
        df['AQI_Category'] = df['AQI'].apply(CPCBAQICalculator.get_aqi_category)
        return df


def calculate_aqi_targets(input_path='data/delhi_aqi_data.csv', output_path='data/delhi_aqi_data.csv'):
    """
    Main function to calculate AQI targets and save the dataset.
    """
    # Read data
    df = pd.read_csv(input_path)
    print(f"Loaded data with shape: {df.shape}")
    
    # Calculate AQI
    df = CPCBAQICalculator.calculate_aqi_from_dataframe(df)
    
    # Save updated data
    df.to_csv(output_path, index=False)
    print(f"AQI calculated and saved to {output_path}")
    
    # Print AQI statistics
    print("\nAQI Statistics:")
    print(df['AQI'].describe())
    print("\nAQI Category Distribution:")
    print(df['AQI_Category'].value_counts())
    
    return df


if __name__ == "__main__":
    # Test with sample data
    test_data = {
        'pm2_5': 180,
        'pm10': 250,
        'co': 1.1,
        'no2': 60,
        'o3': 45,
        'so2': 12,
        'nh3': 18,
        'no': 30
    }
    
    aqi = CPCBAQICalculator.calculate_aqi(test_data)
    category = CPCBAQICalculator.get_aqi_category(aqi)
    
    print(f"Test Data: {test_data}")
    print(f"Calculated AQI: {aqi}")
    print(f"AQI Category: {category}")
