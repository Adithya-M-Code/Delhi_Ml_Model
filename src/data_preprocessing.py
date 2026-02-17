import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

class DataPreprocessor:
    """
    Handles data preprocessing for the AQI prediction model.
    """

    def __init__(self):
        self.scaler = StandardScaler()
        self.feature_columns = [
            'pm2_5', 'pm10', 'co', 'no2', 'o3', 'so2', 'nh3', 'no',
            'wind_speed', 'humidity',
            'odd_even', 'crackers_ban', 'construction_halt'
        ]
        self.target_column = 'AQI'

    def load_data(self, filepath):
        """Load dataset from CSV file"""
        df = pd.read_csv(filepath)
        print(f"Loaded dataset with shape: {df.shape}")
        return df

    def validate_data(self, df):
        """
        Validate and clean the dataset.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Cleaned DataFrame
        """
        print("\nData Validation:")
        print(f"  - Total rows: {len(df)}")
        print(f"  - Missing values: {df.isnull().sum().sum()}")
        
        # Check for required columns
        missing_cols = set(self.feature_columns + [self.target_column]) - set(df.columns)
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        # Handle missing values
        df = df.dropna()
        print(f"  - Rows after cleaning: {len(df)}")
        
        # Check for negative values in pollutant columns
        for col in self.feature_columns:
            if col in df.columns:
                negative_count = (df[col] < 0).sum()
                if negative_count > 0:
                    print(f"  - Warning: {negative_count} negative values in {col}")
                    df = df[df[col] >= 0]
        
        print(f"  - Final rows: {len(df)}")
        
        return df

    def get_features_and_target(self, df):
        """
        Extract features and target from DataFrame.
        
        Args:
            df: Input DataFrame
            
        Returns:
            X: Feature matrix
            y: Target vector
        """
        X = df[self.feature_columns].values
        y = df[self.target_column].values
        
        print(f"\nFeature matrix shape: {X.shape}")
        print(f"Target vector shape: {y.shape}")
        
        return X, y

    def split_data(self, X, y, test_size=0.2, random_state=42):
        """
        Split data into training and testing sets.
        
        Args:
            X: Feature matrix
            y: Target vector
            test_size: Proportion of test set
            random_state: Random seed
            
        Returns:
            X_train, X_test, y_train, y_test
        """
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        print(f"\nData Split:")
        print(f"  - Training samples: {len(X_train)}")
        print(f"  - Testing samples: {len(X_test)}")
        
        return X_train, X_test, y_train, y_test

    def scale_features(self, X_train, X_test):
        """
        Scale features using StandardScaler.
        
        Args:
            X_train: Training features
            X_test: Test features
            
        Returns:
            Scaled X_train and X_test
        """
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        print("\nFeatures scaled using StandardScaler")
        
        return X_train_scaled, X_test_scaled

    def preprocess_full_pipeline(self, filepath):
        """
        Complete preprocessing pipeline.
        
        Args:
            filepath: Path to CSV data file
            
        Returns:
            X_train, X_test, y_train, y_test, scaler
        """
        # Load data
        df = self.load_data(filepath)
        
        # Validate and clean
        df = self.validate_data(df)
        
        # Get features and target
        X, y = self.get_features_and_target(df)
        
        # Split data
        X_train, X_test, y_train, y_test = self.split_data(X, y)
        
        # Scale features
        X_train_scaled, X_test_scaled = self.scale_features(X_train, X_test)
        
        return X_train_scaled, X_test_scaled, y_train, y_test, self.scaler

    def get_feature_importance_names(self):
        """Get feature names for importance analysis"""
        return self.feature_columns

    def save_scaler(self, filepath):
        """Save the scaler for later use"""
        joblib.dump(self.scaler, filepath)
        print(f"Scaler saved to {filepath}")

    def load_scaler(self, filepath):
        """Load a pre-trained scaler"""
        self.scaler = joblib.load(filepath)
        return self.scaler


def preprocess_data(input_path='data/delhi_aqi_data.csv'):
    """
    Main function to run the preprocessing pipeline.
    """
    preprocessor = DataPreprocessor()
    X_train, X_test, y_train, y_test, scaler = preprocessor.preprocess_full_pipeline(input_path)
    
    # Save scaler for later use
    preprocessor.save_scaler('models/scaler.pkl')
    
    return X_train, X_test, y_train, y_test, preprocessor


if __name__ == "__main__":
    # Test the preprocessor
    print("Testing DataPreprocessor...")
    
    # Create sample data for testing
    sample_data = pd.DataFrame({
        'pm2_5': [100, 150, 200],
        'pm10': [200, 250, 300],
        'co': [1.0, 1.5, 2.0],
        'no2': [50, 60, 70],
        'o3': [40, 50, 60],
        'so2': [10, 15, 20],
        'nh3': [20, 25, 30],
        'no': [25, 30, 35],
        'wind_speed': [3.0, 4.0, 5.0],
        'humidity': [60, 65, 70],
        'odd_even': [0, 1, 0],
        'crackers_ban': [1, 0, 1],
        'construction_halt': [0, 1, 0],
        'AQI': [150, 200, 250]
    })
    
    preprocessor = DataPreprocessor()
    X, y = preprocessor.get_features_and_target(sample_data)
    print(f"Features shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    print("Test completed successfully!")
