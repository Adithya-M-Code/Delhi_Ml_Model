import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
import joblib
import time

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False


class AQIModelTrainer:
    """
    Trains ML models for AQI prediction.
    Supports Random Forest, Gradient Boosting, and XGBoost.
    """

    def __init__(self, model_type='random_forest', **kwargs):
        """
        Initialize the model trainer.
        Args:
            model_type: 'random_forest', 'gradient_boosting', or 'xgboost'
            **kwargs: Model hyperparameters
        """
        self.model_type = model_type
        self.model = None
        self.training_time = 0
        self.model_params = kwargs

    def create_model(self):
        """Create the specified model instance"""
        p = self.model_params
        if self.model_type == 'random_forest':
            self.model = RandomForestRegressor(
                n_estimators=p.get('n_estimators', 100),
                max_depth=p.get('max_depth', 20),
                min_samples_split=p.get('min_samples_split', 2),
                min_samples_leaf=p.get('min_samples_leaf', 1),
                random_state=p.get('random_state', 42),
                n_jobs=-1
            )
        elif self.model_type == 'gradient_boosting':
            self.model = GradientBoostingRegressor(
                n_estimators=p.get('n_estimators', 100),
                max_depth=p.get('max_depth', 5),
                learning_rate=p.get('learning_rate', 0.1),
                min_samples_split=p.get('min_samples_split', 2),
                min_samples_leaf=p.get('min_samples_leaf', 1),
                random_state=p.get('random_state', 42)
            )
        elif self.model_type == 'xgboost':
            if not HAS_XGB:
                raise ImportError("XGBoost not installed. Install with: pip install xgboost")
            self.model = xgb.XGBRegressor(
                n_estimators=p.get('n_estimators', 100),
                max_depth=p.get('max_depth', 6),
                learning_rate=p.get('learning_rate', 0.1),
                random_state=p.get('random_state', 42),
                n_jobs=-1
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}. Use random_forest, gradient_boosting, or xgboost")

        print(f"Created {self.model_type} model")

    def train(self, X_train, y_train):
        """
        Train the model on the provided data.
        
        Args:
            X_train: Training features
            y_train: Training targets
            
        Returns:
            self: The trained model
        """
        print(f"\nTraining {self.model_type} model...")
        print(f"  - Training samples: {len(X_train)}")
        print(f"  - Features: {X_train.shape[1]}")

        start_time = time.time()
        self.model.fit(X_train, y_train)
        self.training_time = time.time() - start_time

        print(f"  - Training completed in {self.training_time:.2f} seconds")

        return self

    def predict(self, X):
        """
        Make predictions using the trained model.
        
        Args:
            X: Feature matrix
            
        Returns:
            Predictions array
        """
        if self.model is None:
            raise ValueError("Model not trained yet. Call train() first.")
        
        return self.model.predict(X)

    def get_feature_importance(self):
        """
        Get feature importance scores (for tree-based models).
        
        Returns:
            Array of feature importance scores
        """
        if hasattr(self.model, 'feature_importances_'):
            return self.model.feature_importances_
        elif hasattr(self.model, 'coef_'):
            return np.abs(self.model.coef_)
        else:
            return None

    def save_model(self, filepath):
        """Save the trained model to disk"""
        joblib.dump(self.model, filepath)
        print(f"Model saved to {filepath}")

    def load_model(self, filepath):
        """Load a pre-trained model from disk"""
        self.model = joblib.load(filepath)
        print(f"Model loaded from {filepath}")
        return self.model


def train_model(X_train, y_train, model_type='random_forest', save_path='models/aqi_model.pkl'):
    """
    Main function to train an AQI prediction model.
    
    Args:
        X_train: Training features
        y_train: Training targets
        model_type: Type of model to train
        save_path: Path to save the trained model
        
    Returns:
        Trained model
    """
    print("=" * 60)
    print("MODEL TRAINING")
    print("=" * 60)
    
    # Initialize trainer
    trainer = AQIModelTrainer(model_type=model_type)
    
    # Create and train model
    trainer.create_model()
    trainer.train(X_train, y_train)
    
    # Save model
    trainer.save_model(save_path)
    
    return trainer


def train_multiple_models(X_train, y_train):
    """
    Train and compare multiple model types.
    
    Args:
        X_train: Training features
        y_train: Training targets
        
    Returns:
        Dictionary of trained models and their performance metrics
    """
    print("\n" + "=" * 60)
    print("TRAINING MULTIPLE MODELS")
    print("=" * 60)
    
    models_to_train = [
        ('random_forest', 'models/aqi_model_rf.pkl'),
        ('gradient_boosting', 'models/aqi_model_gb.pkl'),
    ]
    
    results = {}
    
    for model_type, save_path in models_to_train:
        print(f"\n--- Training {model_type} ---")
        trainer = AQIModelTrainer(model_type=model_type)
        trainer.create_model()
        trainer.train(X_train, y_train)
        trainer.save_model(save_path)
        
        results[model_type] = {
            'trainer': trainer,
            'training_time': trainer.training_time
        }
    
    return results


if __name__ == "__main__":
    # Test the model trainer
    print("Testing ModelTrainer...")
    
    # Create sample data
    np.random.seed(42)
    X_train = np.random.rand(100, 13) * 100
    y_train = np.random.rand(100) * 300 + 50
    
    # Train a simple model
    trainer = AQIModelTrainer(model_type='random_forest', n_estimators=10)
    trainer.create_model()
    trainer.train(X_train, y_train)
    
    # Test prediction
    X_test = np.random.rand(5, 13) * 100
    predictions = trainer.predict(X_test)
    print(f"\nTest predictions: {predictions}")
    
    print("\nModel training test completed successfully!")
