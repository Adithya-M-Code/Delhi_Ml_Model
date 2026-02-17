import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

class AQIModelEvaluator:
    """
    Evaluates the performance of AQI prediction models.
    Provides comprehensive metrics and visualization.
    """

    def __init__(self):
        self.metrics = {}
        self.predictions = None

    def calculate_metrics(self, y_true, y_pred):
        """
        Calculate evaluation metrics.
        
        Args:
            y_true: True target values
            y_pred: Predicted values
            
        Returns:
            Dictionary of metrics
        """
        mae = mean_absolute_error(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_true, y_pred)
        
        # Additional metrics
        mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-10))) * 100
        
        self.metrics = {
            'MAE': mae,
            'MSE': mse,
            'RMSE': rmse,
            'R2': r2,
            'MAPE': mape
        }
        
        return self.metrics

    def print_metrics(self):
        """Print evaluation metrics in a formatted way"""
        print("\n" + "=" * 50)
        print("MODEL EVALUATION METRICS")
        print("=" * 50)
        
        if not self.metrics:
            print("No metrics calculated yet. Call calculate_metrics() first.")
            return
        
        for metric, value in self.metrics.items():
            print(f"  {metric}: {value:.4f}")
        
        print("=" * 50)

    def evaluate_model(self, model, X_test, y_test):
        """
        Complete model evaluation.
        
        Args:
            model: Trained model
            X_test: Test features
            y_test: Test targets
            
        Returns:
            Dictionary of metrics
        """
        print("\nEvaluating model...")
        
        # Make predictions
        self.predictions = model.predict(X_test)
        
        # Calculate metrics
        metrics = self.calculate_metrics(y_test, self.predictions)
        
        # Print metrics
        self.print_metrics()
        
        return metrics

    def get_predictions(self):
        """Get the predictions made during evaluation"""
        return self.predictions

    def plot_predictions(self, y_true, y_pred, save_path=None):
        """
        Plot actual vs predicted values.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            save_path: Optional path to save the plot
        """
        plt.figure(figsize=(10, 8))
        
        # Scatter plot
        plt.subplot(1, 1, 1)
        plt.scatter(y_true, y_pred, alpha=0.5, edgecolors='k', linewidths=0.5)
        
        # Perfect prediction line
        min_val = min(min(y_true), min(y_pred))
        max_val = max(max(y_true), max(y_pred))
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
        
        plt.xlabel('Actual AQI', fontsize=12)
        plt.ylabel('Predicted AQI', fontsize=12)
        plt.title('Actual vs Predicted AQI', fontsize=14)
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Plot saved to {save_path}")
        
        plt.close()

    def plot_residuals(self, y_true, y_pred, save_path=None):
        """
        Plot residual analysis.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            save_path: Optional path to save the plot
        """
        residuals = y_true - y_pred
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Residuals vs Predicted
        axes[0].scatter(y_pred, residuals, alpha=0.5, edgecolors='k', linewidths=0.5)
        axes[0].axhline(y=0, color='r', linestyle='--', lw=2)
        axes[0].set_xlabel('Predicted AQI', fontsize=12)
        axes[0].set_ylabel('Residuals', fontsize=12)
        axes[0].set_title('Residuals vs Predicted Values', fontsize=14)
        axes[0].grid(True, alpha=0.3)
        
        # Residual distribution
        axes[1].hist(residuals, bins=30, edgecolor='black', alpha=0.7)
        axes[1].axvline(x=0, color='r', linestyle='--', lw=2)
        axes[1].set_xlabel('Residuals', fontsize=12)
        axes[1].set_ylabel('Frequency', fontsize=12)
        axes[1].set_title('Distribution of Residuals', fontsize=14)
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Residual plot saved to {save_path}")
        
        plt.close()

    def plot_feature_importance(self, model, feature_names, save_path=None):
        """
        Plot feature importance for tree-based models.
        
        Args:
            model: Trained model
            feature_names: List of feature names
            save_path: Optional path to save the plot
        """
        if not hasattr(model, 'feature_importances_'):
            print("Model does not have feature_importances_ attribute")
            return
        
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        plt.figure(figsize=(12, 8))
        
        # Plot bar chart
        plt.bar(range(len(importances)), importances[indices], color='steelblue', edgecolor='black')
        plt.xticks(range(len(importances)), [feature_names[i] for i in indices], rotation=45, ha='right')
        plt.xlabel('Features', fontsize=12)
        plt.ylabel('Importance', fontsize=12)
        plt.title('Feature Importance', fontsize=14)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Feature importance plot saved to {save_path}")
        
        plt.close()
        
        # Print importance ranking
        print("\nFeature Importance Ranking:")
        for i, idx in enumerate(indices):
            print(f"  {i+1}. {feature_names[idx]}: {importances[idx]:.4f}")

    def generate_report(self, model, X_test, y_test, feature_names, output_path='evaluation_report.txt'):
        """
        Generate comprehensive evaluation report.
        
        Args:
            model: Trained model
            X_test: Test features
            y_test: Test targets
            feature_names: List of feature names
            output_path: Path to save the report
        """
        # Evaluate model
        metrics = self.evaluate_model(model, X_test, y_test)
        
        # Get predictions
        y_pred = self.get_predictions()
        
        # Generate plots
        self.plot_predictions(y_test, y_pred, save_path='plots/prediction_plot.png')
        self.plot_residuals(y_test, y_pred, save_path='plots/residual_plot.png')
        self.plot_feature_importance(model, feature_names, save_path='plots/feature_importance.png')
        
        # Save report to file
        with open(output_path, 'w') as f:
            f.write("=" * 60 + "\n")
            f.write("DELHI AQI PREDICTION MODEL - EVALUATION REPORT\n")
            f.write("=" * 60 + "\n\n")
            
            f.write("MODEL PERFORMANCE METRICS:\n")
            f.write("-" * 40 + "\n")
            for metric, value in metrics.items():
                f.write(f"  {metric}: {value:.4f}\n")
            
            f.write("\n" + "=" * 60 + "\n")
        
        print(f"\nEvaluation report saved to {output_path}")
        
        return metrics


def evaluate_model(model, X_test, y_test, feature_names=None):
    """
    Main function to evaluate an AQI model.
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: Test targets
        feature_names: Optional list of feature names
        
    Returns:
        Dictionary of evaluation metrics
    """
    evaluator = AQIModelEvaluator()
    metrics = evaluator.evaluate_model(model, X_test, y_test)
    
    if feature_names:
        evaluator.plot_feature_importance(model, feature_names, save_path='plots/feature_importance.png')
    
    return metrics


if __name__ == "__main__":
    # Test the evaluator
    print("Testing AQIModelEvaluator...")
    
    # Create sample data
    np.random.seed(42)
    y_true = np.random.rand(100) * 300 + 50
    y_pred = y_true + np.random.normal(0, 20, 100)
    
    evaluator = AQIModelEvaluator()
    metrics = evaluator.calculate_metrics(y_true, y_pred)
    
    print("\nTest metrics:")
    for metric, value in metrics.items():
        print(f"  {metric}: {value:.4f}")
    
    print("\nEvaluator test completed successfully!")
