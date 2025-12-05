from abc import ABC, abstractmethod
import numpy as np
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error


class BaseModel(ABC):
    """Abstract base class for all models"""
    
    def __init__(self, name):
        self.name = name
        self.model = None
        self.is_trained = False
        
    @abstractmethod
    def build(self):
        """Build the model"""
        pass
    
    @abstractmethod
    def train(self, X_train, y_train, X_val, y_val):
        """Train the model"""
        pass
    
    def predict(self, X):
        """Make predictions"""
        if not self.is_trained:
            raise ValueError(f"{self.name} is not trained yet!")
        return self.model.predict(X)
    
    def evaluate(self, X, y):
        """
        Evaluate model performance
        
        Args:
            X: Feature matrix
            y: True target values
            
        Returns:
            dict: Dictionary of evaluation metrics
        """
        predictions = self.predict(X)
        
        # Handle neural network predictions
        if len(predictions.shape) > 1:
            predictions = predictions.flatten()
        
        metrics = {
            'r2': r2_score(y, predictions),
            'rmse': np.sqrt(mean_squared_error(y, predictions)),
            'mae': mean_absolute_error(y, predictions),
            'mape': np.mean(np.abs((y - predictions) / y)) * 100
        }
        
        return metrics
    
    def get_model(self):
        """Return the trained model"""
        return self.model