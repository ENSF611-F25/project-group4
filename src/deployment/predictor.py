import pandas as pd
import numpy as np


class HousePricePredictor:
    """Production-ready predictor for house prices"""
    
    def __init__(self, model, scaler, feature_engineer):
        """
        Initialize predictor with trained model and preprocessing components
        
        Args:
            model: Trained model object
            scaler: Fitted StandardScaler
            feature_engineer: FeatureEngineer instance
        """
        self.model = model
        self.scaler = scaler
        self.feature_engineer = feature_engineer
        
    def predict(self, features_dict):
        """
        Predict house price for given features
        
        Args:
            features_dict: Dictionary with keys:
                - MedInc: Median income
                - HouseAge: House age
                - AveRooms: Average rooms
                - AveBedrms: Average bedrooms
                - Population: Population
                - AveOccup: Average occupancy
                - Latitude: Latitude
                - Longitude: Longitude
                
        Returns:
            float: Predicted price in dollars
        """
        # Create DataFrame
        input_df = pd.DataFrame([features_dict])
        
        # Feature engineering
        input_df = self.feature_engineer.create_features(input_df)
        
        # Scale features
        input_scaled = self.scaler.transform(input_df)
        
        # Predict
        prediction = self.model.predict(input_scaled)
        
        # Handle neural network output
        if len(prediction.shape) > 1:
            prediction = prediction.flatten()
        
        # Convert to dollars
        predicted_price = prediction[0] * 100000
        
        return predicted_price
    
    def predict_batch(self, features_list):
        """
        Predict prices for multiple houses
        
        Args:
            features_list: List of feature dictionaries
            
        Returns:
            list: List of predicted prices
        """
        predictions = []
        for features in features_list:
            pred = self.predict(features)
            predictions.append(pred)
        
        return predictions
    
    def get_prediction_details(self, features_dict):
        """
        Get detailed prediction with confidence intervals (if applicable)
        
        Args:
            features_dict: Dictionary of features
            
        Returns:
            dict: Prediction details
        """
        prediction = self.predict(features_dict)
        
        details = {
            'predicted_price': prediction,
            'model_name': self.model.name,
            'input_features': features_dict
        }
        
        return details