import pandas as pd
import numpy as np


class FeatureEngineer:
    """Handles feature engineering and creation of new features"""
    
    def __init__(self):
        self.engineered_features = []
        
    def create_features(self, df):
        """
        Create engineered features from existing ones
        
        Args:
            df (pd.DataFrame): Input dataframe
            
        Returns:
            pd.DataFrame: DataFrame with new features added
        """
        df_copy = df.copy()
        
        # Rooms per household
        df_copy['rooms_per_household'] = df_copy['AveRooms'] / df_copy['AveBedrms']
        df_copy['rooms_per_household'] = df_copy['rooms_per_household'].replace([np.inf, -np.inf], np.nan)
        df_copy['rooms_per_household'].fillna(df_copy['rooms_per_household'].median(), inplace=True)
        
        # Bedrooms ratio
        df_copy['bedrooms_ratio'] = df_copy['AveBedrms'] / df_copy['AveRooms']
        df_copy['bedrooms_ratio'] = df_copy['bedrooms_ratio'].replace([np.inf, -np.inf], np.nan)
        df_copy['bedrooms_ratio'].fillna(df_copy['bedrooms_ratio'].median(), inplace=True)
        
        # Population density
        df_copy['population_density'] = df_copy['Population'] / df_copy['AveOccup']
        df_copy['population_density'] = df_copy['population_density'].replace([np.inf, -np.inf], np.nan)
        df_copy['population_density'].fillna(df_copy['population_density'].median(), inplace=True)
        
        self.engineered_features = ['rooms_per_household', 'bedrooms_ratio', 'population_density']
        
        print(f"Created {len(self.engineered_features)} engineered features")
        
        return df_copy
    
    def get_feature_names(self):
        """Return list of engineered feature names"""
        return self.engineered_features    