import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


class DataPreprocessor:
    """Handles data preprocessing including outlier removal and scaling"""
    
    def __init__(self, config):
        self.config = config
        self.scaler = StandardScaler()
        self.outliers_removed = 0
        
    def remove_outliers(self, df, columns=None, threshold=3):
        """
        Remove outliers using IQR method
        
        Args:
            df (pd.DataFrame): Input dataframe
            columns (list): Columns to check for outliers
            threshold (float): IQR multiplier threshold
            
        Returns:
            pd.DataFrame: Cleaned dataframe
        """
        if columns is None:
            columns = self.config.OUTLIER_COLUMNS
            
        df_clean = df.copy()
        original_size = len(df_clean)
        
        for col in columns:
            Q1 = df_clean[col].quantile(0.25)
            Q3 = df_clean[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - threshold * IQR
            upper = Q3 + threshold * IQR
            df_clean = df_clean[(df_clean[col] >= lower) & (df_clean[col] <= upper)]
        
        self.outliers_removed = original_size - len(df_clean)
        print(f"Removed {self.outliers_removed} outliers ({self.outliers_removed/original_size*100:.2f}%)")
        
        return df_clean
    
    def split_data(self, X, y):
        """
        Split data into train, validation, and test sets
        
        Args:
            X (pd.DataFrame): Features
            y (pd.Series): Target
            
        Returns:
            tuple: X_train, X_val, X_test, y_train, y_val, y_test
        """
        # First split: train and temp (val + test)
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, 
            test_size=(self.config.VAL_SIZE + self.config.TEST_SIZE),
            random_state=self.config.RANDOM_STATE
        )
        
        # Second split: validation and test
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp,
            test_size=0.5,
            random_state=self.config.RANDOM_STATE
        )
        
        print(f"Data split completed:")
        print(f"  Training set: {X_train.shape}")
        print(f"  Validation set: {X_val.shape}")
        print(f"  Test set: {X_test.shape}")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def scale_features(self, X_train, X_val, X_test):
        """
        Scale features using StandardScaler
        
        Args:
            X_train, X_val, X_test: Feature matrices
            
        Returns:
            tuple: Scaled feature matrices
        """
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)
        X_test_scaled = self.scaler.transform(X_test)
        
        print("Feature scaling completed")
        
        return X_train_scaled, X_val_scaled, X_test_scaled