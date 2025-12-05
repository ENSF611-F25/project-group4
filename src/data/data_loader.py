import pandas as pd
from sklearn.datasets import fetch_california_housing


class DataLoader:
    """Handles loading and initial processing of the California Housing dataset"""
    
    def __init__(self):
        self.data = None
        self.feature_names = None
        self.target_name = 'target'
        
    def load_data(self):
        """
        Load California Housing dataset from scikit-learn
        
        Returns:
            pd.DataFrame: DataFrame containing features and target
        """
        print("Loading California Housing Dataset...")
        housing = fetch_california_housing()
        
        # Create DataFrame
        self.data = pd.DataFrame(housing.data, columns=housing.feature_names)
        self.data[self.target_name] = housing.target
        self.feature_names = list(housing.feature_names)
        
        print(f"Dataset loaded successfully: {self.data.shape}")
        print(f"Features: {self.feature_names}")
        
        return self.data
    
    def get_basic_info(self):
        """
        Get basic information about the dataset
        
        Returns:
            dict: Dictionary containing dataset statistics
        """
        if self.data is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        info = {
            'shape': self.data.shape,
            'features': self.feature_names,
            'missing_values': self.data.isnull().sum().to_dict(),
            'target_stats': {
                'mean': self.data[self.target_name].mean(),
                'median': self.data[self.target_name].median(),
                'std': self.data[self.target_name].std(),
                'min': self.data[self.target_name].min(),
                'max': self.data[self.target_name].max()
            }
        }
        
        return info
    
    def get_data(self):
        """Return the loaded data"""
        if self.data is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        return self.data