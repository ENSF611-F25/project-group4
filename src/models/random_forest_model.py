from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
from models.base_model import BaseModel
import pandas as pd


class RandomForestModel(BaseModel):
    """Random Forest with hyperparameter tuning"""
    
    def __init__(self, config):
        super().__init__("Random Forest")
        self.config = config
        self.best_params = None
        self.feature_importance = None
        
    def build(self):
        """Build Random Forest model with GridSearchCV"""
        param_grid = {
            'n_estimators': self.config.RF_N_ESTIMATORS,
            'max_depth': self.config.RF_MAX_DEPTH,
            'min_samples_split': self.config.RF_MIN_SAMPLES_SPLIT
        }
        
        self.model = GridSearchCV(
            RandomForestRegressor(random_state=self.config.RANDOM_STATE),
            param_grid,
            cv=self.config.CV_FOLDS,
            scoring='r2',
            n_jobs=-1,
            verbose=1
        )
        
        print(f"{self.name}: Model built with hyperparameter search")
        
    def train(self, X_train, y_train, X_val=None, y_val=None):
        """
        Train Random Forest model
        
        Args:
            X_train: Training features
            y_train: Training target
            X_val: Validation features (not used for RF)
            y_val: Validation target (not used for RF)
        """
        if self.model is None:
            self.build()
        
        print(f"Training {self.name}...")
        self.model.fit(X_train, y_train)
        
        self.best_params = self.model.best_params_
        self.is_trained = True
        
        print(f"{self.name} training completed")
        print(f"  Best parameters: {self.best_params}")
        print(f"  Best CV R² score: {self.model.best_score_:.4f}")
        
        return self.model
    
    def get_feature_importance(self, feature_names):
        """
        Get feature importance scores
        
        Args:
            feature_names: List of feature names
            
        Returns:
            pd.DataFrame: Sorted feature importance
        """
        if not self.is_trained:
            raise ValueError("Model must be trained first")
        
        importance = self.model.best_estimator_.feature_importances_
        
        self.feature_importance = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        return self.feature_importance