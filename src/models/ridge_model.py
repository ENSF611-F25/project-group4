from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
from models.base_model import BaseModel


class RidgeModel(BaseModel):
    """Ridge Regression with hyperparameter tuning"""
    
    def __init__(self, config):
        super().__init__("Ridge Regression")
        self.config = config
        self.best_params = None
        
    def build(self):
        """Build Ridge model with GridSearchCV"""
        param_grid = {'alpha': self.config.RIDGE_ALPHAS}
        
        self.model = GridSearchCV(
            Ridge(),
            param_grid,
            cv=self.config.CV_FOLDS,
            scoring='r2',
            n_jobs=-1
        )
        
        print(f"{self.name}: Model built with hyperparameter search")
        
    def train(self, X_train, y_train, X_val=None, y_val=None):
        """
        Train Ridge model
        
        Args:
            X_train: Training features
            y_train: Training target
            X_val: Validation features (not used for Ridge)
            y_val: Validation target (not used for Ridge)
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