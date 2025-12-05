import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os


class Visualizer:
    """Handles all visualization tasks"""
    
    def __init__(self, config):
        self.config = config
        plt.style.use(self.config.STYLE)
        sns.set_palette("husl")
        
        # Create output directory
        os.makedirs(self.config.PLOT_DIR, exist_ok=True)
        
    def plot_eda(self, df, correlation_matrix):
        """
        Create EDA visualizations
        
        Args:
            df: DataFrame with data
            correlation_matrix: Correlation matrix
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Target distribution
        axes[0, 0].hist(df['target'], bins=50, edgecolor='black')
        axes[0, 0].set_title('House Price Distribution', fontsize=12, fontweight='bold')
        axes[0, 0].set_xlabel('Price (in $100,000s)')
        axes[0, 0].set_ylabel('Frequency')
        
        # Correlation heatmap
        sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm',
                    center=0, ax=axes[0, 1], cbar_kws={'label': 'Correlation'})
        axes[0, 1].set_title('Feature Correlation Heatmap', fontsize=12, fontweight='bold')
        
        # MedInc vs Price
        axes[1, 0].scatter(df['MedInc'], df['target'], alpha=0.3)
        axes[1, 0].set_title('Median Income vs House Price', fontsize=12, fontweight='bold')
        axes[1, 0].set_xlabel('Median Income')
        axes[1, 0].set_ylabel('House Price')
        
        # AveRooms vs Price
        axes[1, 1].scatter(df['AveRooms'], df['target'], alpha=0.3)
        axes[1, 1].set_title('Average Rooms vs House Price', fontsize=12, fontweight='bold')
        axes[1, 1].set_xlabel('Average Rooms')
        axes[1, 1].set_ylabel('House Price')
        
        plt.tight_layout()
        filepath = os.path.join(self.config.PLOT_DIR, 'eda_analysis.png')
        plt.savefig(filepath, dpi=self.config.FIGURE_DPI, bbox_inches='tight')
        print(f"EDA visualizations saved to {filepath}")
        plt.close()
        
    def plot_model_results(self, models, y_test, predictions, comparison_df, 
                          feature_importance=None, nn_history=None):
        """
        Create comprehensive model result visualizations
        
        Args:
            models: List of model objects
            y_test: Test target values
            predictions: Dictionary of model predictions
            comparison_df: Model comparison DataFrame
            feature_importance: Feature importance DataFrame (optional)
            nn_history: Neural network training history (optional)
        """
        fig = plt.figure(figsize=(18, 12))
        
        # Predicted vs Actual for all models
        for idx, model in enumerate(models, 1):
            ax = plt.subplot(3, 3, idx)
            y_pred = predictions[model.name]
            ax.scatter(y_test, y_pred, alpha=0.5)
            ax.plot([y_test.min(), y_test.max()], 
                   [y_test.min(), y_test.max()], 'r--', lw=2)
            ax.set_xlabel('Actual Price')
            ax.set_ylabel('Predicted Price')
            ax.set_title(f'{model.name}: Predicted vs Actual', fontweight='bold')
            ax.grid(True, alpha=0.3)
        
        # Residual plots
        for idx, model in enumerate(models, 4):
            ax = plt.subplot(3, 3, idx)
            y_pred = predictions[model.name]
            residuals = y_test - y_pred
            ax.scatter(y_pred, residuals, alpha=0.5)
            ax.axhline(y=0, color='r', linestyle='--', lw=2)
            ax.set_xlabel('Predicted Price')
            ax.set_ylabel('Residuals')
            ax.set_title(f'{model.name}: Residual Plot', fontweight='bold')
            ax.grid(True, alpha=0.3)
        
        # Feature Importance
        if feature_importance is not None:
            ax = plt.subplot(3, 3, 7)
            top_features = feature_importance.head(10)
            ax.barh(top_features['feature'], top_features['importance'])
            ax.set_xlabel('Importance')
            ax.set_title('Random Forest: Top 10 Feature Importance', fontweight='bold')
            ax.invert_yaxis()
        
        # Learning Curves
        if nn_history is not None:
            ax = plt.subplot(3, 3, 8)
            ax.plot(nn_history.history['loss'], label='Training Loss')
            ax.plot(nn_history.history['val_loss'], label='Validation Loss')
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Loss (MSE)')
            ax.set_title('Neural Network: Learning Curves', fontweight='bold')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
    
        filepath = os.path.join(self.config.PLOT_DIR, 'model_analysis.png')
        plt.savefig(filepath, dpi=self.config.FIGURE_DPI, bbox_inches='tight')
        print(f"Model analysis visualizations saved to {filepath}")
        plt.close()
        
        
        
        # Model Comparison Bar Chart
        fig2 = plt.figure(figsize=(30, 12))
        ax = plt.subplot(1, 3, 1)
        x_pos = np.arange(len(comparison_df))
        ax.bar(x_pos, comparison_df['Test R²'], 
               color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
        ax.set_xticks(x_pos)
        ax.set_xticklabels(comparison_df['Model'], rotation=45, ha='right', fontsize=20)
        ax.set_ylabel('R² Score', fontsize=20)
        ax.set_title('Model Comparison: Test R²', fontweight='bold', fontsize=28)
        ax.set_ylim([0, 1])
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        
        ax = plt.subplot(1, 3, 2)
        x_pos = np.arange(len(comparison_df))
        ax.bar(x_pos, comparison_df['Test RMSE ($)'], 
               color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
        ax.set_xticks(x_pos)
        ax.set_xticklabels(comparison_df['Model'], rotation=45, ha='right', fontsize=20)
        ax.set_ylabel('Test RMSE', fontsize=20)
        ax.set_title('Model Comparison: Test RMSE ($)', fontweight='bold', fontsize=28)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        ax = plt.subplot(1, 3, 3)
        x_pos = np.arange(len(comparison_df))
        ax.bar(x_pos, comparison_df['Test MAE ($)'], 
               color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
        ax.set_xticks(x_pos)
        ax.set_xticklabels(comparison_df['Model'], rotation=45, ha='right', fontsize=20)
        ax.set_ylabel('Test MAE', fontsize=20)
        ax.set_title('Model Comparison: Test MAE ($)', fontweight='bold', fontsize=28)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        
        filepath = os.path.join(self.config.PLOT_DIR, 'model_comparison.png')
        plt.savefig(filepath, dpi=self.config.FIGURE_DPI, bbox_inches='tight')
        print(f"Model comparison visualizations saved to {filepath}")
        plt.close()