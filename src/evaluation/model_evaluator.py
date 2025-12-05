import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import pandas as pd


class ModelEvaluator:
    """Handles model evaluation and comparison"""
    
    def __init__(self, config):
        self.config = config
        self.results = {}
        
    def evaluate_model(self, model, X_train, y_train, X_val, y_val, X_test, y_test):
        """
        Evaluate a model on train, validation, and test sets
        
        Args:
            model: Trained model instance
            X_train, y_train: Training data
            X_val, y_val: Validation data
            X_test, y_test: Test data
            
        Returns:
            dict: Evaluation metrics for all sets
        """
        print(f"\nEvaluating {model.name}...")
        
        train_metrics = model.evaluate(X_train, y_train)
        val_metrics = model.evaluate(X_val, y_val)
        test_metrics = model.evaluate(X_test, y_test)
        
        results = {
            'model_name': model.name,
            'train': train_metrics,
            'validation': val_metrics,
            'test': test_metrics
        }
        
        self.results[model.name] = results
        
        # Print results
        print(f"\n{model.name} Results:")
        print(f"  Train R²: {train_metrics['r2']:.4f}")
        print(f"  Validation R²: {val_metrics['r2']:.4f}")
        print(f"  Test R²: {test_metrics['r2']:.4f}")
        print(f"  Test RMSE: ${test_metrics['rmse']*100000:,.2f}")
        print(f"  Test MAE: ${test_metrics['mae']*100000:,.2f}")
        print(f"  Test MAPE: {test_metrics['mape']:.2f}%")
        
        return results
    
    def compare_models(self):
        """
        Compare all evaluated models
        
        Returns:
            pd.DataFrame: Comparison table
        """
        comparison_data = []
        
        for model_name, results in self.results.items():
            comparison_data.append({
                'Model': model_name,
                'Train R²': results['train']['r2'],
                'Validation R²': results['validation']['r2'],
                'Test R²': results['test']['r2'],
                'Test RMSE ($)': results['test']['rmse'] * 100000,
                'Test MAE ($)': results['test']['mae'] * 100000,
                'Test MAPE (%)': results['test']['mape']
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        
        print("\n" + "="*100)
        print("MODEL COMPARISON TABLE")
        print("="*100)
        print(comparison_df.to_string(index=False))
        print("="*100)
        
        return comparison_df
    
    
    def plot_model_comparison(comparison_df):
        
        # Set style
        sns.set_style("whitegrid")
        colors = ['#3498db', '#e74c3c', '#2ecc71']

        # ============= Plot 1: R² Scores Across Train/Validation/Test =============
        fig, ax = plt.subplots(figsize=(12, 6))

        x = np.arange(len(comparison_df))
        width = 0.25

        bars1 = ax.bar(x - width, comparison_df['Train R²'], width, label='Train R²', 
                    color='#3498db', alpha=0.8, edgecolor='black')
        bars2 = ax.bar(x, comparison_df['Validation R²'], width, label='Validation R²', 
                    color='#e74c3c', alpha=0.8, edgecolor='black')
        bars3 = ax.bar(x + width, comparison_df['Test R²'], width, label='Test R²', 
                    color='#2ecc71', alpha=0.8, edgecolor='black')

        # Add value labels
        for bars in [bars1, bars2, bars3]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.3f}', ha='center', va='bottom', fontsize=9)

        ax.set_xlabel('Models', fontsize=12, fontweight='bold')
        ax.set_ylabel('R² Score', fontsize=12, fontweight='bold')
        ax.set_title('R² Score Comparison: Train vs Validation vs Test', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(comparison_df['Model'], rotation=15, ha='right')
        ax.legend()
        ax.set_ylim([0, 1])
        ax.axhline(y=0.8, color='gray', linestyle='--', linewidth=1, alpha=0.5)
        plt.tight_layout()
        plt.show()

        # ============= Plot 2: Test Metrics Comparison =============
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # Test R²
        axes[0, 0].bar(comparison_df['Model'], comparison_df['Test R²'], 
                    color=colors, alpha=0.7, edgecolor='black')
        axes[0, 0].set_ylabel('R² Score', fontsize=11, fontweight='bold')
        axes[0, 0].set_title('Test R² Score', fontsize=12, fontweight='bold')
        axes[0, 0].set_ylim([0, 1])
        for i, v in enumerate(comparison_df['Test R²']):
            axes[0, 0].text(i, v + 0.02, f'{v:.3f}', ha='center', va='bottom', fontweight='bold')

        # Test RMSE
        axes[0, 1].bar(comparison_df['Model'], comparison_df['Test RMSE ($)'], 
                    color=colors, alpha=0.7, edgecolor='black')
        axes[0, 1].set_ylabel('RMSE ($)', fontsize=11, fontweight='bold')
        axes[0, 1].set_title('Test RMSE (Lower is Better)', fontsize=12, fontweight='bold')
        for i, v in enumerate(comparison_df['Test RMSE ($)']):
            axes[0, 1].text(i, v + max(comparison_df['Test RMSE ($)'])*0.02, 
                            f'${v:,.0f}', ha='center', va='bottom', fontweight='bold', fontsize=9)

        # Test MAE
        axes[1, 0].bar(comparison_df['Model'], comparison_df['Test MAE ($)'], 
                    color=colors, alpha=0.7, edgecolor='black')
        axes[1, 0].set_ylabel('MAE ($)', fontsize=11, fontweight='bold')
        axes[1, 0].set_title('Test MAE (Lower is Better)', fontsize=12, fontweight='bold')
        for i, v in enumerate(comparison_df['Test MAE ($)']):
            axes[1, 0].text(i, v + max(comparison_df['Test MAE ($)'])*0.02, 
                            f'${v:,.0f}', ha='center', va='bottom', fontweight='bold', fontsize=9)

        # Test MAPE
        axes[1, 1].bar(comparison_df['Model'], comparison_df['Test MAPE (%)'], 
                    color=colors, alpha=0.7, edgecolor='black')
        axes[1, 1].set_ylabel('MAPE (%)', fontsize=11, fontweight='bold')
        axes[1, 1].set_title('Test MAPE (Lower is Better)', fontsize=12, fontweight='bold')
        for i, v in enumerate(comparison_df['Test MAPE (%)']):
            axes[1, 1].text(i, v + max(comparison_df['Test MAPE (%)'])*0.02, 
                            f'{v:.2f}%', ha='center', va='bottom', fontweight='bold')

        for ax in axes.flat:
            ax.tick_params(axis='x', rotation=15)
            
        plt.tight_layout()
        plt.show()

        # ============= Plot 3: Heatmap of All Metrics =============
        fig, ax = plt.subplots(figsize=(10, 6))

        # Prepare data for heatmap (normalize for better visualization)
        heatmap_data = comparison_df.set_index('Model').T

        # Create custom colormap: green for R² (higher is better), red for errors (lower is better)
        sns.heatmap(heatmap_data, annot=True, fmt='.2f', cmap='RdYlGn', 
                    cbar_kws={'label': 'Metric Value'}, linewidths=1, ax=ax,
                    vmin=0)
        ax.set_title('Model Performance Heatmap', fontsize=14, fontweight='bold')
        ax.set_xlabel('')
        ax.set_ylabel('Metrics', fontsize=12, fontweight='bold')
        plt.tight_layout()
        plt.show()

        # ============= Plot 4: Combined Test Metrics (Normalized) =============
        fig, ax = plt.subplots(figsize=(12, 6))

        # Normalize metrics for comparison (0-1 scale)
        # For R², higher is better (keep as is)
        # For RMSE, MAE, MAPE, lower is better (invert)
        r2_norm = comparison_df['Test R²'].values
        rmse_norm = 1 - (comparison_df['Test RMSE ($)'] / comparison_df['Test RMSE ($)'].max()).values
        mae_norm = 1 - (comparison_df['Test MAE ($)'] / comparison_df['Test MAE ($)'].max()).values
        mape_norm = 1 - (comparison_df['Test MAPE (%)'] / comparison_df['Test MAPE (%)'].max()).values

        x = np.arange(len(comparison_df))
        width = 0.2

        bars1 = ax.bar(x - 1.5*width, r2_norm, width, label='R² Score', color='#3498db', alpha=0.8)
        bars2 = ax.bar(x - 0.5*width, rmse_norm, width, label='RMSE (inverted)', color='#e74c3c', alpha=0.8)
        bars3 = ax.bar(x + 0.5*width, mae_norm, width, label='MAE (inverted)', color='#2ecc71', alpha=0.8)
        bars4 = ax.bar(x + 1.5*width, mape_norm, width, label='MAPE (inverted)', color='#f39c12', alpha=0.8)

        ax.set_xlabel('Models', fontsize=12, fontweight='bold')
        ax.set_ylabel('Normalized Score (Higher is Better)', fontsize=12, fontweight='bold')
        ax.set_title('Normalized Test Metrics Comparison (All Higher = Better)', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(comparison_df['Model'], rotation=15, ha='right')
        ax.legend()
        ax.set_ylim([0, 1.1])
        ax.axhline(y=0.8, color='gray', linestyle='--', linewidth=1, alpha=0.3)
        plt.tight_layout()
        plt.show()
    
    def select_best_model(self, comparison_df):
        """
        Select the best model based on test R²
        
        Args:
            comparison_df: Comparison DataFrame
            
        Returns:
            dict: Best model information
        """
        best_idx = comparison_df['Test R²'].idxmax()
        best_model_info = comparison_df.loc[best_idx].to_dict()
        
        print(f"\n BEST MODEL: {best_model_info['Model']}")
        print(f"   Test R²: {best_model_info['Test R²']:.4f}")
        print(f"   Test RMSE: ${best_model_info['Test RMSE ($)']:,.2f}")
        print(f"   Test MAPE: {best_model_info['Test MAPE (%)']:.2f}%")
        
        # Check business requirements
        meets_r2 = best_model_info['Test R²'] > self.config.TARGET_R2
        meets_rmse = best_model_info['Test RMSE ($)'] < self.config.TARGET_RMSE
        meets_mape = best_model_info['Test MAPE (%)'] < self.config.TARGET_MAPE
        
        print(f"\nBusiness Requirements:")
        print(f"   R² > {self.config.TARGET_R2}: {'✓ PASS' if meets_r2 else '✗ FAIL'}")
        print(f"   RMSE < ${self.config.TARGET_RMSE:,}: {'✓ PASS' if meets_rmse else '✗ FAIL'}")
        print(f"   MAPE < {self.config.TARGET_MAPE}%: {'✓ PASS' if meets_mape else '✗ FAIL'}")
        
        #plot_model_comparison(comparison_df)
        
        return best_model_info
    
    
    