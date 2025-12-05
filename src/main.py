import sys
import os
import warnings
warnings.filterwarnings('ignore')

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config.config import Config
from data.data_loader import DataLoader
from preprocessing.feature_engineer import FeatureEngineer
from preprocessing.data_preprocessor import DataPreprocessor
from models.ridge_model import RidgeModel
from models.random_forest_model import RandomForestModel
from models.neural_network_model import NeuralNetworkModel
from evaluation.model_evaluator import ModelEvaluator
from visualization.visualizer import Visualizer
from deployment.predictor import HousePricePredictor


def main():
    """Main execution function"""
    
    print("="*80)
    print("REAL ESTATE PRICE PREDICTION PROJECT")
    print("California Housing Dataset - Structured ML Pipeline")
    print("="*80)
    
    # Initialize configuration
    config = Config()
    
    # Create output directories
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    os.makedirs(config.MODEL_DIR, exist_ok=True)
    os.makedirs(config.PLOT_DIR, exist_ok=True)
    
    # ========================================================================
    # STEP 1: DATA LOADING
    # ========================================================================
    print("\n[1/10] Data Loading...")
    data_loader = DataLoader()
    df = data_loader.load_data()
    
    # Get basic info
    info = data_loader.get_basic_info()
    print(f"\nDataset Info:")
    print(f"  Shape: {info['shape']}")
    print(f"  Missing values: {sum(info['missing_values'].values())}")
    
    # ========================================================================
    # STEP 2: EXPLORATORY DATA ANALYSIS
    # ========================================================================
    print("\n[2/10] Exploratory Data Analysis...")
    
    # Correlation analysis
    correlation_matrix = df.corr()
    print("\nTop correlations with target:")
    print(correlation_matrix['target'].sort_values(ascending=False).head(6))
    
    # Visualizations
    visualizer = Visualizer(config)
    visualizer.plot_eda(df, correlation_matrix)
    
    # ========================================================================
    # STEP 3: FEATURE ENGINEERING
    # ========================================================================
    print("\n[3/10] Feature Engineering...")
    feature_engineer = FeatureEngineer()
    df_engineered = feature_engineer.create_features(df)
    
    print(f"New features: {feature_engineer.get_feature_names()}")
    
    # ========================================================================
    # STEP 4: DATA PREPROCESSING
    # ========================================================================
    print("\n[4/10] Data Preprocessing...")
    preprocessor = DataPreprocessor(config)
    
    # Remove outliers
    df_clean = preprocessor.remove_outliers(df_engineered)
    
    # Separate features and target
    X = df_clean.drop('target', axis=1)
    y = df_clean['target']
    
    print(f"Final feature count: {X.shape[1]}")
    
    # ========================================================================
    # STEP 5: TRAIN/VAL/TEST SPLIT
    # ========================================================================
    print("\n[5/10] Splitting Data...")
    X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.split_data(X, y)
    
    # Scale features
    X_train_scaled, X_val_scaled, X_test_scaled = preprocessor.scale_features(
        X_train, X_val, X_test
    )
    
    # ========================================================================
    # STEP 6: MODEL TRAINING - Ridge Regression
    # ========================================================================
    print("\n[6/10] Training Ridge Regression...")
    ridge_model = RidgeModel(config)
    ridge_model.train(X_train_scaled, y_train)
    
    # ========================================================================
    # STEP 7: MODEL TRAINING - Random Forest
    # ========================================================================
    print("\n[7/10] Training Random Forest...")
    rf_model = RandomForestModel(config)
    rf_model.train(X_train_scaled, y_train)
    
    # Get feature importance
    feature_importance = rf_model.get_feature_importance(X.columns)
    print("\nTop 5 Important Features:")
    print(feature_importance.head())
    
    # ========================================================================
    # STEP 8: MODEL TRAINING - Neural Network
    # ========================================================================
    print("\n[8/10] Training Neural Network...")
    nn_model = NeuralNetworkModel(config)
    nn_model.train(X_train_scaled, y_train, X_val_scaled, y_val)
    
    # ========================================================================
    # STEP 9: MODEL EVALUATION & COMPARISON
    # ========================================================================
    print("\n[9/10] Evaluating and Comparing Models...")
    evaluator = ModelEvaluator(config)
    
    # Evaluate all models
    models = [ridge_model, rf_model, nn_model]
    for model in models:
        evaluator.evaluate_model(
            model, 
            X_train_scaled, y_train,
            X_val_scaled, y_val,
            X_test_scaled, y_test
        )
    
    # Compare models
    comparison_df = evaluator.compare_models()
    best_model_info = evaluator.select_best_model(comparison_df)
    
    # ========================================================================
    # STEP 10: VISUALIZATION & DEPLOYMENT
    # ========================================================================
    print("\n[10/10] Creating Visualizations and Deployment Setup...")
    
    # Collect predictions for visualization
    predictions = {
        'Ridge Regression': ridge_model.predict(X_test_scaled),
        'Random Forest': rf_model.predict(X_test_scaled),
        'Neural Network': nn_model.predict(X_test_scaled).flatten()
    }
    
    # Create visualizations
    visualizer.plot_model_results(
        models=models,
        y_test=y_test,
        predictions=predictions,
        comparison_df=comparison_df,
        feature_importance=feature_importance,
        nn_history=nn_model.get_history()
    )
    
    # Select best model for deployment
    best_model_name = best_model_info['Model']
    if best_model_name == 'Ridge Regression':
        best_model = ridge_model
    elif best_model_name == 'Random Forest':
        best_model = rf_model
    else:
        best_model = nn_model
    
    # Create predictor
    predictor = HousePricePredictor(
        model=best_model,
        scaler=preprocessor.scaler,
        feature_engineer=feature_engineer
    )
    
    # Test prediction
    sample_house = {
        'MedInc': 3.5,
        'HouseAge': 25,
        'AveRooms': 5.5,
        'AveBedrms': 1.2,
        'Population': 1200,
        'AveOccup': 3.0,
        'Latitude': 34.05,
        'Longitude': -118.25
    }
    
    predicted_price = predictor.predict(sample_house)
    prediction_details = predictor.get_prediction_details(sample_house)
    
    print("\n" + "="*80)
    print("DEPLOYMENT DEMONSTRATION")
    print("="*80)
    print(f"Sample House Features:")
    for key, value in sample_house.items():
        print(f"  {key}: {value}")
    print(f"\nPredicted Price: ${predicted_price:,.2f}")
    print(f"Model Used: {prediction_details['model_name']}")
    
    # ========================================================================
    # PROJECT SUMMARY
    # ========================================================================
    print("\n" + "="*80)
    print("PROJECT COMPLETED SUCCESSFULLY!")
    print("="*80)
    
    print("\nDeliverables:")
    print(f"  1. EDA visualizations: {config.PLOT_DIR}/eda_analysis.png")
    print(f"  2. Model analysis: {config.PLOT_DIR}/model_analysis.png")
    print(f"  3. Model comparison: {config.PLOT_DIR}/model_comparison.png")
    print(f"  4. Trained models: Ridge, Random Forest, Neural Network")
    print(f"  5. Deployment predictor: HousePricePredictor()")
    
    print("\nBusiness Impact:")
    print(f"  • Best Model: {best_model_info['Model']}")
    print(f"  • Test R²: {best_model_info['Test R²']:.4f}")
    print(f"  • Test MAPE: {best_model_info['Test MAPE (%)']:.2f}%")
    print(f"  • Expected to reduce pricing errors from 30-40% to {best_model_info['Test MAPE (%)']:.1f}%")
    print(f"  • Potential annual savings: ~$2M+ (reducing $2.3M losses)")
    print(f"  • Faster time-to-market with data-driven pricing")
    
    print("="*80)
    
    return predictor, best_model, comparison_df


if __name__ == "__main__":
    predictor, best_model, comparison_df = main()