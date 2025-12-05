class Config:
    
    """Central configuration class for project settings"""
    
    # Data Split Configuration
    TRAIN_SIZE = 0.7
    VAL_SIZE = 0.15
    TEST_SIZE = 0.15
    RANDOM_STATE = 42
    
    # Feature Engineering
    OUTLIER_THRESHOLD = 3
    OUTLIER_COLUMNS = ['AveRooms', 'AveBedrms', 'Population']
    
    # Ridge Regression Hyperparameters
    RIDGE_ALPHAS = [0.1, 1, 10, 100]
    
    # Random Forest Hyperparameters
    RF_N_ESTIMATORS = [100, 500]
    RF_MAX_DEPTH = [20, None]
    RF_MIN_SAMPLES_SPLIT = [2, 5]
    
    # Neural Network Hyperparameters
    NN_LAYER_SIZES = [128, 64, 32, 16]
    NN_LEARNING_RATE = 0.001
    NN_DROPOUT = 0.2
    NN_BATCH_SIZE = 32
    NN_EPOCHS = 100
    NN_PATIENCE = 20
    
    # Cross-Validation
    CV_FOLDS = 5
    
    # Performance Thresholds
    TARGET_R2 = 0.75
    TARGET_RMSE = 60000  # in dollars
    TARGET_MAPE = 20  # percentage
    
    # Visualization
    FIGURE_DPI = 300
    STYLE = 'seaborn-v0_8-darkgrid'
    
    # Output Paths
    OUTPUT_DIR = 'output'
    MODEL_DIR = 'models/saved_models'
    PLOT_DIR = 'output/plots'