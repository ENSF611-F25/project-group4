# Real Estate Price Prediction - Machine Learning Project

A comprehensive machine learning pipeline for predicting California housing prices using Ridge Regression, Random Forest, and Neural Networks.

## Project Overview

This project implements a complete machine learning solution to predict real estate prices for **Urban Realty Group**. The system compares three different regression models and selects the best performer based on rigorous evaluation metrics.


## Business Problem

**Client**: Urban Realty Group

**Challenge**:
- 30-40% pricing errors costing $2.3M annually
- Properties average 45 days on market due to inaccurate manual valuations
- Agents struggle with consistent, data-driven pricing

**Solution**:
- ML-powered pricing recommendations
- Reduce pricing errors to < 20%
- Faster time-to-market with accurate valuations


## Installation & Setup

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)
- Virtual environment (recommended)


### Step 1: Create Virtual Environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 2: Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

## Dataset Information

### California Housing Dataset

**Source**: Built-in dataset from scikit-learn (`sklearn.datasets.fetch_california_housing`)

**Description**: 
- Based on 1990 California census data
- Contains 20,640 samples
- 8 numerical features + 1 target variable
- No manual download required - automatically loaded by the code

**Original Features**:
- `MedInc` - Median income in block group
- `HouseAge` - Median house age in block group
- `AveRooms` - Average number of rooms per household
- `AveBedrms` - Average number of bedrooms per household
- `Population` - Block group population
- `AveOccup` - Average number of household members
- `Latitude` - Block group latitude
- `Longitude` - Block group longitude
- `target` - Median house value (in $100,000s)

**Engineered Features** (created automatically):
- `rooms_per_household` = AveRooms / AveBedrms
- `bedrooms_ratio` = AveBedrms / AveRooms
- `population_density` = Population / AveOccup


## How to Run

### Run Complete Pipeline

```bash
# Make sure you're in the project root directory
# and virtual environment is activated

python main.py
```

This will execute the full 10-step pipeline:

1. **Data Loading** - Load California Housing dataset
2. **Exploratory Data Analysis** - Analyze distributions and correlations
3. **Feature Engineering** - Create 3 new features
4. **Data Preprocessing** - Remove outliers and handle missing values
5. **Data Splitting** - Split into train/validation/test (70/15/15)
6. **Train Ridge Regression** - With hyperparameter tuning
7. **Train Random Forest** - With hyperparameter tuning
8. **Train Neural Network** - With early stopping
9. **Model Evaluation** - Compare all models
10. **Visualization & Deployment** - Generate plots and create predictor

### Expected Runtime

- **Total Time**: ~5-15 minutes (depending on hardware)
  - Ridge Regression: ~30 seconds
  - Random Forest: ~3-8 minutes
  - Neural Network: ~2-5 minutes


### Output Files

After running, check the `output/plots/` directory for:

1. **`eda_analysis.png`** - Contains:
   - House price distribution histogram
   - Feature correlation heatmap
   - Median income vs price scatter plot
   - Average rooms vs price scatter plot

2. **`model_analysis.png`** - Contains:
   - Predicted vs Actual plots for all 3 models
   - Residual plots for all 3 models
   - Feature importance chart (Random Forest)
   - Learning curves (Neural Network)

3. **`model_comparison.png`** - Contains:
   - Model comparison bar charts   