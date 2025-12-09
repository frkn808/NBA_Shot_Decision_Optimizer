import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Scikit-Learn Imports
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, r2_score, mean_absolute_error, brier_score_loss
from sklearn.calibration import calibration_curve

# ==========================================
# 1. DATA PREPARATION & SPLITTING
# ==========================================

def clean_data_for_training(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drops metadata columns that are not useful for prediction (IDs, names, raw dates).
    Keeps only features relevant for the model + the target variable.
    
    Args:
        df (pd.DataFrame): The engineered dataframe.
        
    Returns:
        pd.DataFrame: Cleaned dataframe ready for splitting.
    """
    df = df.copy()
    
    # List of columns to drop (Metadata & Redundant info)
    # Note: We keep 'SEASON' and 'GAME_DATE' for the splitting function later.
    drop_cols = [
        # Metadata / IDs
        'GRID_TYPE', 'GAME_ID', 'GAME_EVENT_ID', 'PLAYER_ID', 'PLAYER_NAME', 
        'TEAM_ID', 'TEAM_NAME', 'TEAM_ABBREVIATION', 'OPPONENT_TEAM',
        'HTM', 'VTM', 
        
        # Redundant Time/Zone info
        'MINUTES_REMAINING', 'SECONDS_REMAINING', 
        'SHOT_ZONE_BASIC', 'SHOT_ZONE_AREA', 'SHOT_ZONE_RANGE', 
        'LOC_X', 'LOC_Y',
        
        # --- DATA LEAKAGE & NOISE ---
        'EVENT_TYPE',          # <--- DAS WAR DER FEHLER (Made/Missed Text)
        'SHOT_ATTEMPTED_FLAG', # <--- Immer 1, bringt nichts
        'SHOT_TYPE',           # Redundant mit SHOT_VALUE
        
        # Helper Columns from Feature Engineering (if they exist)
        'SEASON_MAKES', 
        'SEASON_ATTEMPTS',
        'GAME_ID_KEY', 'gameId_KEY'
    ]
    
    # Drop existing columns only
    cols_to_drop = [c for c in drop_cols if c in df.columns]
    df_cleaned = df.drop(columns=cols_to_drop)
    
    return df_cleaned

def get_feature_lists(df: pd.DataFrame):
    """
    Identifies numerical and categorical columns automatically.
    Excludes Target, Date, and Season columns from the feature set.
    
    Returns:
        tuple: (list_of_numerical_cols, list_of_categorical_cols)
    """
    # Exclude Target and Split columns from features
    exclude_cols = ['SHOT_MADE_FLAG', 'GAME_DATE', 'SEASON']
    
    numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    
    # Remove excluded columns
    numeric_cols = [c for c in numeric_cols if c not in exclude_cols]
    categorical_cols = [c for c in categorical_cols if c not in exclude_cols]
    
    return numeric_cols, categorical_cols

def split_data_by_season(df: pd.DataFrame, split_season: str, target_col: str = 'SHOT_MADE_FLAG'):
    """
    Splits the data based on the 'SEASON' column to prevent data leakage.
    
    Args:
        df (pd.DataFrame): The full dataset.
        split_season (str): The SEASON that marks the start of the TEST set (e.g., '2024-25').
                            - TRAIN: All seasons strictly BEFORE this season.
                            - TEST: This season AND all subsequent seasons (e.g., '2025-26').
        target_col (str): The name of the target variable.

    Returns:
        X_train, y_train, X_test, y_test
    """
    # Ensure chronological order
    df = df.sort_values(by=['GAME_DATE']).reset_index(drop=True)
    
    print(f"Splitting data. Split Season: {split_season}")
    
    # Ensure SEASON column exists
    if 'SEASON' not in df.columns:
        raise KeyError("Column 'SEASON' not found. Please check your data ingestion.")

    # Split logic:
    # Train = All seasons logically smaller (older) than split_season
    # Test = The split season and anything newer
    train_df = df[df['SEASON'] < split_season].copy()
    test_df = df[df['SEASON'] >= split_season].copy()
    
    if len(test_df) == 0:
        available_seasons = sorted(df['SEASON'].unique().tolist())
        raise ValueError(f"No data found for Split Season '{split_season}'. Available: {available_seasons}")
        
    print(f"Train Set Seasons: {sorted(train_df['SEASON'].unique().tolist())} ({len(train_df)} shots)")
    print(f"Test Set Seasons:  {sorted(test_df['SEASON'].unique().tolist())} ({len(test_df)} shots)")
    
    # Define columns to drop (Target + Metadata used for splitting)
    cols_to_exclude = [target_col, 'GAME_DATE', 'SEASON']
    
    # Create X and y
    X_train = train_df.drop(columns=cols_to_exclude, errors='ignore')
    y_train = train_df[target_col]
    
    X_test = test_df.drop(columns=cols_to_exclude, errors='ignore')
    y_test = test_df[target_col]
    
    return X_train, y_train, X_test, y_test

# ==========================================
# 2. MODEL PIPELINE BUILDING
# ==========================================

def build_logistic_pipeline(numeric_features: list, categorical_features: list):
    """
    Creates a Scikit-Learn Pipeline that:
    1. Imputes missing values (Mean for numeric, Constant for categorical).
    2. Scales numerical features (StandardScaler).
    3. One-Hot Encodes categorical features.
    4. Trains a Logistic Regression model.
    
    Args:
        numeric_features (list): List of column names.
        categorical_features (list): List of column names.
        
    Returns:
        sklearn.pipeline.Pipeline: The untrained model pipeline.
    """
    
    # 1. Pipeline for Numerical Features
    # - Impute NaNs with Mean (crucial for 'Cold Start' players/stats)
    # - Scale features (Logistic Regression works best with scaled data)
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', StandardScaler()) 
    ])

    # 2. Pipeline for Categorical Features
    # - Handle missing categories
    # - One-Hot Encode (convert text to binary columns)
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    # 3. Combine Transformers
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ]
    )

    # 4. Final Pipeline with Classifier
    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(solver='lbfgs', max_iter=1000, random_state=42))
    ])
    
    return model

# ==========================================
# 3. EVALUATION & xPts
# ==========================================

def calculate_xpts(df: pd.DataFrame, prob_col: str = 'PROBABILITY_MAKE', value_col: str = 'SHOT_VALUE') -> pd.DataFrame:
    """
    Calculates Expected Points (xPts) and Actual Points for each shot.
    
    Args:
        df (pd.DataFrame): Dataframe containing predictions.
        prob_col (str): Column name for the predicted probability (0 to 1).
        value_col (str): Column name for the shot value (2 or 3).
        
    Returns:
        pd.DataFrame: Dataframe with new columns 'xPts' and 'ACTUAL_POINTS'.
    """
    df = df.copy()
    
    if prob_col not in df.columns or value_col not in df.columns:
        raise KeyError(f"Columns {prob_col} or {value_col} missing in DataFrame.")

    # xPts = Probability * Shot Value
    df['xPts'] = df[prob_col] * df[value_col]
    
    # Actual Points = Make (0/1) * Shot Value
    df['ACTUAL_POINTS'] = df['SHOT_MADE_FLAG'] * df[value_col]
    
    return df

def evaluate_model_metrics(model, X_test, y_test):
    """
    Standard ML Evaluation: Accuracy, ROC-AUC, Classification Report.
    Returns probabilities for further analysis.
    """
    print("\n" + "="*50)
    print("STANDARD MODEL METRICS")
    print("="*50)
    
    # Predict
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1] # Probability of Class 1 (Make)
    
    # Metrics
    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    
    print(f"Accuracy: {acc:.4f}")
    print(f"ROC-AUC:  {auc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    return y_prob

def evaluate_game_totals(df: pd.DataFrame) -> None:
    """
    Aggregates xPts and Actual Points per Game to evaluate 'Macro' performance.
    Plots Predicted Score vs Actual Score.
    """
    print("\n" + "="*50)
    print("GAME-LEVEL EVALUATION (Sum of xPts)")
    print("="*50)
    
    required_cols = ['GAME_ID', 'TEAM_ABBREVIATION', 'xPts', 'ACTUAL_POINTS']
    if not all(c in df.columns for c in required_cols):
        print(f"Error: Missing columns for game aggregation. Need: {required_cols}")
        return

    # Aggregation per Game per Team
    game_stats = df.groupby(['GAME_ID', 'TEAM_ABBREVIATION']).agg(
        Predicted_Score=('xPts', 'sum'),
        Actual_Score=('ACTUAL_POINTS', 'sum')
    ).reset_index()
    
    # Metrics
    mae = mean_absolute_error(game_stats['Actual_Score'], game_stats['Predicted_Score'])
    r2 = r2_score(game_stats['Actual_Score'], game_stats['Predicted_Score'])
    
    print(f"Games Evaluated: {len(game_stats)}")
    print(f"Mean Absolute Error (MAE): {mae:.2f} points per game")
    print(f"R2 Score (Correlation):    {r2:.4f}")
    
    # Visualization
    plt.figure(figsize=(10, 6))
    sns.scatterplot(
        data=game_stats, 
        x='Predicted_Score', 
        y='Actual_Score', 
        alpha=0.6, 
        edgecolor=None
    )
    
    # Perfect Line (x=y)
    min_val = min(game_stats['Predicted_Score'].min(), game_stats['Actual_Score'].min())
    max_val = max(game_stats['Predicted_Score'].max(), game_stats['Actual_Score'].max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='Perfect Prediction', linewidth=2)
    
    plt.title(f'Game Validation: Predicted (xPts) vs Actual Score\nMAE: {mae:.2f} pts | R2: {r2:.3f}')
    plt.xlabel('Sum of xPts (Model)')
    plt.ylabel('Actual Score (Real)')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.show()

def evaluate_calibration(df: pd.DataFrame, n_bins: int = 10) -> None:
    """
    Plots the Calibration Curve (Reliability Diagram) for All Shots, 
    and separately for 2-Pointers and 3-Pointers.
    Checks if predicted probabilities match actual shooting percentages.
    """
    print("\n" + "="*50)
    print(f"CALIBRATION EVALUATION ({n_bins} Bins)")
    print("="*50)
    
    plt.figure(figsize=(10, 8))
    
    # Plot Perfect Line
    plt.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Perfectly Calibrated')
    
    # Helper to plot one curve
    def plot_curve(subset_df, label, color):
        if len(subset_df) == 0: return
        
        y_true = subset_df['SHOT_MADE_FLAG']
        y_prob = subset_df['PROBABILITY_MAKE']
        
        prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy='uniform')
        brier = brier_score_loss(y_true, y_prob)
        
        plt.plot(prob_pred, prob_true, marker='o', linewidth=2, label=f'{label} (Brier: {brier:.4f})', color=color)

    # 1. Curve: All Shots
    plot_curve(df, "All Shots", "black")
    
    # 2. Curve: 2-Pointers
    df_2pt = df[df['SHOT_VALUE'] == 2]
    plot_curve(df_2pt, "2-Pointers Only", "blue")
    
    # 3. Curve: 3-Pointers
    df_3pt = df[df['SHOT_VALUE'] == 3]
    plot_curve(df_3pt, "3-Pointers Only", "green")
    
    plt.title('Reliability Diagram (Calibration Curve)')
    plt.xlabel('Mean Predicted Probability')
    plt.ylabel('Fraction of Positives (Actual FG%)')
    plt.legend(loc='lower right')
    plt.grid(True, linestyle='--', alpha=0.5)
    
    plt.show()
    
    print("Probability Distribution Summary:")
    print(df['PROBABILITY_MAKE'].describe())