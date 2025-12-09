"""
Utility functions for XGBoost modeling: data preparation, pipeline building, and evaluation.
Includes:
1. Data cleaning and splitting by season to prevent leakage.
2. Building a Scikit-Learn pipeline with XGBoost classifier.
3. Evaluation functions for standard metrics, game-level aggregation, and calibration curves.
4. Feature importance and advanced visualizations.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb

# Scikit-Learn Imports
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, roc_auc_score, classification_report, 
    r2_score, mean_absolute_error, brier_score_loss,
    roc_curve, precision_recall_curve, average_precision_score
)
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
        'EVENT_TYPE',
        'SHOT_ATTEMPTED_FLAG',
        'SHOT_TYPE',
        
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


def split_data_by_season(df: pd.DataFrame, split_season: str, 
                         validation_season: str = None, 
                         target_col: str = 'SHOT_MADE_FLAG'):
    """
    Splits the data based on the 'SEASON' column to prevent data leakage.
    Optionally creates a validation set from a specific season.
    
    Args:
        df (pd.DataFrame): The full dataset.
        split_season (str): The SEASON that marks the start of the TEST set (e.g., '2024-25').
        validation_season (str, optional): Season to use for validation (e.g., '2023-24').
                                          If None, no validation set is created.
        target_col (str): The name of the target variable.

    Returns:
        If validation_season is None: X_train, y_train, X_test, y_test
        If validation_season provided: X_train, y_train, X_val, y_val, X_test, y_test
    """
    # Ensure chronological order
    df = df.sort_values(by=['GAME_DATE']).reset_index(drop=True)
    
    print(f"Splitting data. Test Season: {split_season}")
    
    if 'SEASON' not in df.columns:
        raise KeyError("Column 'SEASON' not found. Please check your data ingestion.")

    # Define splits
    test_df = df[df['SEASON'] >= split_season].copy()
    
    if validation_season:
        print(f"Validation Season: {validation_season}")
        train_df = df[df['SEASON'] < validation_season].copy()
        val_df = df[df['SEASON'] == validation_season].copy()
        
        if len(val_df) == 0:
            raise ValueError(f"No data found for validation season '{validation_season}'.")
    else:
        train_df = df[df['SEASON'] < split_season].copy()
        val_df = None
    
    if len(test_df) == 0:
        available_seasons = sorted(df['SEASON'].unique().tolist())
        raise ValueError(f"No data found for Test Season '{split_season}'. Available: {available_seasons}")
        
    print(f"Train Set Seasons: {sorted(train_df['SEASON'].unique().tolist())} ({len(train_df):,} shots)")
    if val_df is not None:
        print(f"Val Set Seasons:   {sorted(val_df['SEASON'].unique().tolist())} ({len(val_df):,} shots)")
    print(f"Test Set Seasons:  {sorted(test_df['SEASON'].unique().tolist())} ({len(test_df):,} shots)")
    
    cols_to_exclude = [target_col, 'GAME_DATE', 'SEASON']
    
    X_train = train_df.drop(columns=cols_to_exclude, errors='ignore')
    y_train = train_df[target_col]
    
    X_test = test_df.drop(columns=cols_to_exclude, errors='ignore')
    y_test = test_df[target_col]
    
    if val_df is not None:
        X_val = val_df.drop(columns=cols_to_exclude, errors='ignore')
        y_val = val_df[target_col]
        return X_train, y_train, X_val, y_val, X_test, y_test
    
    return X_train, y_train, X_test, y_test


# ==========================================
# 2. MODEL PIPELINE BUILDING
# ==========================================

def build_xgboost_pipeline(numeric_features: list, categorical_features: list, 
                          xgb_params: dict = None):
    """
    Creates a Scikit-Learn Pipeline for an XGBoost model.
    The pipeline handles imputation, scaling, and encoding.
    
    Args:
        numeric_features (list): List of numerical column names.
        categorical_features (list): List of categorical column names.
        xgb_params (dict, optional): Hyperparameters to override XGBoost defaults.
        
    Returns:
        sklearn.pipeline.Pipeline: The untrained XGBoost model pipeline.
    """
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ]
    )

    # Improved default XGBoost parameters
    default_params = {
        'objective': 'binary:logistic',
        'eval_metric': 'logloss',
        'n_estimators': 500,  # Will use early stopping, so this is max
        'learning_rate': 0.05,
        'max_depth': 6,
        'min_child_weight': 3,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'gamma': 0.1,  # Minimum loss reduction for split
        'reg_alpha': 0.1,  # L1 regularization
        'reg_lambda': 1.0,  # L2 regularization
        'scale_pos_weight': 1.0,  # Handle class imbalance if needed
        'early_stopping_rounds': 50,  # Early stopping patience
        'use_label_encoder': False,
        'random_state': 42,
        'n_jobs': -1
    }
    
    if xgb_params:
        default_params.update(xgb_params)

    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', xgb.XGBClassifier(**default_params))
    ])
    
    return model


def fit_pipeline_with_early_stopping(pipeline, X_train, y_train, X_val=None, y_val=None, 
                                     verbose=False):
    """
    Fits a sklearn pipeline containing XGBoost with early stopping.
    
    This function handles the complexity of using early stopping with sklearn pipelines
    by pre-fitting the preprocessor and then training XGBoost with the transformed data.
    
    Args:
        pipeline: sklearn Pipeline with 'preprocessor' and 'classifier' steps.
        X_train: Training features.
        y_train: Training labels.
        X_val: Validation features (optional).
        y_val: Validation labels (optional).
        verbose: Whether to print training progress.
    
    Returns:
        Fitted pipeline.
    """
    print("Fitting preprocessor on training data...")
    # Fit the preprocessor
    pipeline.named_steps['preprocessor'].fit(X_train)
    
    # Transform the data
    X_train_transformed = pipeline.named_steps['preprocessor'].transform(X_train)
    
    # Prepare eval_set for early stopping if validation data provided
    eval_set = None
    if X_val is not None and y_val is not None:
        X_val_transformed = pipeline.named_steps['preprocessor'].transform(X_val)
        eval_set = [(X_val_transformed, y_val)]
        xgb_classifier = pipeline.named_steps['classifier']
        early_stop_rounds = getattr(xgb_classifier, 'early_stopping_rounds', 50)
        print(f"Training XGBoost with early stopping (patience={early_stop_rounds})...")
    else:
        print("Training XGBoost without early stopping...")
    
    # Fit the classifier with early stopping
    if eval_set is not None:
        xgb_classifier = pipeline.named_steps['classifier']
        
        xgb_classifier.fit(
            X_train_transformed,
            y_train,
            eval_set=eval_set,
            verbose=verbose
        )
        
        # Report early stopping results if available
        if hasattr(xgb_classifier, 'best_iteration') and xgb_classifier.best_iteration is not None:
            best_iter = xgb_classifier.best_iteration
            n_estimators = xgb_classifier.n_estimators
            print(f"Early stopping triggered at iteration {best_iter} (out of {n_estimators} max)")
        else:
            print(f"Training completed with {xgb_classifier.n_estimators} estimators (no early stopping)")
    else:
        pipeline.named_steps['classifier'].fit(X_train_transformed, y_train)
        print(f"Training completed with {pipeline.named_steps['classifier'].n_estimators} estimators")
    
    return pipeline
    """
    Performs randomized search for hyperparameter tuning.
    
    Args:
        pipeline: The model pipeline to tune.
        X_train: Training features.
        y_train: Training labels.
        n_iter: Number of parameter settings sampled.
        cv: Number of cross-validation folds.
        scoring: Metric to optimize.
    
    Returns:
        Best estimator from the search.
    """
    param_distributions = {
        'classifier__max_depth': [4, 5, 6, 7, 8],
        'classifier__min_child_weight': [1, 3, 5, 7],
        'classifier__learning_rate': [0.01, 0.05, 0.1],
        'classifier__subsample': [0.7, 0.8, 0.9],
        'classifier__colsample_bytree': [0.7, 0.8, 0.9],
        'classifier__gamma': [0, 0.1, 0.2],
        'classifier__reg_alpha': [0, 0.1, 0.5],
        'classifier__reg_lambda': [0.5, 1.0, 2.0]
    }
    
    print(f"\nStarting RandomizedSearchCV with {n_iter} iterations and {cv}-fold CV...")
    
    random_search = RandomizedSearchCV(
        pipeline,
        param_distributions=param_distributions,
        n_iter=n_iter,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        random_state=42,
        verbose=1
    )
    
    random_search.fit(X_train, y_train)
    
    print(f"\nBest {scoring}: {random_search.best_score_:.4f}")
    print("Best parameters:")
    for param, value in random_search.best_params_.items():
        print(f"  {param}: {value}")
    
    return random_search.best_estimator_


# ==========================================
# 3. EVALUATION & xPts
# ==========================================

def calculate_xpts(df: pd.DataFrame, prob_col: str = 'PROBABILITY_MAKE', 
                   value_col: str = 'SHOT_VALUE') -> pd.DataFrame:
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

    df['xPts'] = df[prob_col] * df[value_col]
    df['ACTUAL_POINTS'] = df['SHOT_MADE_FLAG'] * df[value_col]
    
    return df


def evaluate_model_metrics(model, X_test, y_test, set_name="Test"):
    """
    Standard ML Evaluation: Accuracy, ROC-AUC, Classification Report.
    Returns probabilities and predictions for further analysis.
    """
    print("\n" + "="*60)
    print(f"STANDARD MODEL METRICS ({set_name} Set)")
    print("="*60)
    
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    brier = brier_score_loss(y_test, y_prob)
    
    print(f"Accuracy:     {acc:.4f}")
    print(f"ROC-AUC:      {auc:.4f}")
    print(f"Brier Score:  {brier:.4f} (lower is better)")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, digits=4))
    
    return y_prob, y_pred


def evaluate_game_totals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregates xPts and Actual Points per Game to evaluate 'Macro' performance.
    Plots Predicted Score vs Actual Score.
    
    Returns:
        pd.DataFrame: Game-level statistics for further analysis.
    """
    print("\n" + "="*60)
    print("GAME-LEVEL EVALUATION (Sum of xPts)")
    print("="*60)
    
    required_cols = ['GAME_ID', 'TEAM_ABBREVIATION', 'xPts', 'ACTUAL_POINTS']
    if not all(c in df.columns for c in required_cols):
        print(f"Error: Missing columns for game aggregation. Need: {required_cols}")
        return None

    game_stats = df.groupby(['GAME_ID', 'TEAM_ABBREVIATION']).agg(
        Predicted_Score=('xPts', 'sum'),
        Actual_Score=('ACTUAL_POINTS', 'sum'),
        Shot_Count=('xPts', 'count')
    ).reset_index()
    
    mae = mean_absolute_error(game_stats['Actual_Score'], game_stats['Predicted_Score'])
    r2 = r2_score(game_stats['Actual_Score'], game_stats['Predicted_Score'])
    
    print(f"Games Evaluated: {len(game_stats):,}")
    print(f"Mean Absolute Error (MAE): {mae:.2f} points per game")
    print(f"R² Score (Correlation):    {r2:.4f}")
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    scatter = ax.scatter(
        game_stats['Predicted_Score'], 
        game_stats['Actual_Score'],
        c=game_stats['Shot_Count'],
        cmap='viridis',
        alpha=0.6,
        s=50,
        edgecolors='black',
        linewidth=0.5
    )
    
    min_val = min(game_stats['Predicted_Score'].min(), game_stats['Actual_Score'].min())
    max_val = max(game_stats['Predicted_Score'].max(), game_stats['Actual_Score'].max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', 
            label='Perfect Prediction', linewidth=2, alpha=0.8)
    
    ax.set_title(f'Game Validation: Predicted (xPts) vs Actual Score\n'
                 f'MAE: {mae:.2f} pts | R²: {r2:.3f}', fontsize=14, fontweight='bold')
    ax.set_xlabel('Sum of xPts (Model Prediction)', fontsize=12)
    ax.set_ylabel('Actual Score (Real Game Result)', fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, linestyle='--', alpha=0.3)
    
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Shot Count', fontsize=10)
    
    plt.tight_layout()
    plt.show()
    
    return game_stats


def evaluate_calibration(df: pd.DataFrame, n_bins: int = 10) -> None:
    """
    Plots the Calibration Curve (Reliability Diagram) for All Shots, 
    and separately for 2-Pointers and 3-Pointers.
    """
    print("\n" + "="*60)
    print(f"CALIBRATION EVALUATION ({n_bins} Bins)")
    print("="*60)
    
    fig, ax = plt.subplots(figsize=(10, 7))
    
    ax.plot([0, 1], [0, 1], linestyle='--', color='gray', 
            linewidth=2, label='Perfectly Calibrated', alpha=0.7)
    
    def plot_curve(subset_df, label, color, marker='o'):
        if len(subset_df) == 0: 
            return
        
        y_true = subset_df['SHOT_MADE_FLAG']
        y_prob = subset_df['PROBABILITY_MAKE']
        
        prob_true, prob_pred = calibration_curve(
            y_true, y_prob, n_bins=n_bins, strategy='uniform'
        )
        brier = brier_score_loss(y_true, y_prob)
        
        ax.plot(prob_pred, prob_true, marker=marker, linewidth=2.5, 
                markersize=8, label=f'{label} (Brier: {brier:.4f})', color=color)

    # Plot all three curves
    plot_curve(df, "All Shots", "black", marker='o')
    
    df_2pt = df[df['SHOT_VALUE'] == 2]
    plot_curve(df_2pt, "2-Pointers", "steelblue", marker='s')
    
    df_3pt = df[df['SHOT_VALUE'] == 3]
    plot_curve(df_3pt, "3-Pointers", "forestgreen", marker='^')
    
    ax.set_title('Reliability Diagram (Calibration Curve)', fontsize=14, fontweight='bold')
    ax.set_xlabel('Mean Predicted Probability', fontsize=12)
    ax.set_ylabel('Fraction of Positives (Actual FG%)', fontsize=12)
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, linestyle='--', alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    print("\nProbability Distribution Summary:")
    print(df['PROBABILITY_MAKE'].describe())


def plot_feature_importance(model, feature_names: list = None, top_n: int = 20):
    """
    Plots feature importance from the trained XGBoost model.
    
    Args:
        model: Trained pipeline containing XGBoost classifier.
        feature_names: List of feature names after preprocessing.
        top_n: Number of top features to display.
    """
    print("\n" + "="*60)
    print(f"FEATURE IMPORTANCE (Top {top_n})")
    print("="*60)
    
    # Extract the XGBoost classifier from pipeline
    xgb_model = model.named_steps['classifier']
    
    # Get feature importances
    importances = xgb_model.feature_importances_
    
    # Get feature names from the preprocessor if not provided
    if feature_names is None:
        try:
            feature_names = model.named_steps['preprocessor'].get_feature_names_out()
        except:
            feature_names = [f'Feature_{i}' for i in range(len(importances))]
    
    # Create DataFrame and sort
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    }).sort_values('Importance', ascending=False).head(top_n)
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, 8))
    
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(importance_df)))
    bars = ax.barh(range(len(importance_df)), importance_df['Importance'], color=colors)
    
    ax.set_yticks(range(len(importance_df)))
    ax.set_yticklabels(importance_df['Feature'])
    ax.invert_yaxis()
    ax.set_xlabel('Importance (Gain)', fontsize=12)
    ax.set_title(f'Top {top_n} Most Important Features (XGBoost)', 
                 fontsize=14, fontweight='bold')
    ax.grid(axis='x', linestyle='--', alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return importance_df


def plot_roc_curves(y_test, y_prob_xgb, y_prob_baseline=None):
    """
    Plots ROC curves comparing XGBoost to a baseline (if provided).
    
    Args:
        y_test: True labels.
        y_prob_xgb: Predicted probabilities from XGBoost.
        y_prob_baseline: Predicted probabilities from baseline model (optional).
    """
    print("\n" + "="*60)
    print("ROC CURVE ANALYSIS")
    print("="*60)
    
    fig, ax = plt.subplots(figsize=(10, 7))
    
    # Plot baseline (no-skill)
    ax.plot([0, 1], [0, 1], linestyle='--', color='gray', 
            linewidth=2, label='No Skill (AUC=0.50)', alpha=0.7)
    
    # Plot XGBoost
    fpr_xgb, tpr_xgb, _ = roc_curve(y_test, y_prob_xgb)
    auc_xgb = roc_auc_score(y_test, y_prob_xgb)
    ax.plot(fpr_xgb, tpr_xgb, linewidth=2.5, 
            label=f'XGBoost (AUC={auc_xgb:.4f})', color='darkblue')
    
    # Plot baseline model if provided
    if y_prob_baseline is not None:
        fpr_base, tpr_base, _ = roc_curve(y_test, y_prob_baseline)
        auc_base = roc_auc_score(y_test, y_prob_baseline)
        ax.plot(fpr_base, tpr_base, linewidth=2.5, linestyle='--',
                label=f'Baseline (AUC={auc_base:.4f})', color='darkorange')
    
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('Receiver Operating Characteristic (ROC) Curve', 
                 fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=11)
    ax.grid(True, linestyle='--', alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    print(f"XGBoost AUC: {auc_xgb:.4f}")
    if y_prob_baseline is not None:
        print(f"Baseline AUC: {auc_base:.4f}")
        print(f"Improvement: {(auc_xgb - auc_base):.4f} ({((auc_xgb/auc_base - 1)*100):.2f}%)")


def plot_single_tree(model, tree_index=0, feature_names=None, max_depth=3, figsize=(20, 10)):
    """
    Visualizes a single tree from the XGBoost ensemble.
    
    Args:
        model: Trained pipeline containing XGBoost classifier.
        tree_index: Which tree to plot (0 to n_estimators-1).
        feature_names: List of feature names after preprocessing.
        max_depth: Maximum depth to display (for readability).
        figsize: Figure size tuple.
    """
    print("\n" + "="*60)
    print(f"SINGLE TREE VISUALIZATION (Tree #{tree_index})")
    print("="*60)
    
    try:
        import graphviz
    except ImportError:
        print("Error: graphviz package not installed.")
        print("Install with: pip install graphviz")
        print("Also ensure graphviz system package is installed:")
        print("  - Ubuntu/Debian: sudo apt-get install graphviz")
        print("  - macOS: brew install graphviz")
        print("  - Windows: Download from https://graphviz.org/download/")
        return
    
    # Extract the XGBoost classifier from pipeline
    xgb_model = model.named_steps['classifier']
    
    # Get feature names from the preprocessor if not provided
    if feature_names is None:
        try:
            feature_names = model.named_steps['preprocessor'].get_feature_names_out()
        except:
            feature_names = None
    
    # Validate tree_index
    n_trees = len(xgb_model.get_booster().get_dump())
    if tree_index >= n_trees:
        print(f"Warning: tree_index {tree_index} out of range. Model has {n_trees} trees.")
        tree_index = 0
        print(f"Using tree_index = {tree_index}")
    
    print(f"Visualizing tree {tree_index} out of {n_trees} total trees")
    print(f"Max depth for display: {max_depth} levels")
    
    # Create the graph
    graph = xgb.to_graphviz(
        xgb_model,
        num_trees=tree_index,
        rankdir='TB',  # Top to Bottom layout
        **({'fmap': ''} if feature_names is None else {}),
        yes_color='#6baed6',
        no_color='#fb6a4a'
    )
    
    # Customize graph appearance
    graph.graph_attr.update({
        'dpi': '100',
        'bgcolor': 'white',
        'rankdir': 'TB'
    })
    graph.node_attr.update({
        'shape': 'box',
        'style': 'rounded,filled',
        'fillcolor': '#e5f5e0',
        'fontname': 'helvetica',
        'fontsize': '10'
    })
    graph.edge_attr.update({
        'fontname': 'helvetica',
        'fontsize': '9'
    })
    
    # Display the graph
    print("\nTree structure:")
    print("  - Blue edges: Condition is True (Yes)")
    print("  - Red edges: Condition is False (No)")
    print("  - Leaf values indicate contribution to log-odds")
    
    # For Jupyter notebooks, this will render inline
    # For scripts, you may need to save and open separately
    try:
        from IPython.display import display
        display(graph)
    except:
        # If not in Jupyter, save to file
        output_file = f'xgboost_tree_{tree_index}'
        graph.render(output_file, format='png', cleanup=True)
        print(f"\nTree saved to: {output_file}.png")
    
    return graph


def plot_precision_recall_curve(y_test, y_prob):
    """
    Plots the Precision-Recall curve.
    Useful for imbalanced datasets where ROC can be optimistic.
    
    Args:
        y_test: True labels.
        y_prob: Predicted probabilities.
    """
    print("\n" + "="*60)
    print("PRECISION-RECALL CURVE")
    print("="*60)
    
    precision, recall, thresholds = precision_recall_curve(y_test, y_prob)
    avg_precision = average_precision_score(y_test, y_prob)
    
    # Baseline is the proportion of positive class
    baseline_precision = y_test.mean()
    
    fig, ax = plt.subplots(figsize=(10, 7))
    
    ax.plot([0, 1], [baseline_precision, baseline_precision], 
            linestyle='--', color='gray', linewidth=2, 
            label=f'No Skill (AP={baseline_precision:.3f})', alpha=0.7)
    
    ax.plot(recall, precision, linewidth=2.5, color='darkgreen',
            label=f'XGBoost (AP={avg_precision:.4f})')
    
    ax.set_xlabel('Recall', fontsize=12)
    ax.set_ylabel('Precision', fontsize=12)
    ax.set_title('Precision-Recall Curve', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=11)
    ax.grid(True, linestyle='--', alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    print(f"Average Precision Score: {avg_precision:.4f}")
    print(f"Baseline (No Skill):     {baseline_precision:.4f}")