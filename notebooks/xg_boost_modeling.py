# ---
# jupyter:
#   kernelspec:
#     display_name: shot-decision-optimizer
#     language: python
#     name: python3
#   language_info:
#     codemirror_mode:
#       name: ipython
#       version: 3
#     file_extension: .py
#     mimetype: text/x-python
#     name: python
#     nbconvert_exporter: python
#     pygments_lexer: ipython3
#     version: 3.11.13
# ---

# %% [markdown]
# # NBA Shot Decision Optimizer: XGBoost Model Training & Evaluation
#
# In this notebook, we train an **XGBoost Model** to predict the probability of a shot being made ($P(\text{Make})$). This serves as a more powerful alternative to the baseline logistic regression model.
#
# The evaluation process mirrors the one used for logistic regression to ensure a fair comparison, with additional advanced visualizations.
#
# ### Table of Contents
# 1.  **Setup & Data Loading**: Importing utils and loading the feature-engineered dataset.
# 2.  **Preprocessing**: Cleaning and splitting into Training, Validation, and Test sets.
# 3.  **Model Pipeline**: Building the pipeline with improved hyperparameters and optional tuning.
# 4.  **Training with Early Stopping**: Using validation set to prevent overfitting.
# 5.  **Standard Metrics**: Accuracy, ROC-AUC, and Brier Score.
# 6.  **Advanced Visualizations**:
#     - Feature Importance Analysis
#     - Single Tree Visualization (Graphviz)
#     - ROC Curve Comparison
#     - Precision-Recall Curve
# 7.  **Advanced Evaluation (xPts)**: Aggregation at the Game Level.
# 8.  **Calibration**: Checking probability reliability (Reliability Diagram).
# 9.  **Shot Quality Insights**: Best and worst decisions.

# %%
import pandas as pd
import sys
import os
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, accuracy_score

# Add root directory to path to allow importing 'utils'
project_root = os.path.abspath(os.path.join(os.getcwd(), '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

# Import our custom XGBoost modules
from utils import xg_boost_modeling_utils as xgb_utils

# Pandas settings for better readability
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)

print("Setup complete. XGBoost utils loaded.")

# %% [markdown]
# ## 1. Load Data
# We load the same feature-engineered dataset used for the logistic regression model.

# %%
# Path to file (from Feature Engineering step)
INPUT_FILE = '../data/processed/nba_processed_shot_data.parquet'

print(f"Loading data from: {INPUT_FILE} ...")
if not os.path.exists(INPUT_FILE):
    print(f"Error: File not found: {INPUT_FILE}")
else:
    df = pd.read_parquet(INPUT_FILE)
    print(f"Dataset loaded: {len(df):,} shots across {df['SEASON'].nunique()} seasons.")
    print(f"Class balance: {df['SHOT_MADE_FLAG'].value_counts(normalize=True)}")

# %% [markdown]
# ## 2. Preprocessing & Split
# We perform cleaning and chronological splitting with an added **validation set** for better model selection and early stopping.
#
# 1.  **Cleaning:** Remove metadata and leaky features.
# 2.  **Chronological Split:** 
#     - Train on seasons before 2023-24
#     - Validation on 2023-24 (for early stopping and hyperparameter validation)
#     - Test on 2024-25 (final evaluation)

# %%
df_model = xgb_utils.clean_data_for_training(df)
print(f"\nFeatures for model: {len(df_model.columns)} columns")
print(f"Sample features: {df_model.columns[:10].tolist()}...")

# Split into Train, Validation, and Test
VALIDATION_SEASON = '2023-24'  # Used for early stopping
TEST_SEASON = '2024-25'  # Final evaluation

print(f"\nSplitting data into Train/Validation/Test sets...")
X_train, y_train, X_val, y_val, X_test, y_test = xgb_utils.split_data_by_season(
    df_model, 
    split_season=TEST_SEASON,
    validation_season=VALIDATION_SEASON
)

print(f"\nTraining Size:   {len(X_train):,} shots")
print(f"Validation Size: {len(X_val):,} shots (Season {VALIDATION_SEASON})")
print(f"Test Size:       {len(X_test):,} shots (Season {TEST_SEASON})")

# Calculate class weights for potential imbalance handling
pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
print(f"\nClass imbalance ratio (neg/pos): {pos_weight:.2f}")

# %% [markdown]
# ## 3. Model Pipeline & Training
#
# We use **XGBoost** with improved defaults and **early stopping** to prevent overfitting.
# The pipeline structure remains consistent for reproducibility.

# %%
# Automatic detection of column types
num_feats, cat_feats = xgb_utils.get_feature_lists(X_train)

print(f"\nFeature Types:")
print(f"  Numerical:   {len(num_feats)} features")
print(f"  Categorical: {len(cat_feats)} features")

# Build XGBoost Pipeline with improved parameters
# Optionally adjust scale_pos_weight for class imbalance
xgb_params = {
    'scale_pos_weight': pos_weight if pos_weight > 1.5 else 1.0,
    'n_estimators': 1000  # Will use early stopping in training function
}

model_pipeline = xgb_utils.build_xgboost_pipeline(num_feats, cat_feats, xgb_params)

print("\nBuilding XGBoost pipeline with improved hyperparameters...")
print(f"Scale pos weight: {xgb_params['scale_pos_weight']:.2f}")

# %% [markdown]
# ### Training with Early Stopping
# We use the validation set to monitor performance and stop training when the model stops improving.

# %%
print("\n" + "="*60)
print("TRAINING XGBOOST MODEL")
print("="*60)

# Use the helper function to train with early stopping
model_pipeline = xgb_utils.fit_pipeline_with_early_stopping(
    model_pipeline,
    X_train,
    y_train,
    X_val,
    y_val,
    verbose=False
)

print(f"\nTraining complete!")

# %% [markdown]
# ## 4. Standard Evaluation on Validation Set
# First, let's check performance on the validation set to ensure the model generalizes well.

# %%
y_prob_val, y_pred_val = xgb_utils.evaluate_model_metrics(
    model_pipeline, X_val, y_val, set_name="Validation"
)

# %% [markdown]
# ## 5. Standard Evaluation on Test Set
# Now we evaluate on the held-out test set (Season 2024-25).

# %%
y_prob_test, y_pred_test = xgb_utils.evaluate_model_metrics(
    model_pipeline, X_test, y_test, set_name="Test"
)

# %% [markdown]
# ## 6. Advanced Visualizations
#
# ### 6.1 Feature Importance Analysis
# Understanding which features drive the model's predictions is critical for interpretability.

# %%
feature_importance_df = xgb_utils.plot_feature_importance(
    model_pipeline, 
    top_n=25
)

# Display top features with their importance values
print("\nTop 10 Most Important Features:")
print(feature_importance_df.head(10).to_string(index=False))

# %% [markdown]
# **Interpretation:** 
# - Features at the top have the highest impact on the model's predictions.
# - Look for engineered features (rolling averages, game context) vs. raw features.
# - This helps validate that our feature engineering is adding value.

# %% [markdown]
# ### 6.2 Single Tree Visualization
# XGBoost builds an ensemble of decision trees. Let's visualize one tree to understand 
# how the model makes decisions at a granular level.

# %%
# Visualize the first tree (tree_index=0)
# Note: If graphviz is not installed, this will print installation instructions
tree_graph = xgb_utils.plot_single_tree(
    model_pipeline,
    tree_index=0,  # First tree in the ensemble
    max_depth=3    # Limit depth for readability
)

# You can also visualize other trees, e.g.:
# tree_graph = xgb_utils.plot_single_tree(model_pipeline, tree_index=10, max_depth=4)

# %% [markdown]
# **Interpretation:**
# - Each node shows a feature and split condition (e.g., "SHOT_DISTANCE < 15.5")
# - **Blue edges** (Yes): Follow when condition is True
# - **Red edges** (No): Follow when condition is False  
# - **Leaf nodes** show the output value (contribution to final prediction)
# - Multiple trees are combined additively to produce the final probability
# - Notice which features appear at the top of the tree (most important splits)

# %% [markdown]
# ### 6.3 ROC Curve Analysis
# The ROC curve shows the trade-off between true positive rate and false positive rate.
# A curve closer to the top-left corner indicates better performance.

# %%
# For comparison, we could load baseline predictions here if available
# For now, we'll just plot XGBoost
xgb_utils.plot_roc_curves(y_test, y_prob_test)

# %% [markdown]
# **Interpretation:**
# - AUC (Area Under Curve) summarizes the model's ability to discriminate between makes and misses.
# - AUC > 0.70 is generally considered good for sports prediction tasks.
# - Compare this to the baseline logistic regression to quantify improvement.

# %% [markdown]
# ### 6.4 Precision-Recall Curve
# For shot prediction, we care about both precision (when we predict a make, are we right?) 
# and recall (do we identify all the makes?). This is especially important if the classes are imbalanced.

# %%
xgb_utils.plot_precision_recall_curve(y_test, y_prob_test)

# %% [markdown]
# **Interpretation:**
# - The precision-recall curve is especially informative for imbalanced datasets.
# - Average Precision (AP) is a single number summarizing the curve.
# - Higher precision at high recall thresholds means the model is confident in its predictions.

# %% [markdown]
# ## 7. Advanced Evaluation: xPts & Game Totals
#
# We calculate **Expected Points (xPts)** and aggregate to the game level. A good model's aggregated xPts should correlate strongly with the actual final scores.
# $$\text{xPts} = P(\text{Make}) \times \text{Shot Value} (2 \text{ or } 3)$$

# %%
print("\n" + "="*60)
print("PREPARING EVALUATION DATAFRAME")
print("="*60)

# 1. Prepare DataFrame for analysis
df_eval = X_test.copy()
df_eval['PROBABILITY_MAKE'] = y_prob_test
df_eval['SHOT_MADE_FLAG'] = y_test

# 2. Restore Metadata (Game ID, Team, Shot Value)
metadata_cols = ['GAME_ID', 'TEAM_ABBREVIATION', 'SHOT_VALUE', 'GAME_DATE']
for col in metadata_cols:
    if col in df.columns:
        df_eval[col] = df.loc[df_eval.index, col]

# 3. Calculate xPts
df_eval = xgb_utils.calculate_xpts(df_eval)

print(f"Evaluation DF ready: {len(df_eval):,} shots")
print("\nSample predictions:")
print(df_eval[['GAME_ID', 'TEAM_ABBREVIATION', 'SHOT_VALUE', 
               'PROBABILITY_MAKE', 'xPts', 'ACTUAL_POINTS']].head(10))

# 4. Aggregation per Game and Plotting
game_stats = xgb_utils.evaluate_game_totals(df_eval)

# %% [markdown]
# **Interpreting the Plot:**
# * The R² score and MAE give us a quantitative measure of how well the model predicts game outcomes at a macro level.
# * A tight cluster of points around the red diagonal line indicates strong correlation and accurate predictions.
# * Points colored by shot count show whether teams with more shots are predicted more accurately.

# %% [markdown]
# ## 8. Calibration (Reliability Diagram)
#
# We check if the probabilities from the XGBoost model are reliable. For example, if the model predicts a 40% chance for a set of shots, did about 40% of them actually go in?

# %%
xgb_utils.evaluate_calibration(df_eval, n_bins=10)

# %% [markdown]
# **Interpretation:**
# * The **Brier Score** measures the accuracy of probabilistic predictions. Lower is better.
# * Curves close to the diagonal gray line indicate **well-calibrated** probabilities.
# * Separate curves for 2-pointers and 3-pointers reveal if the model is more/less calibrated for different shot types.
# * If the curve is below the diagonal, the model is **overconfident**; if above, it's **underconfident**.

# %% [markdown]
# ## 9. Shot Quality Insights
#
# Let's examine the shots our XGBoost model identified as having the highest and lowest expected point values.

# %%
print("\n" + "="*60)
print("SHOT QUALITY INSIGHTS (XGBoost Model)")
print("="*60)

# Add useful context columns if available
display_cols = ['TEAM_ABBREVIATION', 'SHOT_VALUE', 'PROBABILITY_MAKE', 
                'xPts', 'SHOT_MADE_FLAG', 'ACTUAL_POINTS']

# Add distance or other context if available
if 'SHOT_DISTANCE' in df_eval.columns:
    display_cols.insert(3, 'SHOT_DISTANCE')

print("\n--- Top 10 Best Shot Decisions (Highest xPts) ---")
best_shots = df_eval.sort_values(by='xPts', ascending=False)[display_cols].head(10)
print(best_shots.to_string(index=False))

print("\n--- Top 10 Worst Shot Decisions (Lowest xPts) ---")
worst_shots = df_eval.sort_values(by='xPts', ascending=True)[display_cols].head(10)
print(worst_shots.to_string(index=False))

# Summary statistics
print("\n--- xPts Distribution Summary ---")
print(df_eval['xPts'].describe())
print(f"\nMean xPts by Shot Value:")
print(df_eval.groupby('SHOT_VALUE')['xPts'].mean())

# %% [markdown]
# **Key Insights:**
# - **Best Decisions**: High-probability shots (likely close to the basket, open looks).
# - **Worst Decisions**: Low-probability shots (contested, long-distance, poor timing).
# - The model can help identify shot quality in real-time for coaching decisions.

# %% [markdown]
# ## 10. Optional: Hyperparameter Tuning
#
# If you want to squeeze out additional performance, uncomment the following cell to run randomized search.
# **Warning:** This can take 10-30 minutes depending on your dataset size and CV folds.

# %%
# Uncomment to enable hyperparameter tuning
# print("\n" + "="*60)
# print("HYPERPARAMETER TUNING (Optional)")
# print("="*60)
# 
# tuned_model = xgb_utils.tune_xgboost_hyperparameters(
#     model_pipeline, 
#     X_train, 
#     y_train,
#     n_iter=20,  # Increase for more thorough search
#     cv=3,
#     scoring='roc_auc'
# )
# 
# # Re-evaluate with tuned model
# print("\nEvaluating tuned model on test set...")
# y_prob_tuned, y_pred_tuned = xgb_utils.evaluate_model_metrics(
#     tuned_model, X_test, y_test, set_name="Test (Tuned)"
# )

# %% [markdown]
# ## Summary
#
# In this notebook, we:
# 1.  Built an improved XGBoost pipeline with better hyperparameters
# 2.  Used early stopping with a validation set to prevent overfitting
# 3.  Evaluated the model using multiple metrics (Accuracy, ROC-AUC, Brier Score)
# 4.  Created advanced visualizations:
#    - Feature importance analysis
#    - Single decision tree visualization
#    - ROC curves
#    - Precision-Recall curves
# 5.  Validated game-level prediction accuracy (xPts vs Actual Score)
# 6.  Checked probability calibration
# 7.  Identified high and low quality shots
#
# ### Next Steps:
# - Compare XGBoost performance to the baseline logistic regression
# - Use the model for real-time shot recommendation during games
# - Integrate player-specific features for personalized recommendations
# - Deploy the model as an API for a shot-decision app

# %%
print("\n" + "="*60)
print("NOTEBOOK COMPLETE")
print("="*60)
print(f"Final Test ROC-AUC: {roc_auc_score(y_test, y_prob_test):.4f}")
print(f"Final Test Accuracy: {accuracy_score(y_test, y_pred_test):.4f}")
print("\nModel ready for deployment or further analysis.")
