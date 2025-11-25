# ---
# jupyter:
#   kernelspec:
#     display_name: Python (shot-decision-optimizer)
#     language: python
#     name: shot-decision-optimizer
#   language_info:
#     codemirror_mode:
#       name: ipython
#       version: 3
#     file_extension: .py
#     mimetype: text/x-python
#     name: python
#     nbconvert_exporter: python
#     pygments_lexer: ipython3
#     version: 3.12.6
# ---

# %% [markdown]
#
#
# ![nba park sdo](images/nba_park_sdo.png)
#
# ---

# %% [markdown]
# ## From Intuition to Efficiency: A Data-Driven Approach to NBA Shot Selection
#
# **Course:** Projekt Big Data  
# **Professor:** Prof. Valentin Protschky  
#
# **Team Members:**  
# All members are students at the University of Applied Sciences Munich, pursuing a Bachelor of Science in Data Science & Scientific Computing.
#
# - Melih Koc  
# - Furkan Aksakal  
# - Enes Yasaroglu  
#
# ---

# %% [markdown]
# ## TABLE OF CONTENT

# %% [markdown]
# 1. [Introduction](#1-introduction)
#    - [Project Context & Motivation](#11-project-context--motivation)
#    - [Objective: The Shot Decision Optimizer](#12-objective-the-shot-decision-optimizer)
#    - [Methodology Overview](#13-methodology-overview)
#
# 2. [Setup & Libraries](#2-setup--libraries)
#    - [Importing Required Libraries](#21-importing-required-libraries)
#    - [Environment Configuration](#22-environment-configuration)
#
# 3. [Data Loading](#3-data-loading)
#    - [Accessing the NBA Stats API](#31-accessing-the-nba-stats-api)
#    - [Loading ShotChartDetails](#32-loading-shotchartdetails)
#    - [Loading Play-by-Play Data](#33-loading-play-by-play-data)
#
# 4. [Exploratory Data Analysis (EDA)](#4-exploratory-data-analysis-eda)
#    - [Data Structure & Missing Values](#41-data-structure--missing-values)
#    - [Distribution of Shots](#42-distribution-of-shots)
#    - [Shot Distance Analysis](#43-shot-distance-analysis)
#    - [Field Goal Percentage (FG%) Analysis](#44-fg-analysis)
#    - [Shot Locations (Hexbin & Heatmaps)](#45-shot-locations-hexbin--heatmaps)
#    - [Trends Across Seasons](#46-trends-across-seasons)
#
# 5. [Feature Engineering](#5-feature-engineering)
#    - [Spatial Features](#51-spatial-features)
#    - [Game Context Features](#52-game-context-features)
#    - [Player & Team Features](#53-player--team-features)
#    - [Target Variable: Make / Miss](#54-target-variable-make--miss)
#    - [Constructing the xPTS Metric](#55-constructing-the-xpts-metric)
#
# 6. [Modeling](#6-modeling)
#    - [Train-Test Split](#61-train-test-split)
#    - [Baseline Model: Logistic Regression](#62-baseline-model-logistic-regression)
#    - [Advanced Model: XGBoost](#63-advanced-model-xgboost)
#    - [Hyperparameter Tuning](#64-hyperparameter-tuning)
#    - [Model Interpretability](#65-model-interpretability)
#
# 7. [Model Evaluation](#7-model-evaluation)
#    - [Accuracy, Precision, Recall](#71-accuracy-precision-recall)
#    - [AUC-ROC](#72-auc-roc)
#    - [Calibration Curves](#73-calibration-curves)
#    - [Error Analysis](#74-error-analysis)
#
# 8. [Shot Decision Optimizer](#8-shot-decision-optimizer)
#    - [Computing xPTS](#81-computing-xpts)
#    - [Low-Value vs. High-Value Shots](#82-low-value-vs-high-value-shots)
#    - [Scenario-Based Examples](#83-scenario-based-examples)
#
# 9. [Dashboard & Insights](#9-dashboard--insights)
#    - [Dashboard Design](#91-dashboard-design)
#    - [Interactive Visualizations](#92-interactive-visualizations)
#    - [Recommendations](#93-recommendations)
#
# 10. [Conclusion](#10-conclusion)
#     - [Summary of Findings](#101-summary-of-findings)
#     - [Limitations](#102-limitations)
#     - [Next Steps](#103-next-steps)
#
# ---
#
# ### Appendix
# - [Full Feature Dictionary](#a1-full-feature-dictionary)
# - [API Documentation](#a2-api-documentation)
# - [Mathematical Definitions](#a3-mathematical-definitions)
# - [References](#a4-references)
#
#

# %% [markdown]
# ---

# %% [markdown]
# ## 1. Introduction

# %% [markdown]
# ---

# %% [markdown]
#
# ### 1.1 Project Context & Motivation

# %% [markdown]
# *A season can hinge on one bad shot.*  
# Throughout NBA history, poorly selected attempts in decisive moments have led to substantial sporting and financial consequences. Traditionally, shot selection has relied more on intuition, emotional momentum, or situational improvisation than on objective, data-driven reasoning.
#
# While other sports have long embraced advanced metrics—such as **xG (Expected Goals)** in football or **WAR (Wins Above Replacement)** in baseball—basketball still lacks comparable real-time analytical depth. This project aims to help close that gap by shifting from static post-game heatmaps toward **predictive, context-aware analytics**.
#
# ---

# %% [markdown]
# ### 1.2 Objective: The Shot Decision Optimizer

# %% [markdown]
# The purpose of this notebook is to develop a machine learning model that functions as a **Shot Decision Optimizer**.
#
# By leveraging historical shot data, we estimate **xPTS (Expected Points)** for every potential attempt.  
# This metric helps identify systematically low-value shots and supports improved decision-making—ultimately increasing a team's effective Field Goal Percentage (eFG%) through clearer, data-driven insight into shot quality.
#
# ---

# %% [markdown]
# ### 1.3 Methodology Overview

# %% [markdown]
# To build this optimization framework, the notebook follows a structured workflow:
#
# - **Data Basis:**  
#   We use the **NBA Stats API**, providing a dataset of more than **200,000 shots per season**, combining Play-by-Play logs and ShotChartDetails.
#
# - **Feature Engineering:**  
#   Over 30 contextual and spatial features are processed, including XY-coordinates, shot clock status, and score differential.
#
# - **Modeling:**  
#   Two model families are employed:  
#   - **Logistic Regression** for interpretability  
#   - **XGBoost** for modeling complex non-linear patterns  
#
# This analysis represents the backend foundation for an interactive dashboard aimed at providing actionable insights for analysts, coaches, and players.
#
# ---

# %% [markdown]
# ## 2. Setup & Libraries

# %% [markdown]
# ---

# %% [markdown]
# ### 2.1 Importing Required Libraries

# %%
import pandas as pd
pd.set_option('display.max_columns', None)
from IPython.display import display
import numpy as np
import matplotlib.pyplot as plt

import seaborn as sns
from pathlib import Path
import sys
sys.path.append("../utils")
from eda_utils import *
from feature_engineering_utils import *
from load_data_utils import *
import warnings

# %% [markdown]
# ---

# %% [markdown]
# ### 2.2 Environment Configuration

# %%
warnings.filterwarnings("ignore")

sns.set_theme(style="darkgrid")
plt.rcParams.update({
    "figure.figsize": (10, 6),
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "legend.fontsize": 10,
})

FIGURES_DIR = Path("../figures/eda")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# %% [markdown]
# ---

# %% [markdown]
# ## 3. Data Loading

# %% [markdown]
# ---

# %% [markdown]
# ### 3.1 Accessing the NBA Stats API

# %% [markdown]
# ---

# %% [markdown]
# Load all NBA Shots from Season 2019-20 to 2024-25 from the Shot Chart Detail endpoint of the NBA_API

# %%
#create_comprehensive_nba_dataset(
#    start_year=2019,
#    end_year=2025,
#    path="../data/raw")

# %% [markdown]
# This function also adds the column `SEASON` (e.g. '2019-20') since it could be useful for the Exploratory Data Analysis

# %% [markdown]
# ---

# %% [markdown]
# Load all NBA Play-By-Play Data from Season 2019-20 to 2024-25 from the Play-By-Play-V3 endpoint of the NBA_API

# %%
#create_nba_playbyplay_dataset(start_year=2019, end_year=2025)

# %% [markdown]
# ---

# %% [markdown]
# ### 3.2 Loading ShotChartDetails

# %%
shot_data = load_data(file_path="../data/raw/nba_raw_shot_data.parquet")

# %% [markdown]
# ---

# %% [markdown]
# ### 3.3 Loading Play-By-Play

# %%
pbp_data = load_data(file_path="../data/raw/nba_raw_pbp_data.parquet")

# %% [markdown]
# ---

# %% [markdown]
# ## NBA API: Shot Chart Detail – Field Explanations
#
# Below is a detailed description of the columns of the NBA *ShotChartDetail* endpoint. These explanations are based on the nba_api documentation. 
#
# | Column | Description |
# |---|---|
# | **GRID_TYPE** | Indicates the kind of data grid used for shot chart aggregation (e.g., “Shot Chart Detail”). |
# | **GAME_ID** | Unique identifier for the game (e.g., “0021500002”). |
# | **GAME_EVENT_ID** | The event number in the game’s play-by-play log corresponding to the shot attempt. |
# | **PLAYER_ID** | Unique identifier for the player who attempted the shot. |
# | **PLAYER_NAME** | Full name of the player. |
# | **TEAM_ID** | Unique identifier for the team of the shooter. |
# | **TEAM_NAME** | Name of the team (e.g., “Golden State Warriors”). |
# | **PERIOD** | Quarter or overtime period in which the shot was taken (1 = 1st quarter, etc.). |
# | **MINUTES_REMAINING** | Minutes left in the current period when the shot was attempted. |
# | **SECONDS_REMAINING** | Seconds left in the current minute when the shot was attempted. |
# | **EVENT_TYPE** | Indicates the type of shot event. In the Shot Chart Detail dataset, this is always a shot attempt, either made or missed. |
# | **ACTION_TYPE** | More granular description of the shot action, such as “Jump Shot”, “Layup”, “Dunk”, etc. |
# | **SHOT_TYPE** | The shot category from an outcome perspective, usually “2PT Field Goal” or “3PT Field Goal”. |
# | **SHOT_ZONE_BASIC** | Broad spatial classification of the shot location, e.g. “In the Paint (Non-RA)”, “Mid-Range”, “Above the Break 3” etc. |
# | **SHOT_ZONE_AREA** | More specific area within the basic zone, such as “Left Side Center”, “Right Side Center”, etc. |
# | **SHOT_ZONE_RANGE** | Distance-based zone category, e.g. “Less Than 8 ft”, “16-24 ft”, “24+ ft”. |
# | **SHOT_DISTANCE** | Numeric distance (in feet) from the basket where the shot was taken. |
# | **LOC_X** | X-coordinate of the shot on the court (relative to basket center). |
# | **LOC_Y** | Y-coordinate of the shot on the court (relative to basket center). |
# | **SHOT_ATTEMPTED_FLAG** | Binary flag (0/1) – indicates whether a shot was attempted (always 1). |
# | **SHOT_MADE_FLAG** | Binary flag (0/1) – indicates whether the shot was made (1 = made, 0 = missed). |
# | **GAME_DATE** | Date of the game when the shot was taken. |
# | **HTM** | The home team’s abbreviation or ID in that game. (“Home Team Marker”) |
# | **VTM** | The away team’s abbreviation or ID in that game. (“Visiting Team Marker”) |
# | **PLAYER_SEASON_FG_PCT** | The player's field goal percentage for the season. *(added later.)*|
# | **PLAYER_SEASON_3P_PCT** | The player's 3-point field goal percentage for the season. *(added later.)* |
# | **PLAYER_SEASON_FT_PCT** | The player’s free throw percentage for the season. *(added later.)* |
# | **SEASON** | The NBA season in which the shot occurred (e.g., “2023-24”). |
#
# ---
#
# ### Notes / Tips
#
# - `SHOT_ZONE_BASIC`, `SHOT_ZONE_AREA`, and `SHOT_ZONE_RANGE` give **hierarchical spatial information**: from broad (basic zone) to more fine-grained (area) and then distance-based (range).  
# - `LOC_X` and `LOC_Y` are super helpful for **plotting actual shot charts** on a basketball court.  
# - `PERIOD`, `MINUTES_REMAINING` and `SECONDS_REMAINING` let you reconstruct **when** in the game each shot was taken.  
# - `ACTION_TYPE` gives a more descriptive view of *how* the shot was taken — very useful for shot selection analysis.  
# - The “season percentage” fields (`PLAYER_SEASON_FG_PCT`, etc.) are typically **derived by aggregating other data**, not always returned by the API by default

# %% [markdown]
# ---

# %% [markdown]
# ## 4. Exploratory Data Analysis (EDA)

# %% [markdown]
# ---

# %% [markdown]
# ### 4.1 Data Structure & Missing Values

# %% [markdown]
# ---

# %% [markdown]
# #### Shape & Memory Usage Overview

# %%
summarize_data(shot_data)

# %% [markdown]
# ---

# %% [markdown]
# #### Detailed Exploration

# %%
explore_data(shot_data)

# %% [markdown]
# ---

# %% [markdown]
# #### Datetype Column Transformation

# %%
shot_data["GAME_DATE"] = pd.to_datetime(shot_data["GAME_DATE"])

# %% [markdown]
# ---

# %% [markdown]
# #### Duplicate Analysis

# %%
summarize_duplicates(shot_data)

# %% [markdown]
# ---

# %% [markdown]
# #### Datatypes and Statistics

# %%
summarize_data_types_and_stats(shot_data)

# %% [markdown]
# ---

# %% [markdown]
# #### Outlier Analysis

# %%
detect_outliers_iqr(shot_data)

# %% [markdown]
# ---

# %% [markdown]
# ### 4.2 Distribution of Shots

# %%
plot_shot_count_per_season(shot_data)

# %%
plot_shot_type_distribution(shot_data)


# %%
plot_top_action_types(shot_data)

# %%
plot_made_shots_per_team(shot_data)

# %% [markdown]
# ---

# %% [markdown]
# ### 4.3 Shot Distance Analysis

# %%
plot_shot_distance_hist(shot_data)

# %% [markdown]
# Modern NBA offenses prioritize high-efficiency shots; either at the rim or from beyond the arc while mid-range attempts have steadily declined in frequency.

# %%
plot_shot_distance_by_type(shot_data)


# %% [markdown]
# #### Shot Distance Distribution by Shot Type
#
# * **2PT Field Goals** show a **wide spread** of distances: the median sits around **4 ft** (paint touches), but the IQR stretches from the rim to about **10 ft**, and whiskers approach **22 ft**, reflecting a mix of paint finishes and mid-range pull-ups. Limited by the 3PT line.
# * **3PT Field Goals** are densely grouped just outside the arc (typically **24–26 ft**), with minimal distance variation—the IQR remains tight, highlighting consistent spacing. Only a few attempts are from beyond 30 ft, usually as last-second heaves before the buzzer.
#
# -> 2PT shots range from close-range layups to deep mid-range attempts, while 3PT shots are typically intentional and tightly clustered in distance near the arc.
#

# %% [markdown]
# ---

# %% [markdown]
# ### 4.4 Field Goal Percentage (FG%) Analysis

# %%
# 2x2 Figure erstellen
fig, axes = plt.subplots(2, 2, figsize=(16,12))
ax1, ax2, ax3, ax4 = axes.flatten()

# Die FG%-Plots auf die Subplots zeichnen
plot_shot_distance_fg(shot_data, ax=ax1)   # FG% nach Distanz
plot_time_pressure(shot_data, ax=ax2)     # FG% nach Time Pressure
plot_zone_efficiency(shot_data, ax=ax3)    # FG% nach Zone
plot_period_effect(shot_data, ax=ax4)      # FG% nach Period

# Layout anpassen
plt.tight_layout()
plt.show()

# %% [markdown]
# #### FG% by Distance Bin
# * **Rim shots (0–2 ft)** convert at the highest rate (≈ 73%).
# * There’s a steep dropoff on “short twos” (2–4 ft → ~ 55%), then a leveling around ~ 42–45% from 6–18 ft.
# * Beyond ~18 ft, efficiency declines steadily, ending under 20% at 36–39 ft.
# * This reinforces the premium on rim proximity and the penalty for long-distance attempts.
#
#
#
# #### FG% by Remaining Shot Clock and Period
# * Across most periods (1–4,6), FG% **rises** from the first 5 sec (~30%) to the 10–15 sec window (~45–50%), then plateaus around ~45–48% for the rest of the clock.
# * Early-clock (0–5 sec) makes are lowest—reflecting hurried, highly contested or transition attempts.
# * Late-clock consistency suggests teams settle into their offense before the final 10 sec.
# * Be aware: Period 7 (triple overtime) shows fluctuating FG% due to a tiny sample size—only a handful of games reach this point.
#
#
#
# #### FG% by Shot Zone
# * As expected, shots in the **restricted area** dominate in efficiency.
# * Paint-area twos (non-RA) are ~43%, outperforming all threes.
# * **Corner threes** (~39%) are slightly more efficient than above-break threes (~36%).
#
#
# #### FG% by Period (Including OT)
# * Quarters 1–4 hover around ~46–47%.
# * Efficiency dips in the first two OTs (Periods 5–6), likely from fatigue or higher‐pressure looks.
# * Period 7 rebounds, but that bin is very small.
#
#

# %% [markdown]
# ---

# %% [markdown]
# ### 4.5 Shot Locations (Hexbin & Heatmaps)

# %% [markdown]
# ---

# %%
PLAYERS_OF_INTEREST = [
    "LeBron James",
    "Stephen Curry",
    "James Harden",
    "Kevin Durant",
    "Paul George",
    "Nikola Jokic"
]

# Filter to available players
available_players = [
    p for p in PLAYERS_OF_INTEREST 
    if p in shot_data['PLAYER_NAME'].values
]

TEAM_NAMES = sorted(shot_data['TEAM_NAME'].unique())
SEASONS = sorted(shot_data['SEASON'].unique())

print(f"Available players: {available_players}")
print(f"Available teams: {len(TEAM_NAMES)}")
print(f"Available seasons: {SEASONS}")

# %%
# Dropdown for players
player_dropdown = Dropdown(
    options=available_players,
    description='Player:',
    style={'description_width': '120px'}
)

# Multi-select for seasons
season_select = SelectMultiple(
    options=SEASONS,
    value=[SEASONS[-1]],  # Default: last season
    description='Seasons:',
    rows=3,
    style={'description_width': '120px'}
)

# Output for plot
output_shot_chart = Output()

def update_shot_chart(player, seasons):
    """Update shot chart based on widget values."""
    with output_shot_chart:
        output_shot_chart.clear_output(wait=True)
        if not seasons:
            print("Please select at least one season.")
        else:
            fig = plot_hex_shot_chart(shot_data, player, list(seasons))
            fig.show()

# Widget observers
player_dropdown.observe(
    lambda change: update_shot_chart(player_dropdown.value, season_select.value),
    names='value'
)
season_select.observe(
    lambda change: update_shot_chart(player_dropdown.value, season_select.value),
    names='value'
)

# Layout for shot chart
shot_chart_controls = VBox([
    HBox([player_dropdown, season_select]),
    output_shot_chart
])

print("SHOT CHART")
shot_chart_controls

# %%
update_shot_chart(player_dropdown.value, season_select.value)

# %%
# Dropdown for teams
team_dropdown = Dropdown(
    options=TEAM_NAMES,
    description='Team:',
    style={'description_width': '120px'}
)

# Dropdown for season
season_dropdown = Dropdown(
    options=SEASONS,
    value=SEASONS[-1],  # Default: last season
    description='Season:',
    style={'description_width': '120px'}
)

# Output for PPP plot
output_ppp_heatmap = Output()

def update_ppp_heatmap(team, season):
    """Update PPP heatmap based on widget values."""
    with output_ppp_heatmap:
        output_ppp_heatmap.clear_output(wait=True)
        ppp_matrix = calculate_ppp(shot_data, team, season, top_n=10)
        fig = plot_ppp_heatmap(ppp_matrix, team, season)
        fig.show()

# Widget observers
team_dropdown.observe(
    lambda change: update_ppp_heatmap(team_dropdown.value, season_dropdown.value),
    names='value'
)
season_dropdown.observe(
    lambda change: update_ppp_heatmap(team_dropdown.value, season_dropdown.value),
    names='value'
)

# Layout for PPP heatmap
ppp_controls = VBox([
    HBox([team_dropdown, season_dropdown]),
    output_ppp_heatmap
])

print("PPP HEATMAP")
ppp_controls

# %%
update_ppp_heatmap(team_dropdown.value, season_dropdown.value)

# %% [markdown]
# ---

# %% [markdown]
# ### 4.6 Distance Trends Across Seasons

# %%
plot_season_trends(shot_data)

# %% [markdown]
# #### League Evolution: Shot Distance & 3-Point Emphasis
#
# * The parallel rise in **average shot distance** and **3-point share** through 2021-22 reflects teams leaning into floor spacing and valuing the extra point, pushing lineups to stretch defenses.
# * The brief dip in 2022-23 suggests a tactical recalibration—perhaps defenses adapted or pace slowed—temporarily pulling shots closer after Corona.
# * The strong rebound to a 14-ft average and 42% 3-point rate in 2024-25 underscores that modern offenses doubled down on perimeter volume.

# %% [markdown]
# ---

# %% [markdown]
# ## 5. Feature Engineering

# %% [markdown]
# ---

# %% [markdown]
# ### 5.1 Geometric & Static Features 

# %% [markdown]
# These features describe the physical nature of the shot and the current game state.
#

# %% [markdown]
# ---

# %% [markdown]
# #### **CUSTOM_SHOT_ZONE**

# %%
shot_data = create_custom_shot_zone(shot_data)

# %% [markdown]
# - Description: A granular division of the court.
# - Calculation: Concatenation of the broad zone (SHOT_ZONE_BASIC) and the specific area (SHOT_ZONE_AREA).
# - Example: "Mid-Range | Left Side(L)"
# - Interpretation: The player is not just in the mid-range, but specifically on the left side. This helps identify a player's specific "sweet spots" on the floor.
#
# ![custom shot zone plot](images/custom_shot_zone_plot.png)
#

# %% [markdown]
# ---

# %% [markdown]
# #### **SHOT_ANGLE**

# %%
shot_data = calculate_shot_angle(shot_data)

# %% [markdown]
# - Description: The angle of the shooter relative to the basket (in degrees).
# - Calculation: arctan2(LOC_X, LOC_Y) converted to degrees. We use the absolute value because left and right are geometrically equivalent for the model.
#
#   - 0 = Directly in front of the basket (Center).
#
#   - ≈90 = Corners (Baseline).
#
# - Example: 88.5
# - Interpretation: A value close to 90 suggests a "Corner 3" (often easier due to shorter distance). A value close to 0 is a shot from the "Top of the Key".
#

# %% [markdown]
# ---

# %% [markdown]
# #### **SHOT_VALUE**

# %%
shot_data = calculate_shot_value(shot_data)

# %% [markdown]
# - Description: The potential point value of the shot.
# - Calculation: If the text "3PT" appears in the shot type → 3, otherwise 2.
# - Example: 3
# - Interpretation: Essential for calculating Expected Points: xPts=P(Make)×ShotValue.

# %% [markdown]
# ---

# %% [markdown]
# #### **TIME_REMAINING**

# %%
shot_data = calculate_time_remaining(shot_data)

# %% [markdown]
# - Description: The total time remaining in the current quarter in seconds.
# - Calculation: MINUTES_REMAINING * 60 + SECONDS_REMAINING.
# - Example: 125.0
# - Interpretation: There are 2 minutes and 5 seconds left in the quarter. Helps the model identify "Buzzer Beater" situations or end-of-quarter heaves.

# %% [markdown]
# ---

# %% [markdown]
# ### 5.2 Historical Player Features (Skill & Form)

# %% [markdown]
# These features evaluate the shooter's skill level and current form.

# %% [markdown]
# ---

# %% [markdown]
# #### **PLAYER_SEASON_FG_PCT**

# %%
shot_data = calculate_player_season_fg(shot_data)

# %% [markdown]
# - Description: The player's general shooting percentage for the current season up to this exact moment.
# - Calculation: (Cumulative Makes) / (Cumulative Attempts). Resets at the start of a new season.
# - Example: 0.455
# - Interpretation: The player is hitting 45.5% of their shots this season. This serves as the baseline skill indicator.

# %% [markdown]
# ---

# %% [markdown]
# #### **PLAYER_ZONE_FG_PCT**

# %%
shot_data = calculate_player_zone_fg(shot_data)

# %% [markdown]
# - Description: The player's shooting percentage specifically in this zone (CUSTOM_SHOT_ZONE).
# - Calculation: Rolling average of the last 50 shots taken in this specific zone.
# - Example: 0.320 (for zone "Left Corner 3")
# - Interpretation: Even if the player is generally good, they might only hit 32% from the Left Corner. The model learns spatial strengths and weaknesses here.
#

# %% [markdown]
# ---

# %% [markdown]
# #### **LAST_5_SHOTS_MADE (Hot Hand)**

# %%
shot_data = calculate_hot_hand(shot_data)

# %% [markdown]
# - Description: An indicator of short-term momentum ("Is he hot?").
# - Calculation: Sum of makes in the last 5 shots (regardless of location).
# - Example: 4.0
# - Interpretation: The player has made 4 of their last 5 shots. They are in rhythm ("Heating up").

# %% [markdown]
# ---

# %% [markdown]
# #### **PLAYER_LAST_100_FG_PCT (Long-Term Form)**

# %%
shot_data = calculate_long_term_form(shot_data)

# %% [markdown]
# - Description: The medium-term form curve of the player.
# - Calculation: Average shooting percentage over the last 100 shots.
# - Example: 0.480
# - Interpretation: Shows if the player has been performing consistently over the last few weeks, smoothing out daily variance.

# %% [markdown]
# ---

# %% [markdown]
# ### 5.3 Context & Opponent Features

# %% [markdown]
# These features describe the external circumstances of the shot.

# %% [markdown]
# ---

# %% [markdown]
# #### **OPP_DEF_STRENGTH (Opponent Defense)**

# %%
shot_data = add_team_abbreviations(shot_data)

shot_data = identify_opponent(shot_data)

shot_data = calculate_opponent_def_strength(shot_data)

# %% [markdown]
# - Description: A rating of how good (or bad) the opposing team's defense is.
# - Calculation: What percentage of shots does this opponent allow on average? (Rolling average of the last 500 shots against them).
# - Example: 0.485 vs. 0.430
# - Interpretation:
#    - A high value (e.g., 0.485) means: The opponent allows many makes → Bad Defense.
#    - A low value (e.g., 0.430) means: The opponent stops shots effectively → Good Defense.

# %% [markdown]
# ---

# %% [markdown]
# #### **SHOT_CLOCK**

# %%
calculate_shot_clock_from_pbp('../data/raw/nba_raw_pbp_data.parquet', '../data/processed/nba_pbp_with_shot_clock.parquet')

# %%
shot_data = merge_shot_clock(shot_data, '../data/processed/nba_pbp_with_shot_clock.parquet')

# %% [markdown]
# - Description: The time remaining on the 24-second shot clock when the shot was taken.
# - Calculation: Derived from Play-by-Play data (Possession Start Time - Current Time).
# - Example: 3.2
# - Interpretation:
#    - Low Value (< 4s): High pressure ("Broken Play"). The probability of making the shot usually drops drastically.
#    - High Value (> 15s): Early offense or transition. Often implies an open or strictly desired shot.

# %% [markdown]
# ---

# %%
shot_data

# %% [markdown]
# ### 5.4 Model Input

# %%
corr = shot_data.corr(numeric_only=True)['SHOT_MADE_FLAG'].drop('SHOT_MADE_FLAG')
corr = corr.sort_values()

plt.figure(figsize=(10, 6))
corr.plot(kind='bar')
plt.title("Correlations with SHOT_MADE_FLAG")
plt.ylabel("Correlation Coefficient")
plt.xlabel("Feature")
plt.tight_layout()
plt.show()
