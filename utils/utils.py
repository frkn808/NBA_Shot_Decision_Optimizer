import pandas as pd
import duckdb as ddb
from IPython.display import display
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from ipywidgets import Dropdown, SelectMultiple, Output, VBox, HBox, interactive_output
from typing import Iterable, Optional

def summarize_data(data: pd.DataFrame) -> None:
    """
    Generates an overview summary for a single pandas DataFrame.

    Parameters:
        df (pd.DataFrame): The DataFrame to summarize.

    Returns:
        None: Prints the overview summary.
    """
    overview = {
        'Rows': len(data),
        'Columns': data.shape[1],
        'Memory (MB)': round(data.memory_usage(deep=True).sum() / 1024**2, 2)
    }

    print("=" * 80)
    print("DATAFRAME OVERVIEW SUMMARY")
    print("=" * 80)

    overview_df = pd.DataFrame([overview])
    display(overview_df)

    print(f"\nTotal rows: {overview['Rows']:,}".replace(',', '.'))
    print(f"Total memory usage: {overview['Memory (MB)']:.2f} MB")

def load_data(file_path: str) -> pd.DataFrame:
    """
    Loads a parquet file into a pandas DataFrame.

    Parameters:
        file_path (str): The path to the parquet file.

    Returns:
        pd.DataFrame: The loaded DataFrame.
    """
    data = pd.read_parquet(file_path)
    return data

def explore_data(df: pd.DataFrame) -> None:
    """
    Explore a pandas DataFrame and display key information.

    The function prints:
        - Shape (rows, columns)
        - Column information:
            * Data type
            * Non-null count
            * Null count
            * Null percentage
        - First 3 rows
        - Last 3 rows
        - 5 random sample rows

    Args:
        df (pd.DataFrame): The DataFrame to explore.

    Returns:
        None: Outputs exploration results directly using print() and display().
    """

    # Column info
    print("\nColumn Information:")
    col_info = pd.DataFrame({
        'Column': df.columns,
        'Data Type': df.dtypes.values,
        'Non-Null Count': df.count().values,
        'Null Count': df.isnull().sum().values,
        'Null %': (df.isnull().sum() / len(df) * 100).round(2).values
    })
    display(col_info)

    # Sample data
    print("\nFirst 3 Rows:")
    display(df.head(3))

    print("\nLast 3 Rows:")
    display(df.tail(3))

    print("\n5 Random Sample Rows:")
    display(df.sample(5, random_state=42))

def summarize_duplicates(df: pd.DataFrame) -> None:
    """
    Generate and display a summary of duplicate records for a single pandas DataFrame.

    The function prints:
        - Total number of rows
        - Number of duplicate rows (full row duplicates)
        - Percentage of duplicate rows

    Args:
        df (pd.DataFrame): The DataFrame to analyze.

    Returns:
        None: Outputs the duplicate summary using print() and display().
    """

    total_rows = len(df)
    duplicate_rows = df.duplicated().sum()
    duplicate_pct = (duplicate_rows / total_rows * 100) if total_rows > 0 else 0

    summary_df = pd.DataFrame([{
        'Total Rows': total_rows,
        'Duplicate Rows': duplicate_rows,
        'Duplicate %': round(duplicate_pct, 2)
    }])

    print("=" * 80)
    print("DUPLICATE RECORDS SUMMARY")
    print("=" * 80)
    display(summary_df)


def summarize_data_types_and_stats(df: pd.DataFrame) -> None:
    """
    Analyze data types, numeric statistics, categorical distributions, 
    and datetime summaries for a given DataFrame.
    
    Args:
        df (pd.DataFrame): The dataset to analyze.

    Returns:
        None: Prints the data type and statistics summary.
    """

    # --- COLUMN TYPE SPLIT ---
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    datetime_cols = df.select_dtypes(include=["datetime64[ns]", "datetime64"]).columns.tolist()
    categorical_cols = df.select_dtypes(exclude=[np.number, "datetime64[ns]", "datetime64"]).columns.tolist()

    print(f"\nNumeric columns ({len(numeric_cols)}): {numeric_cols}")
    print(f"Datetime columns ({len(datetime_cols)}): {datetime_cols}")
    print(f"Categorical columns ({len(categorical_cols)}): {categorical_cols}")

    # --- NUMERIC STATS ---
    if numeric_cols:
        
        # Check for potential issues
        print("\nChecking for potential issues in numeric columns:")
        check_df = pd.DataFrame(columns=["Column", "Count", "Unique Count", "Min", "Max", "Contains Negative?", "Zero Count"])

        for col in numeric_cols:
            count = df[col].count()
            unique_count = df[col].nunique()
            min_val = df[col].min()
            max_val = df[col].max()
            neg = min_val < 0
            zeros = int((df[col] == 0).sum())
            check_df.loc[len(check_df)] = [col, count, unique_count, min_val, max_val, neg, zeros]

        display(check_df)

    # --- DATETIME STATS ---
    if datetime_cols:
        print("\nDatetime Column Summary:")
        datetime_summary = pd.DataFrame(columns=["Column", "Min Date", "Max Date", "Range (Days)", "Missing Values"])
        
        for col in datetime_cols:
            min_date = df[col].min()
            max_date = df[col].max()
            range_days = (max_date - min_date).days if pd.notnull(min_date) and pd.notnull(max_date) else None
            missing = df[col].isnull().sum()
            
            datetime_summary.loc[len(datetime_summary)] = [col, min_date, max_date, range_days, missing]

        display(datetime_summary)

    # --- CATEGORICAL STATS ---
    if categorical_cols:
        print("\nCategorical Column Summary:")
        summary_df = pd.DataFrame(columns=['Column', 'Count', 'Unique Count', 'Top Value 1', 'Top Value 1 Count'])

        for col in categorical_cols:
            count = df[col].count()
            unique_count = df[col].nunique()
            value_counts = df[col].value_counts().head()
            if unique_count > 0:
                top_val = value_counts.index[0]
                top_count = value_counts.iloc[0]
            else:
                top_val, top_count = "N/A", 0
            summary_df.loc[len(summary_df)] = [col, count, unique_count, top_val, top_count]

        display(summary_df)

def detect_outliers_iqr(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detect outliers in a single pandas DataFrame using the IQR (Interquartile Range) method.

    The function analyzes all numeric columns and detects outliers based on:
        - Lower bound: Q1 - 1.5 × IQR
        - Upper bound: Q3 + 1.5 × IQR
    
    For each numeric column, it calculates:
        - Number of outliers
        - Percentage of outliers
        - Lower and upper thresholds

    Additionally, it adds a new indicator column for each numeric column:
        '<column> outlier' containing 0 (non-outlier) or 1 (outlier).

    Args:
        df (pd.DataFrame): The DataFrame to analyze.

    Returns:
        pd.DataFrame: A DataFrame summarizing detected outliers per numeric column.
                      Returns an empty DataFrame if no numeric columns or no outliers were found.
    """

    print("Detecting outliers using IQR method (1.5 × IQR):")
    print("=" * 80)

    numeric_cols = df.select_dtypes(include=[np.number]).columns

    if len(numeric_cols) == 0:
        print("No numeric columns found.")
        return pd.DataFrame()

    outlier_info = []

    for col in numeric_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1

        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        is_outlier = (df[col] < lower_bound) | (df[col] > upper_bound)
        outlier_count = is_outlier.sum()
        outlier_pct = (outlier_count / len(df) * 100) if len(df) > 0 else 0

        # Add indicator column
        df[f"{col} outlier"] = is_outlier.astype(int)

        if outlier_count > 0:
            outlier_info.append({
                "Column": col,
                "Outlier_Count": outlier_count,
                "Outlier_Percent": round(outlier_pct, 2),
                "Lower_Bound": round(lower_bound, 2),
                "Upper_Bound": round(upper_bound, 2)
            })

    if outlier_info:
        outlier_df = pd.DataFrame(outlier_info)
        print("\nOutlier Summary:")
        display(outlier_df)
    else:
        print("\nNo outliers detected in analyzed columns.")
        outlier_df = pd.DataFrame()

    print("\n" + "=" * 80)
    print("INTERPRETATION NEEDED:")
    print("Review the detected outliers carefully:")
    print("  - ID/counter columns → usually ignore")
    print("  - Incorrect values → remove/cap")
    print("  - Valid but extreme values → keep")
    print("  - Domain-specific exceptions → contextual decision")

    return outlier_df
# --------------------------------- MELIHs MÜLL ???! --------------------------------- 

def find_column(df: pd.DataFrame, candidates: Iterable[str]) -> Optional[str]:
    """Return the first matching column name (case-insensitive) from `candidates`.

    Parameters
    ----------
    df:
        Input DataFrame.
    candidates:
        Iterable of candidate column names (any casing).
    """

    lower_map = {col.lower(): col for col in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def bin_distance(distance: pd.Series, bin_size: int = 4, max_range: int = 40) -> pd.Series:
    """Bin shot distance for smoother trends."""

    bins = list(range(0, max_range + bin_size, bin_size))
    labels = [f"{bins[i]}–{bins[i + 1]} ft" for i in range(len(bins) - 1)]
    return pd.cut(distance.clip(upper=max_range), bins=bins, labels=labels, include_lowest=True)


def plot_distance_profile(df: pd.DataFrame) -> None:
    """Plot shot distance and efficiency by distance."""

    dist_col = find_column(df, ["shot_distance", "distance", "loc_x"])
    outcome_col = find_column(df, ["shot_made_flag", "made", "shot_result"])

    if not dist_col:
        print("No distance column found – skipping distance analysis.")
        return

    sns.histplot(df[dist_col], bins=40, kde=True, color="#1f77b4")
    plt.title("Distribution of Shot Distance")
    plt.xlabel(dist_col)
    plt.tight_layout()
    plt.show()
    plt.close()

    if outcome_col:
        binned = bin_distance(df[dist_col].fillna(0))
        efficiency = (
            df.assign(distance_bin=binned)
            .groupby("distance_bin")[outcome_col]
            .mean()
            .dropna()
            .reset_index()
        )
        sns.lineplot(data=efficiency, x="distance_bin", y=outcome_col, marker="o")
        plt.xticks(rotation=45)
        plt.ylim(0, 1)
        plt.title("FG% by Distance Bin")
        plt.ylabel("FG%")
        plt.xlabel("Distance Bin")
        plt.tight_layout()
        plt.show()
        plt.close()
    else:
        print("FG% by distance skipped (outcome column missing).")


def plot_zone_efficiency(df: pd.DataFrame) -> None:
    """Analyze efficiency by shot zone."""

    zone_col = find_column(df, ["shot_zone_basic", "zone", "area"])
    outcome_col = find_column(df, ["shot_made_flag", "made", "shot_result"])

    if not zone_col or not outcome_col:
        print("Shot zone analysis skipped (zone or outcome column missing).")
        return

    zone_stats = (
        df.groupby(zone_col)[outcome_col]
        .agg(["count", "mean"])
        .rename(columns={"count": "attempts", "mean": "fg_pct"})
        .sort_values("fg_pct", ascending=False)
    )

    ax = zone_stats["fg_pct"].plot(kind="bar", color="#2ca02c")
    ax.set_title("FG% by Shot Zone")
    ax.set_ylabel("FG%")
    ax.set_xlabel(zone_col)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.show()
    plt.close()


def plot_time_pressure(df: pd.DataFrame) -> None:
    """Analyze FG% under time pressure."""

    minute_col = find_column(df, ["minutes_remaining", "minute_remaining"])
    second_col = find_column(df, ["seconds_remaining", "second_remaining"])
    period_col = find_column(df, ["period", "quarter"])
    outcome_col = find_column(df, ["shot_made_flag", "made", "shot_result"])

    if not (minute_col and second_col and period_col and outcome_col):
        print("Time-pressure analysis skipped (missing time or outcome columns).")
        return

    total_seconds = df[minute_col].fillna(0) * 60 + df[second_col].fillna(0)
    df = df.assign(seconds_remaining_total=total_seconds, period=df[period_col])

    df["time_bin"] = pd.cut(
        df["seconds_remaining_total"],
        bins=[0, 5, 10, 15, 24, 120, 300, 720],
        labels=["0-5s", "5-10", "10-15", "15-24s", "24s-2m", "2-5m", "5-12m"],
        include_lowest=True,
    )

    time_eff = (
        df.groupby(["period", "time_bin"])[outcome_col]
        .mean()
        .reset_index()
        .dropna()
    )

    sns.lineplot(data=time_eff, x="time_bin", y=outcome_col, hue="period", marker="o")
    plt.title("FG% by Remaining Shot Clock and Period")
    plt.xlabel("Shot Clock Bin")
    plt.ylabel("FG%")
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.show()
    plt.close()


def add_nba_court(fig):
    """
    Draws an NBA halfcourt using Plotly shapes.
    Based on standard NBA court dimensions.
    """
    
    # --- Court Outline (Baseline, Sidelines) ---
    fig.add_shape(type="line", x0=-250, y0=-47.5, x1=250, y1=-47.5, line=dict(color="white", width=2))  # Baseline
    fig.add_shape(type="line", x0=-250, y0=-47.5, x1=-250, y1=422.5, line=dict(color="white", width=2))  # Left sideline
    fig.add_shape(type="line", x0=250, y0=-47.5, x1=250, y1=422.5, line=dict(color="white", width=2))    # Right sideline
    fig.add_shape(type="line", x0=-250, y0=422.5, x1=250, y1=422.5, line=dict(color="white", width=2))   # Halfcourt line
    
    # --- Backboard ---
    fig.add_shape(type="line", x0=-30, y0=-10, x1=30, y1=-10, line=dict(color="white", width=2))
    
    # --- Paint / Lane (free throw area) ---
    fig.add_shape(type="line", x0=-80, y0=-47.5, x1=-80, y1=142.5, line=dict(color="white", width=2))
    fig.add_shape(type="line", x0=80, y0=-47.5, x1=80, y1=142.5, line=dict(color="white", width=2))
    fig.add_shape(type="line", x0=-60, y0=-47.5, x1=-60, y1=142.5, line=dict(color="white", width=2))
    fig.add_shape(type="line", x0=60, y0=-47.5, x1=60, y1=142.5, line=dict(color="white", width=2))
    fig.add_shape(type="line", x0=-80, y0=142.5, x1=80, y1=142.5, line=dict(color="white", width=2))     # Free throw line
    
    # --- Hoop (rim) ---
    theta = np.linspace(0, 2*np.pi, 100)
    hoop_radius = 7.5
    hoop_x = hoop_radius * np.cos(theta)
    hoop_y = hoop_radius * np.sin(theta)
    fig.add_trace(go.Scatter(x=hoop_x, y=hoop_y, mode="lines", line=dict(color="orange", width=2), 
                             hoverinfo="skip", showlegend=False))
    
    # --- Restricted Area (semicircle) ---
    theta = np.linspace(0, np.pi, 100)
    restricted_radius = 40
    restricted_x = restricted_radius * np.cos(theta)
    restricted_y = restricted_radius * np.sin(theta)
    fig.add_trace(go.Scatter(x=restricted_x, y=restricted_y, mode="lines", line=dict(color="white", width=2),
                             hoverinfo="skip", showlegend=False))
    
    # --- Free Throw Circle (top) ---
    theta = np.linspace(0, np.pi, 150)
    ft_radius = 60
    ft_x = ft_radius * np.cos(theta)
    ft_y = 142.5 + ft_radius * np.sin(theta)
    fig.add_trace(go.Scatter(x=ft_x, y=ft_y, mode="lines", line=dict(color="white", width=2),
                             hoverinfo="skip", showlegend=False))
    
    # --- Free Throw Circle (bottom, dashed) ---
    theta = np.linspace(np.pi, 2*np.pi, 150)
    ft_x_dashed = ft_radius * np.cos(theta)
    ft_y_dashed = 142.5 + ft_radius * np.sin(theta)
    fig.add_trace(go.Scatter(x=ft_x_dashed, y=ft_y_dashed, mode="lines", 
                             line=dict(color="white", width=2, dash="dash"),
                             hoverinfo="skip", showlegend=False))
    
    # --- 3-Point Lines (Corner 3s) ---
    fig.add_shape(type="line", x0=-220, y0=-47.5, x1=-220, y1=92.5, line=dict(color="white", width=2))
    fig.add_shape(type="line", x0=220, y0=-47.5, x1=220, y1=92.5, line=dict(color="white", width=2))
    
    # --- 3-Point Arc ---
    # Arc with radius 237.5, from theta=22° to theta=158° (in degrees, converts to radians)
    theta_start = np.radians(22)
    theta_end = np.radians(158)
    theta = np.linspace(theta_start, theta_end, 200)
    arc_radius = 237.5
    arc_x = arc_radius * np.cos(theta)
    arc_y = arc_radius * np.sin(theta)
    fig.add_trace(go.Scatter(x=arc_x, y=arc_y, mode="lines", line=dict(color="white", width=2),
                             hoverinfo="skip", showlegend=False))
    
    # --- Halfcourt Circle (top) ---
    theta = np.linspace(np.pi, 2*np.pi, 150)
    hc_radius = 61
    hc_x = hc_radius * np.cos(theta)
    hc_y = 422.5 + hc_radius * np.sin(theta)
    fig.add_trace(go.Scatter(x=hc_x, y=hc_y, mode="lines", line=dict(color="white", width=2),
                             hoverinfo="skip", showlegend=False))

def plot_hex_shot_chart(
    df: pd.DataFrame,
    player_name: str,
    seasons: list,
    bin_size: int = 8,
    figsize: tuple = (12, 11)
) -> go.Figure:
    """
    Interactive Hex Shot Chart with Plotly.
    
    - X/Y coordinates aggregated into hexagon bins
    - Color = FG% (field goal percentage)
    - Size = number of attempts
    - Court details are added
    """
    
    # Filter by player and season(s)
    player_data = df[
        (df['PLAYER_NAME'] == player_name) &
        (df['SEASON'].isin(seasons))
    ].copy()
    
    if len(player_data) == 0:
        fig = go.Figure()
        fig.add_annotation(
            text=f"No data for {player_name} in {', '.join(seasons)}",
            showarrow=False,
            font=dict(size=16)
        )
        return fig
    
    # Create bins
    player_data['x_bin'] = (player_data['LOC_X'] // bin_size * bin_size).astype(int)
    player_data['y_bin'] = (player_data['LOC_Y'] // bin_size * bin_size).astype(int)
    
    # Aggregate per bin including mean SHOT_DISTANCE
    hex_stats = (
        player_data.groupby(['x_bin', 'y_bin'])
        .agg({
            'SHOT_MADE_FLAG': ['sum', 'count', 'mean'],
            'SHOT_DISTANCE': 'mean'
        })
        .reset_index()
    )
    hex_stats.columns = ['x_bin', 'y_bin', 'makes', 'attempts', 'fg_pct', 'distance']
    hex_stats['fg_pct'] = hex_stats['fg_pct'].round(3)
    hex_stats['distance'] = hex_stats['distance'].round(1)
    
    # Overall stats for title
    total_attempts = len(player_data)
    overall_fg_pct = player_data['SHOT_MADE_FLAG'].mean()
    
    # Stats for different zones
    at_rim = player_data[player_data['SHOT_DISTANCE'] <= 3]
    mid_range = player_data[(player_data['SHOT_DISTANCE'] > 3) & (player_data['SHOT_DISTANCE'] <= 16)]
    three_pt = player_data[player_data['SHOT_DISTANCE'] > 22]
    
    at_rim_pct = at_rim['SHOT_MADE_FLAG'].mean() if len(at_rim) > 0 else 0
    mid_pct = mid_range['SHOT_MADE_FLAG'].mean() if len(mid_range) > 0 else 0
    three_pct = three_pt['SHOT_MADE_FLAG'].mean() if len(three_pt) > 0 else 0
    
    # Visualization
    fig = go.Figure()
    
    # Scatter heatmap
    fig.add_trace(go.Scatter(
        x=hex_stats['x_bin'],
        y=hex_stats['y_bin'],
        mode='markers',
        marker=dict(
            size=np.sqrt(hex_stats['attempts']) * 1.5,  # Improved size scaling
            color=hex_stats['fg_pct'],
            colorscale='RdYlGn',
            cmin=0, cmax=1,
            showscale=True,
            colorbar=dict(title="FG%", thickness=15, len=0.7, x=1.02),
            line=dict(width=1, color='rgba(255,255,255,0.8)'),
            opacity=0.85,
        ),
        text=[
            f"<b>FG%: {fg:.1%}</b><br>Attempts: {att}<br>Makes: {m}<br>Distance: {d:.1f} ft"
            for fg, att, m, d in zip(
                hex_stats['fg_pct'], hex_stats['attempts'], hex_stats['makes'], hex_stats['distance']
            )
        ],
        hoverinfo='text',
        hovertemplate='%{text}<extra></extra>',
        name=''
    ))
    
    # Add court
    add_nba_court(fig)
    
    seasons_str = f"{', '.join(seasons)}" if len(seasons) <= 3 else f"{len(seasons)} seasons"
    
    subtitle = (
        f"{seasons_str} | {total_attempts} attempts | {overall_fg_pct:.1%} FG<br>"
        f"<sub>At Rim: {at_rim_pct:.1%} | Mid-Range: {mid_pct:.1%} | 3PT: {three_pct:.1%}</sub>"
    )
    
    fig.update_layout(
        title=f"<b>{player_name}</b> – Shot Chart (FG% Heatmap)<br>{subtitle}",
        xaxis_title="Court X (ft)",
        yaxis_title="Court Y (ft)",
        hovermode='closest',
        plot_bgcolor="#2B2B2B",
        paper_bgcolor="#2B2B2B",
        font=dict(color='white', size=11),
        xaxis=dict(
            scaleanchor="y", 
            scaleratio=1, 
            showgrid=False, 
            zeroline=False,
            range=[-280, 280]
        ),
        yaxis=dict(
            scaleanchor="x", 
            scaleratio=1, 
            showgrid=False, 
            zeroline=False,
            range=[-100, 470]  # Optimized range
        ),
        width=1050,
        height=900,
        margin=dict(l=60, r=100, t=120, b=60),
    )
    
    return fig

def calculate_ppp(df: pd.DataFrame, team: str, season: str, top_n: int = 10) -> pd.DataFrame:
    """
    Calculate Points Per Possession (PPP) per zone per top-N players of a team.
    
    PPP = (makes × points) / attempts
    - 2pt: 2 points
    - 3pt: 3 points
    """
    
    team_data = df[
        (df['TEAM_NAME'] == team) &
        (df['SEASON'] == season)
    ].copy()
    
    if len(team_data) == 0:
        return pd.DataFrame()
    
    # Points value per shot
    team_data['points_value'] = team_data['SHOT_TYPE'].apply(
        lambda x: 3 if '3' in str(x) else 2
    )
    
    # PPP per player and zone
    ppp_data = []
    for player in team_data['PLAYER_NAME'].unique():
        for zone in team_data['SHOT_ZONE_BASIC'].unique():
            zone_data = team_data[
                (team_data['PLAYER_NAME'] == player) &
                (team_data['SHOT_ZONE_BASIC'] == zone)
            ]
            
            if len(zone_data) > 0:
                attempts = zone_data['SHOT_ATTEMPTED_FLAG'].sum()
                makes = zone_data['SHOT_MADE_FLAG'].sum()
                points = (makes * zone_data['points_value']).sum()
                ppp = points / attempts if attempts > 0 else 0
                
                ppp_data.append({
                    'PLAYER_NAME': player,
                    'SHOT_ZONE_BASIC': zone,
                    'attempts': attempts,
                    'makes': makes,
                    'ppp': ppp
                })
    
    player_zone_stats = pd.DataFrame(ppp_data)
    
    # Only top-N players (by total attempts)
    top_players = (
        player_zone_stats.groupby('PLAYER_NAME')['attempts']
        .sum()
        .nlargest(top_n)
        .index.tolist()
    )
    
    ppp_matrix = (
        player_zone_stats[player_zone_stats['PLAYER_NAME'].isin(top_players)]
        .pivot_table(
            index='PLAYER_NAME',
            columns='SHOT_ZONE_BASIC',
            values='ppp',
            fill_value=0
        )
    )
    
    return ppp_matrix


def plot_ppp_heatmap(
    ppp_matrix: pd.DataFrame,
    team: str,
    season: str
) -> go.Figure:
    """Plotly heatmap with PPP values and improved contrast."""
    
    if ppp_matrix.empty:
        fig = go.Figure()
        fig.add_annotation(
            text=f"No data for {team} in {season}",
            showarrow=False,
            font=dict(size=16, color='white')
        )
        return fig
    
    fig = go.Figure(data=go.Heatmap(
        z=ppp_matrix.values,
        x=ppp_matrix.columns,
        y=ppp_matrix.index,
        colorscale='Viridis',
        text=np.round(ppp_matrix.values, 2),
        texttemplate='%{text:.2f}',
        textfont={"size": 12, "color": "white"},
        hovertemplate='<b>%{y}</b><br>Zone: %{x}<br>PPP: %{z:.2f}<extra></extra>',
        colorbar=dict(title="PPP", thickness=20, len=0.7),
    ))
    
    fig.update_layout(
        title=f"<b>{team}</b> – Points Per Possession (PPP) by Zone<br><sub>{season} | Top 10 players</sub>",
        xaxis_title="Shot Zone",
        yaxis_title="Player",
        height=550,
        width=1050,
        hovermode='closest',
        plot_bgcolor="#2B2B2B",
        paper_bgcolor="#2B2B2B",
        font=dict(color='white', size=11),
        xaxis=dict(showgrid=False, side='bottom'),
        yaxis=dict(showgrid=False),
        margin=dict(l=150, r=80, t=100, b=80),
    )
    
    return fig