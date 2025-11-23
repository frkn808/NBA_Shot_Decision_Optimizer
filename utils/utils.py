import pandas as pd
import duckdb as ddb
from IPython.display import display
import numpy as np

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
