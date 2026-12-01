import pandas as pd
import numpy as np


def detect_column_type(series):
    """Identify the most likely type of a dataset column."""

    if pd.api.types.is_bool_dtype(series):
        return "Boolean"

    if pd.api.types.is_numeric_dtype(series):
        return "Numerical"

    if pd.api.types.is_datetime64_any_dtype(series):
        return "Date/Time"

    # Attempt date detection for object columns
    name = str(series.name).lower()
    date_keywords = ["date", "time", "timestamp", "year"]

    if any(keyword in name for keyword in date_keywords):
        parsed = pd.to_datetime(series, errors="coerce")
        if series.notna().sum() > 0:
            if parsed.notna().sum() / series.notna().sum() >= 0.8:
                return "Date/Time"

    return "Categorical"


def profile_data(df):
    """Generate a comprehensive dataset profile."""

    if df.empty:
        return {"error": "The uploaded dataset is empty."}

    rows, columns = df.shape

    # Dataset overview
    overview = {
        "total_rows": rows,
        "total_columns": columns,
        "duplicate_rows": int(df.duplicated().sum()),
        "memory_usage": round(
            df.memory_usage(deep=True).sum() / 1024, 2
        )
    }

    # Column-level analysis
    column_profiles = []

    for col in df.columns:
        series = df[col]

        column_profiles.append({
            "Column": str(col),
            "Data Type": str(series.dtype),
            "Detected Type": detect_column_type(series),
            "Missing Values": int(series.isna().sum()),
            "Missing (%)": round(
                series.isna().mean() * 100, 2
            ),
            "Unique Values": int(series.nunique()),
            "Duplicate Values": int(series.duplicated().sum()),
            "Constant Column": bool(series.nunique(dropna=True) <= 1)
        })

    column_df = pd.DataFrame(column_profiles)

    # Missing-value analysis
    missing_df = column_df[
        column_df["Missing Values"] > 0
    ].sort_values("Missing (%)", ascending=False)

    # Numerical statistics
    numeric_df = df.select_dtypes(include=np.number)

    if not numeric_df.empty:
        numeric_summary = numeric_df.describe().T
        numeric_summary["median"] = numeric_df.median()
        numeric_summary = numeric_summary.round(2)
    else:
        numeric_summary = pd.DataFrame()

    # Categorical statistics
    categorical_columns = [
        col for col in df.columns
        if detect_column_type(df[col]) == "Categorical"
    ]

    categorical_summary = []

    for col in categorical_columns:
        series = df[col]
        modes = series.mode()

        categorical_summary.append({
            "Column": str(col),
            "Unique Values": int(series.nunique()),
            "Most Frequent Value": (
                str(modes.iloc[0]) if not modes.empty else "N/A"
            ),
            "Frequency": int(series.value_counts().iloc[0])
            if not series.dropna().empty else 0
        })

    categorical_df = pd.DataFrame(categorical_summary)

    # High-cardinality and constant columns
    high_cardinality = column_df[
        (column_df["Unique Values"] > 50) |
        (
            (column_df["Unique Values"] / rows > 0.5)
            & (column_df["Unique Values"] > 10)
        )
    ]["Column"].tolist()

    constant_columns = column_df[
        column_df["Constant Column"]
    ]["Column"].tolist()

    return {
        "overview": overview,
        "columns": column_df,
        "missing": missing_df,
        "numeric_summary": numeric_summary,
        "categorical_summary": categorical_df,
        "high_cardinality": high_cardinality,
        "constant_columns": constant_columns
    }
