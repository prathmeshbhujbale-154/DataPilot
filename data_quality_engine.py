import pandas as pd
import numpy as np 

def issue_append(issues, Issue ,Column ,Count ,Severity ,Recommendation):
    issues.append({
        "Issue" : Issue,
        "Column" : Column,
        "Count" : Count,
        "Severity" : Severity,
        "Recommendation" : Recommendation
    })

def analyze_data_quality(df):

    issues = []

    duplicate_count = int(df.duplicated().sum())

    if duplicate_count > 0:
        issue_append(issues,
                     "Duplicate Rows",
                     "Dataset",
                     duplicate_count,
                     "Medium",
                     "Remove duplicate records"
                     )

    for col in df.columns:

        series = df[col]

        missing_count = int(series.isna().sum())

        if missing_count > 0:
            issue_append(issues,
                         "Missing Values",
                         col,
                         missing_count,
                         "High",
                         "Fill or remove missing values")

        if (
            pd.api.types.is_object_dtype(series.dtype)
            or pd.api.types.is_string_dtype(series.dtype)
        ):
            string_values = series.dropna().astype(str)

            empty_count = int(
                string_values.str.strip().eq("").sum()
            )

            if empty_count > 0 :
                issue_append(issues,
                             "Empty Strings",
                             col,
                             empty_count,
                             "Medium",
                             "Convert empty strings into missing values"
                             )

            whitespace_count = int(
                (
                    string_values != string_values.str.strip()
                ).sum()
            )

            if whitespace_count > 0 :
                issue_append(issues,
                             "Extra Whitespace",
                             col,
                             whitespace_count,
                             "Low",
                             "Remove leading and trailing spaces"
                             )

        if series.nunique(dropna = False) <= 1:
            issue_append(issues,
                         "Constant Column",
                         col,
                         1,
                         "Low",
                         "Review whether this column is necessary"
                         )

        if pd.api.types.is_numeric_dtype(series.dtype):
            infinite_count = int(
                np.isinf(series.dropna()).sum()
            )

            if infinite_count > 0:
                issue_append(issues,
                             "Infinite Values",
                             col,
                             infinite_count,
                             "High",
                             "Replace infinte values with missing values"
                             )

    return pd.DataFrame(
        issues,
        columns=[
            "Issue",
            "Column",
            "Count",
            "Severity",
            "Recommendation"
        ]
    )

def get_cleaning_suggestions(df):
    suggestions = []

    if df.duplicated().sum() > 0:
        suggestions.append(
            "Remove duplicate rows to avoid repeated records."
        )

    for col in df.columns :

        series = df[col]

        if series.isna().sum() > 0:
            if pd.api.types.is_numeric_dtype(series.dtype):
                suggestions.append(
                    f"{col}: consider filling missing values "
                    "using the most frequent value (mode)."
                )

        if (
            pd.api.types.is_object_dtype(series.dtype)
            or pd.api.types.is_string_dtype(series.dtype)
        ) :
            values = series.dropna().astype(str)

            if values.str.strip().eq("").any():
                suggestions.append(
                    f"{col}: convert empty strings into missing values."
                )

            if (values != values.str.strip()).any():
                suggestions.append(
                    f"{col}: Remove leading and trailing whitespace."
                )

        if series.nunique(dropna=False) <= 1:
            suggestions.append(
                f"{col}: Review this constant column before removing it."
            )

        if pd.api.types.is_numeric_dtype(series.dtype):
            if np.isinf(series.dropna()).any():
                suggestions.append(
                    f"{col}: Replace infinite values woth missing values"
                )

    return suggestions


def clean_dataset(
    df,
    remove_duplicates = False,
    trim_whitespace=False,
    convert_empty_to_missing=False,
    replace_infinite=False,
    drop_empty_rows=False,
    numeric_strategy=None,
    categorical_strategy=None
):
    cleaned_df = df.copy()

    cleaning_log = []

    if remove_duplicates :

        before = len(cleaned_df)

        cleaned_df = cleaned_df.drop_duplicates()

        removed = before - len(cleaned_df)

        cleaning_log.append({
            "Operation": "Remove Duplicates",
            "Affected Records": removed
        })

    for col in cleaned_df.columns:

        if (
            pd.api.types.is_object_dtype(cleaned_df[col].dtype)
            or pd.api.types.is_string_dtype(cleaned_df[col].dtype)
        ):
            if trim_whitespace:

                before = cleaned_df[col].copy()

                cleaned_df[col] = cleaned_df[col].apply(
                    lambda x: x.strip() if isinstance(x, str) else x
                )

                changed = int(
                    (before != cleaned_df[col]).fillna(False).sum()
                )

                cleaning_log.append({
                    "Operation": f"Trim Whitespace: {col}",
                    "Affected Records": changed
                })

            if convert_empty_to_missing:

                before = cleaned_df[col].isna().sum()

                cleaned_df[col] = cleaned_df[col].replace(
                    r"^\s*$",
                    pd.NA,
                    regex=True
                )

                changed = int(
                    cleaned_df[col].isna().sum() - before
                )

                cleaning_log.append({
                    "Operation": f"Convert Empty Strings: {col}",
                    "Affected Records": changed
                })

    if replace_infinite:

        numeric_cols = cleaned_df.select_dtypes(
            include=np.number
        ).columns

        for col in numeric_cols:

            count = int(
                np.isinf(cleaned_df[col].dropna()).sum()
            )

            cleaned_df[col] = cleaned_df[col].replace(
                [np.inf, -np.inf],
                np.nan
            )

            if count > 0:
                cleaning_log.append({
                    "Operation": f"Replace Infinite Values: {col}",
                    "Affected Records": count
                })

    if drop_empty_rows:

        before = len(cleaned_df)

        cleaned_df = cleaned_df.dropna(how="all")

        removed = before - len(cleaned_df)

        cleaning_log.append({
            "Operation": "Remove Completely Empty Rows",
            "Affected Records": removed
        })

    if numeric_strategy is not None:

        numeric_cols = cleaned_df.select_dtypes(
            include=np.number
        ).columns

        for col in numeric_cols:

            if cleaned_df[col].isna().any():

                if numeric_strategy == "median":
                    fill_value = cleaned_df[col].median()

                elif numeric_strategy == "mean":
                    fill_value = cleaned_df[col].mean()

                else:
                    raise ValueError(
                        "Numeric strategy must be 'median', 'mean', or None."
                    )

                if pd.notna(fill_value):

                    count = int(cleaned_df[col].isna().sum())

                    cleaned_df[col] = cleaned_df[col].fillna(
                        fill_value
                    )

                    cleaning_log.append({
                        "Operation": f"Fill {col} with {numeric_strategy}",
                        "Affected Records": count
                    })

    if categorical_strategy is not None:

        categorical_cols = cleaned_df.select_dtypes(
            include=["object", "category", "string"]
        ).columns

        if categorical_strategy != "mode":
            raise ValueError(
                "Categorical strategy must be 'mode' or None."
            )

        for col in categorical_cols:

            if cleaned_df[col].isna().any():

                mode_values = cleaned_df[col].mode(
                    dropna=True
                )

                if not mode_values.empty:

                    count = int(cleaned_df[col].isna().sum())

                    cleaned_df[col] = cleaned_df[col].fillna(
                        mode_values.iloc[0]
                    )

                    cleaning_log.append({
                        "Operation": f"Fill {col} with mode",
                        "Affected Records": count
                    })

    return cleaned_df, pd.DataFrame(cleaning_log)



