
import pandas as pd
import numpy as np

from data_quality_engine import (
    analyze_data_quality,
    get_cleaning_suggestions,
    clean_dataset
)

# Sample dataset containing intentional problems
df = pd.DataFrame({
    "Name": [
        " Rahul ",
        "Priya",
        "Amit",
        "Rahul ",
        "Sneha",
        "   "
    ],
    "Age": [22, 24, np.nan, 22, 25, 26],
    "Salary": [25000, 35000, 30000, 25000, np.inf, 40000],
    "Department": [
        "IT", "HR", "IT", "IT", "Finance", "HR"
    ],
    "Country": [
        "India", "India", "India",
        "India", "India", "India"
    ]
})

print("\n--- ORIGINAL DATASET ---")
print(df)

print("\n--- DATA QUALITY REPORT ---")
quality_report = analyze_data_quality(df)
print(quality_report)

print("\n--- CLEANING SUGGESTIONS ---")
suggestions = get_cleaning_suggestions(df)

for suggestion in suggestions:
    print("-", suggestion)

print("\n--- CLEANING DATASET ---")
cleaned_df, cleaning_log = clean_dataset(
    df,
    remove_duplicates=True,
    trim_whitespace=True,
    convert_empty_to_missing=True,
    replace_infinite=True,
    drop_empty_rows=False,
    numeric_strategy="median",
    categorical_strategy="mode"
)

print("\n--- CLEANED DATASET ---")
print(cleaned_df)

print("\n--- CLEANING LOG ---")
print(cleaning_log)

print("\nOriginal dataset rows:", len(df))
print("Cleaned dataset rows:", len(cleaned_df))
