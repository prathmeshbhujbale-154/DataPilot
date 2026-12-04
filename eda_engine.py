import numpy as np 
import pandas as pd 
import plotly.express as px


def get_numeric_columns(df):
    return df.select_dtypes(include=np.number).columns.tolist()

def correlation_heatmap(df):
    numeric_df = df[get_numeric_columns(df)]

    if numeric_df.shape[1] < 2:
        return None

    corr = numeric_df.corr()

    fig = px.imshow(
        corr,
        text_auto = ".2f",
        color_continuous_scale="RdBu_r",
        aspect="auto",
        zmin=-1,
        zmax=1,
        title="Correlation Heatmap"
    )
    return fig

def distribution_charts(df):
    figures = []

    for col in get_numeric_columns(df):
        fig = px.histogram(
            df,
            x=col,
            marginal="box",
            title=f"Distribution of {col}",
            color_discrete_sequence=["#3498db"]
        )

        figures.append((col, fig))

    return figures

def boxplot_charts(df):
    figures = []

    for col in get_numeric_columns(df):
        fig = px.box(
            df,
            y=col,
            points="outliers",
            title=f"Outlier Analysis: {col}",
            color_discrete_sequence=["#e74c3c"]
        )

        figures.append((col, fig))

    return figures   

def scatter_charts(df):
    numeric_cols = get_numeric_columns(df)
    figures = []

    if len(numeric_cols) < 2:
        return figures

    for i in range(min(len(numeric_cols), 5)):
        for j in range(i + 1, min(len(numeric_cols), 5)):
            x_col = numeric_cols[i]
            y_col = numeric_cols[j]

            fig = px.scatter(
                df,
                x=x_col,
                y=y_col,
                title=f"{x_col} vs {y_col}",
                trendline="ols"
            )

            figures.append((x_col, y_col, fig))

    return figures

def detect_outliers(df):

    results = []

    for col in get_numeric_columns(df):
        series = df[col].dropna()

        if series.empty:
            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)

        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outlier_count = int(
            ((series < lower_bound) |
             (series > upper_bound)).sum()
        )

        results.append({
            "Column": col,
            "Lower Bound": round(lower_bound, 2),
            "Upper Bound": round(upper_bound, 2),
            "Outlier Count": outlier_count,
            "Outlier (%)": round(
                outlier_count / len(series) * 100, 2
            )
        })

    return pd.DataFrame(results)

def generate_eda_insights(df):

    insights = []

    numeric_cols = get_numeric_columns(df)

    if not numeric_cols:
        return ["No numeric columns found for numerical EDA."]

    if len(numeric_cols) >= 2:
        corr = df[numeric_cols].corr()

        for i in range(len(numeric_cols)):
            for j in range(i + 1, len(numeric_cols)):
                value = corr.iloc[i, j]

                if pd.isna(value):
                    continue

                if abs(value) >= 0.7:
                    direction = (
                        "positive" if value > 0 else "negative"
                    )

                    insights.append(
                        f"{numeric_cols[i]} and {numeric_cols[j]} "
                        f"have a strong {direction} correlation "
                        f"({value:.2f})."
                    )
                    
    for col in numeric_cols:
        series = df[col].dropna()

        if len(series) < 2:
            continue

        skewness = series.skew()

        if skewness > 1:
            insights.append(
                f"{col} has a positively skewed distribution."
            )
        elif skewness < -1:
            insights.append(
                f"{col} has a negatively skewed distribution."
            )

    if not insights:
        insights.append(
            "No strong correlations or highly skewed "
            "numerical distributions were detected."
        )

    return insights
