
import streamlit as st
import pandas as pd
import plotly.express as px
from eda_engine import (
    correlation_heatmap,
    distribution_charts,
    boxplot_charts,
    scatter_charts,
    detect_outliers,
    generate_eda_insights
)

from data_engine import profile_data
from data_quality_engine import (
    analyze_data_quality,
    get_cleaning_suggestions,
    clean_dataset
)


st.set_page_config(
    page_title="DataPilot | AI Data Scientist",
    page_icon="📊",
    layout="wide"
)

st.title("🚀 DataPilot",text_alignment="center")
st.caption("Your Autonomous AI Data Scientist",text_alignment="center")

st.divider()

st.header("Upload your dataset",text_alignment="center")

uploaded_file = st.file_uploader(
    "Choose a CSV or Excel file",
    type=["csv", "xlsx"]
)

if uploaded_file is not None:

    try:
        if uploaded_file.name.lower().endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)

        if df.empty:
            st.warning("Your uploaded dataset is empty.")
            st.stop()

        st.success("Dataset uploaded successfully!")

        # Generate profile
        profile = profile_data(df)

        overview = profile["overview"]

        # Dataset overview
        st.header("📊 Dataset Overview")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Rows", overview["total_rows"])
        col2.metric("Total Columns", overview["total_columns"])
        col3.metric("Duplicate Rows", overview["duplicate_rows"])
        col4.metric(
            "Memory Usage",
            f'{overview["memory_usage"]} KB'
        )

        st.divider()

        # Tabs
        tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
            "Dataset Preview",
            "Column Analysis",
            "Missing Values",
            "Statistics",
            "Data Quality",
            "Exploratory Data Analysis",
            "Data Cleaning"
        ])

        with tab1:
            st.subheader("Dataset Preview")
            st.dataframe(df.head(20), use_container_width=True)

        with tab2:
            st.subheader("Column Information")
            st.dataframe(
                profile["columns"],
                use_container_width=True,
                hide_index=True
            )

        with tab3:
            st.subheader("Missing Value Analysis")

            missing_df = profile["missing"]

            if missing_df.empty:
                st.success("No missing values found!")
            else:
                st.dataframe(
                    missing_df[
                        ["Column", "Missing Values", "Missing (%)"]
                    ],
                    use_container_width=True,
                    hide_index=True
                )

                fig = px.bar(
                    missing_df,
                    x="Column",
                    y="Missing (%)",
                    title="Missing Values by Column",
                    text="Missing (%)"
                )

                st.plotly_chart(fig, use_container_width=True)

        with tab4:
            st.subheader("Numerical Statistics")

            numeric_summary = profile["numeric_summary"]

            if numeric_summary.empty:
                st.info("No numerical columns found.")
            else:
                st.dataframe(
                    numeric_summary,
                    use_container_width=True
                )

            st.subheader("Categorical Statistics")

            categorical_summary = profile["categorical_summary"]

            if categorical_summary.empty:
                st.info("No categorical columns found.")
            else:
                st.dataframe(
                    categorical_summary,
                    use_container_width=True,
                    hide_index=True
                )

        with tab5:
            st.subheader("Data Quality Report")

            st.write("**Duplicate Rows:**",
                     overview["duplicate_rows"])

            st.write("**Constant Columns:**")
            if profile["constant_columns"]:
                st.write(profile["constant_columns"])
            else:
                st.success("No constant columns found.")

            st.write("**High-Cardinality Columns:**")
            if profile["high_cardinality"]:
                st.write(profile["high_cardinality"])
            else:
                st.success("No high-cardinality columns detected.")
        
        with tab6:
            st.header("🔍 Exploratory Data Analysis")

            numeric_columns = df.select_dtypes(
                include="number"
            ).columns.tolist()

            if not numeric_columns:
                st.warning(
                    "No numerical columns available for EDA."
                )
            else:
                # 1. Automated insights
                st.subheader("🤖 Automated EDA Insights")

                insights = generate_eda_insights(df)

                for insight in insights:
                    st.info(insight)

                st.divider()

                # 2. Correlation heatmap
                st.subheader("📊 Correlation Analysis")

                heatmap = correlation_heatmap(df)

                if heatmap is not None:
                    st.plotly_chart(
                        heatmap,
                        use_container_width=True
                    )
                else:
                    st.info(
                        "At least two numerical columns "
                        "are required for correlation analysis."
                    )

                st.divider()

                # 3. Distribution charts
                st.subheader("📈 Numerical Distributions")

                for col, fig in distribution_charts(df):
                    with st.expander(
                        f"Distribution: {col}",
                        expanded=False
                    ):
                        st.plotly_chart(
                            fig,
                            use_container_width=True
                        )

                st.divider()

                # 4. Box plots
                st.subheader("📦 Outlier Visualization")

                for col, fig in boxplot_charts(df):
                    with st.expander(
                        f"Box Plot: {col}",
                        expanded=False
                    ):
                        st.plotly_chart(
                            fig,
                            use_container_width=True
                        )

                # 5. Outlier summary
                st.subheader("Outlier Detection Summary")

                outlier_df = detect_outliers(df)

                if not outlier_df.empty:
                    st.dataframe(
                        outlier_df,
                        use_container_width=True,
                        hide_index=True
                    )

                st.divider()

                # 6. Scatter plots
                st.subheader("🔗 Variable Relationships")

                scatter_results = scatter_charts(df)

                if scatter_results:
                    for x_col, y_col, fig in scatter_results:
                        with st.expander(
                            f"{x_col} vs {y_col}",
                            expanded=False
                        ):
                            st.plotly_chart(
                                fig,
                                use_container_width=True
                            )
                else:
                    st.info(
                        "At least two numerical columns "
                        "are required for scatter plots."
                    )

        with tab7 :

            st.header("Data Quality & Cleaning")

            st.subheader("1. Data Quality Report")

            quality_report = analyze_data_quality(df)

            if quality_report.empty:
                st.success("No issues detected by the current quality checks.")
            else:
                st.dataframe(
                    quality_report,
                    use_container_width=True,
                    hide_index=True
                )

            st.divider()

            st.subheader("2. Recoomended Cleaning Operations")

            suggestions = get_cleaning_suggestions(df)

            if suggestions:
                for suggestion in suggestions:
                    st.info(suggestion)
            else:
                st.success("No cleaning suggestions at this time.")

            st.divider()

            st.subheader("3. Configure Data Cleaning")

            remove_duplicates = st.checkbox(
                "Remove duplicate rows"
            )

            trim_whitespace = st.checkbox(
                "Remove leading and trailing whitespace"
            )

            convert_empty = st.checkbox(
                "Convert empty strings into missing values"
            )

            replace_infinite = st.checkbox(
                "replace infinite values with missing values"
            )

            drop_empty_rows = st.checkbox(
                "Remove completely empty rows"
            )

            numeric_strategy = st.selectbox(
                "Numerical missing value strategy",
                ["None","median","mean"]
            )

            categorical_strategy = st.selectbox(
                "Categorical missing value strategy.",
                ["None","Mode"]
            )

            if st.button("Apply Cleaning", type="primary"):

                cleaned_df, cleaning_log = clean_dataset(
                    df,
                    remove_duplicates=remove_duplicates,
                    trim_whitespace=trim_whitespace,
                    convert_empty_to_missing=convert_empty,
                    replace_infinite=replace_infinite,
                    drop_empty_rows=drop_empty_rows,
                    numeric_strategy=(
                        None if numeric_strategy == "None"
                        else numeric_strategy.lower()
                    ),
                    categorical_strategy=(
                        None if categorical_strategy == "None"
                        else categorical_strategy.lower()
                    )
                )
                st.session_state["cleaned_df"] = cleaned_df
                st.session_state["cleaning_log"] = cleaning_log

                st.success("Data Cleaning Completed")

            if  "cleaned_df" in st.session_state:

                st.divider()

                st.subheader("4. Cleaned Dataset")

                cleaned_df = st.session_state["cleaned_df"]

                st.dataframe(
                    cleaned_df,
                    use_container_width=True
                )

                st.subheader("Cleaning Operations Log")

                cleaning_log = st.session_state["cleaning_log"]

                if cleaning_log.empty:
                    st.info("No cleaning operations were necessary.")
                else:
                    st.dataframe(
                        cleaning_log,
                        use_container_width=True,
                        hide_index=True
                    )

                csv_data = cleaned_df.to_csv(
                    index = False
                ).encode("utf-8")

                st.download_button(
                    label="Download Cleaned CSV",
                    data = csv_data,
                    file_name="datapilot_cleaned_dataset.csv",
                    mime = "text/csv"
                )

    except Exception as e:
        st.error(f"Unable to process dataset: {e}")

else:
    st.info("Upload a CSV or Excel file to begin your analysis.")
