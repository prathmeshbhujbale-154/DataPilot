import streamlit as st

st.set_page_config(
    page_title="DataPilot",
    page_icon="📊",
    layout="wide"
)

st.title("🚀 DataPilot")
st.subheader("Your Autonomous AI Data Scientist")

st.write(
    "Upload your dataset and let DataPilot "
    "analyze it using AI and Data Science."
)

uploaded_file = st.file_uploader(
    "Upload CSV or Excel file",
    type=["csv", "xlsx"]
)

if uploaded_file is not None:
    if uploaded_file.name.endswith(".csv"):
        import pandas as pd
        df = pd.read_csv(uploaded_file)
    else:
        import pandas as pd
        df = pd.read_excel(uploaded_file)

    st.success("Dataset uploaded successfully!")

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    col1, col2, col3 = st.columns(3)

    col1.metric("Rows", df.shape[0])
    col2.metric("Columns", df.shape[1])
    col3.metric("Missing Values", int(df.isnull().sum().sum()))