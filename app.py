import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="GMM Customer Segmentation",
    page_icon="🎯",
    layout="wide"
)

df = pd.read_csv(
    "data/clustered_customers.csv"
)

st.title("🎯 Customer Segmentation using Gaussian Mixture Model")

tab1, tab2, tab3 = st.tabs(
    [
        "Dataset",
        "Clusters",
        "Insights"
    ]
)

with tab1:

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(50),
        use_container_width=True
    )

with tab2:

    st.subheader("Cluster Distribution")

    cluster_counts = (
        df["Cluster"]
        .value_counts()
        .sort_index()
    )

    st.bar_chart(cluster_counts)

    cluster = st.selectbox(
        "Select Cluster",
        sorted(df["Cluster"].unique())
    )

    st.dataframe(
        df[df["Cluster"] == cluster],
        use_container_width=True
    )

with tab3:

    st.subheader("Cluster Summary")

    summary = (
        df.groupby("Cluster")
        .mean(numeric_only=True)
        .round(2)
    )

    st.dataframe(
        summary,
        use_container_width=True
    )