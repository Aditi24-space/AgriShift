import json
from pathlib import Path

import pandas as pd
import streamlit as st

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"
REPORT_DIR = BASE_DIR / "outputs" / "reports"
MODEL_DIR = BASE_DIR / "models"

st.set_page_config(
    page_title="AgriShift | Crop Pattern Intelligence",
    page_icon="🌾",
    layout="wide"
)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

@st.cache_data
def load_data():
    assignments = pd.read_csv(
        DATA_DIR / "district_year_cluster_assignments.csv"
    )

    diversification = pd.read_csv(
        DATA_DIR / "district_year_diversification_features.csv"
    )

    cluster_summary = pd.read_csv(
        REPORT_DIR / "cluster_interpretation.csv"
    )

    top_crops = pd.read_csv(
        REPORT_DIR / "cluster_top_crops.csv"
    )

    temporal = pd.read_csv(
        REPORT_DIR / "temporal_cluster_share_by_year.csv"
    )

    evaluation = pd.read_csv(
        REPORT_DIR / "cluster_model_evaluation.csv"
    )

    with open(MODEL_DIR / "model_metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)

    return (
        assignments,
        diversification,
        cluster_summary,
        top_crops,
        temporal,
        evaluation,
        metadata
    )


try:
    (
        assignments,
        diversification,
        cluster_summary,
        top_crops,
        temporal,
        evaluation,
        metadata
    ) = load_data()

except Exception as error:
    st.error(f"Unable to load project data: {error}")
    st.stop()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("🌾 AgriShift")

page = st.sidebar.radio(
    "Navigation",
    [
        "Project Overview",
        "District Explorer",
        "Cluster Analysis",
        "Historical Trends"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("Agricultural Diversification & Crop Pattern Intelligence in India")
st.sidebar.caption("Analysis period: 1997–2014")


# --------------------------------------------------
# PROJECT OVERVIEW
# --------------------------------------------------

if page == "Project Overview":

    st.title("🌾 AgriShift")
    st.subheader("Agricultural Diversification & Crop Pattern Intelligence")

    st.write(
        "AgriShift explores agricultural crop patterns across Indian "
        "districts using historical crop production data and unsupervised "
        "machine learning."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Analysis Period", "1997–2014")
    col2.metric("Clusters Identified", metadata["n_clusters"])
    col3.metric("Crop Features", len(metadata["crop_columns"]))

    st.markdown("---")

    st.subheader("Project Methodology")

    st.markdown("""
    1. **Data Collection:** Government of India district-wise crop production data.
    2. **Data Cleaning:** Handling missing values and inconsistent crop labels.
    3. **Feature Engineering:** Creating district-year crop portfolio shares.
    4. **Exploratory Analysis:** Studying crop distribution and diversification.
    5. **Machine Learning:** Applying K-Means clustering with a Hellinger transformation.
    6. **Interpretation:** Understanding the crop portfolio patterns represented by each cluster.
    7. **Temporal Analysis:** Exploring how cluster representation changes over time.
    """)

    st.info(
        "AgriShift identifies historical crop portfolio patterns. "
        "It does not forecast crop production or provide agricultural recommendations."
    )

    st.subheader("Model Evaluation")
    st.dataframe(evaluation, use_container_width=True)

    best_row = evaluation.loc[evaluation["silhouette_score"].idxmax()]

    st.metric(
        "Selected K",
        int(best_row["k"]),
        help="Number of clusters selected using the highest evaluated silhouette score."
    )

    st.caption(
        "The selected model has a moderate silhouette score. "
        "Clusters should be interpreted as broad patterns, not perfectly separated groups."
    )


# --------------------------------------------------
# DISTRICT EXPLORER
# --------------------------------------------------

elif page == "District Explorer":

    st.title("📍 District Explorer")
    st.write("Explore district-year observations and their assigned crop-pattern clusters.")

    st.subheader("Available Dataset")

    st.write(f"Total district-year observations: **{len(assignments):,}**")

    st.write("Available columns:")
    st.write(", ".join(assignments.columns.astype(str)))

    # Identify likely location and year columns
    state_col = next(
        (c for c in assignments.columns if "state" in c.lower()),
        None
    )

    district_col = next(
        (c for c in assignments.columns if "district" in c.lower()),
        None
    )

    year_col = next(
        (c for c in assignments.columns if "year" in c.lower()),
        None
    )

    filtered = assignments.copy()

    if state_col:
        states = sorted(filtered[state_col].dropna().unique())
        selected_state = st.selectbox("Select State", ["All"] + states)

        if selected_state != "All":
            filtered = filtered[filtered[state_col] == selected_state]

    if district_col:
        districts = sorted(filtered[district_col].dropna().unique())
        selected_district = st.selectbox(
            "Select District",
            ["All"] + districts
        )

        if selected_district != "All":
            filtered = filtered[filtered[district_col] == selected_district]

    if year_col:
        years = sorted(filtered[year_col].dropna().unique())
        selected_year = st.selectbox("Select Year", ["All"] + years)

        if selected_year != "All":
            filtered = filtered[filtered[year_col] == selected_year]

    st.subheader("Filtered Observations")
    st.dataframe(filtered, use_container_width=True)

    st.download_button(
        "Download Filtered Data",
        filtered.to_csv(index=False).encode("utf-8"),
        file_name="agrishift_filtered_data.csv",
        mime="text/csv"
    )


# --------------------------------------------------
# CLUSTER ANALYSIS
# --------------------------------------------------

elif page == "Cluster Analysis":

    st.title("📊 Cluster Analysis")

    st.write(
        "Six broad crop portfolio patterns were identified using K-Means clustering."
    )

    for _, row in cluster_summary.iterrows():

        with st.expander(
            f"Cluster {int(row['Cluster'])} — {row['Interpretation']}"
        ):

            st.write(row["Description"])

            col1, col2, col3 = st.columns(3)

            col1.metric("Observations", f"{int(row['Observations']):,}")
            col2.metric(
                "Crop Richness",
                round(row["crop_richness"], 2)
            )
            col3.metric(
                "Effective Number of Crops",
                round(row["effective_number_of_crops"], 2)
            )

            st.write("Top crops:", row["Top_3_Crops"])

            crop_data = top_crops[
                top_crops["Cluster"] == row["Cluster"]
            ].copy()

            st.bar_chart(
                crop_data.set_index("Crop")["Mean_Area_Share"]
            )


# --------------------------------------------------
# HISTORICAL TRENDS
# --------------------------------------------------

elif page == "Historical Trends":

    st.title("📈 Historical Crop Pattern Trends")

    st.write(
        "Explore how the share of district-year observations assigned "
        "to each cluster changed between 1997 and 2014."
    )

    temporal_plot = temporal.copy()
    temporal_plot = temporal_plot.set_index("Crop_Year")

    temporal_plot.columns = [
        f"Cluster {column}" for column in temporal_plot.columns
    ]

    st.subheader("Cluster Share by Year")

    st.line_chart(temporal_plot)

    st.caption(
        "Values represent the proportion of district-year observations "
        "assigned to each cluster in a given year."
    )

    st.subheader("Historical Data")

    st.dataframe(temporal, use_container_width=True)

    st.download_button(
        "Download Historical Data",
        temporal.to_csv(index=False).encode("utf-8"),
        file_name="agrishift_historical_trends.csv",
        mime="text/csv"
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("---")
st.caption("AgriShift | Built with Python, Pandas, Scikit-learn and Streamlit")