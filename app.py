
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

# Page Configuration
st.set_page_config(
    page_title="Water Quality Prediction",
    page_icon="💧",
    layout="wide"
)

# Load Saved Models
@st.cache_resource
def load_models():
    with open("water_potability_model.pkl", "rb") as f:
        model = pickle.load(f)

    with open("water_potability_scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    with open("water_potability_imputer.pkl", "rb") as f:
        imputer = pickle.load(f)

    return model, scaler, imputer


model, scaler, imputer = load_models()

# Load Dataset
data = pd.read_csv("Water Potability Dataset.csv")

# Title
st.title("💧 Water Quality Prediction System")
st.write("Machine Learning Based Water Potability Analysis")

st.divider()

# Sidebar Navigation
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    ["Dashboard", "Water Prediction", "Data Analysis"]
)

# --------------------------------
# DASHBOARD
# --------------------------------

if page == "Dashboard":

    st.header("Water Quality Dashboard")

    col1, col2, col3 = st.columns(3)

    total_samples = len(data)
    safe_samples = int(data["Potability"].sum())
    unsafe_samples = int((data["Potability"] == 0).sum())

    col1.metric("Total Samples", total_samples)
    col2.metric("Safe Water Samples", safe_samples)
    col3.metric("Unsafe Water Samples", unsafe_samples)

    # Dataset Overview
    st.subheader("Dataset Overview")

    st.dataframe(
        data.head(10),
        use_container_width=True
    )

    # Water Potability Distribution
    st.subheader("Water Potability Distribution")

    counts = data["Potability"].value_counts().reindex(
        [0, 1], fill_value=0
    )

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.pie(
        counts.values,
        labels=["Unsafe Water", "Safe Water"],
        autopct="%1.1f%%",
        startangle=90,
        colors=["#3498DB", "#F39C12"],
        textprops={"fontsize": 12},
        wedgeprops={"edgecolor": "white"}
    )

    ax.set_title(
        "Safe vs Unsafe Water Samples",
        fontsize=15
    )

    ax.axis("equal")

    st.pyplot(fig, use_container_width=True)

    plt.close(fig)


# --------------------------------
# WATER PREDICTION
# --------------------------------

elif page == "Water Prediction":

    st.header("Predict Water Potability")

    st.write(
        "Enter the water quality parameters below."
    )

    features = [
        "ph",
        "Hardness",
        "Solids",
        "Chloramines",
        "Sulfate",
        "Conductivity",
        "Organic_carbon",
        "Trihalomethanes",
        "Turbidity"
    ]

    values = []

    col1, col2 = st.columns(2)

    for i, feature in enumerate(features):

        with col1 if i % 2 == 0 else col2:

            value = st.number_input(
                feature,
                value=float(data[feature].median())
            )

            values.append(value)

    if st.button("Predict Water Quality"):

        input_data = pd.DataFrame(
            [values],
            columns=features
        )

        input_data = imputer.transform(input_data)

        input_data = scaler.transform(input_data)

        prediction = model.predict(input_data)[0]

        if prediction == 1:

            st.success(
                "Water is predicted as POTABLE (Safe)"
            )

        else:

            st.error(
                "Water is predicted as NOT POTABLE (Unsafe)"
            )

        if hasattr(model, "predict_proba"):

            probability = model.predict_proba(input_data)[0]

            confidence = float(max(probability))

            st.subheader("Prediction Confidence")

            st.progress(confidence)

            st.write(
                f"{confidence * 100:.2f}%"
            )


# --------------------------------
# DATA ANALYSIS
# --------------------------------

elif page == "Data Analysis":

    st.header("Water Quality Data Analysis")

    # Feature Distribution
    st.subheader("Feature Distribution")

    feature = st.selectbox(
        "Choose Water Parameter",
        data.select_dtypes(include="number").columns
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    sns.histplot(
        data[feature].dropna(),
        kde=True,
        ax=ax
    )

    ax.set_title(
        f"Distribution of {feature}"
    )

    ax.set_xlabel(feature)

    ax.set_ylabel("Frequency")

    st.pyplot(fig, use_container_width=True)

    plt.close(fig)

    # Correlation Heatmap
    st.subheader("Correlation Heatmap")

    fig, ax = plt.subplots(figsize=(10, 6))

    sns.heatmap(
        data.corr(numeric_only=True),
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        ax=ax
    )

    st.pyplot(fig, use_container_width=True)

    plt.close(fig)

    # Statistical Summary
    st.subheader("Statistical Summary")

    st.dataframe(
        data.describe(),
        use_container_width=True
    )
