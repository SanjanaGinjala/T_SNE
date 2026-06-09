import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris, load_wine, load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE

# ---------------------------
# Page Configuration
# ---------------------------

st.set_page_config(
    page_title="t-SNE Visualizer",
    page_icon="📊",
    layout="wide"
)

# ---------------------------
# Header
# ---------------------------

st.markdown("""
# 📊 t-SNE Dimensionality Reduction Explorer

Visualize high-dimensional datasets in **2D** using
**t-Distributed Stochastic Neighbor Embedding (t-SNE)**.

---
""")

# ---------------------------
# Sidebar
# ---------------------------

st.sidebar.header("⚙️ Settings")

dataset_option = st.sidebar.selectbox(
    "Choose Dataset",
    [
        "Iris",
        "Wine",
        "Breast Cancer"
    ]
)

# ---------------------------
# Load Dataset
# ---------------------------

if dataset_option == "Iris":
    dataset = load_iris(as_frame=True)
elif dataset_option == "Wine":
    dataset = load_wine(as_frame=True)
else:
    dataset = load_breast_cancer(as_frame=True)

df = dataset.frame

target_name = dataset.target_names

# ---------------------------
# Dataset Preview
# ---------------------------

st.subheader("📁 Dataset Preview")

col1, col2 = st.columns([2, 1])

with col1:
    st.dataframe(df.head())

with col2:
    st.metric(
        "Rows",
        df.shape[0]
    )

    st.metric(
        "Columns",
        df.shape[1]
    )

# ---------------------------
# Feature Selection
# ---------------------------

st.subheader("🎯 Feature Selection")

numeric_cols = df.select_dtypes(
    include=["float64", "int64"]
).columns.tolist()

if "target" in numeric_cols:
    numeric_cols.remove("target")

selected_features = st.multiselect(
    "Select Features",
    numeric_cols,
    default=numeric_cols
)

if len(selected_features) < 2:
    st.warning(
        "Please select at least 2 features."
    )
    st.stop()

# ---------------------------
# TSNE Parameters
# ---------------------------

st.subheader("⚙️ t-SNE Parameters")

c1, c2, c3 = st.columns(3)

with c1:
    perplexity = st.slider(
        "Perplexity",
        min_value=5,
        max_value=50,
        value=30
    )

with c2:
    learning_rate = st.slider(
        "Learning Rate",
        min_value=10,
        max_value=1000,
        value=200
    )

with c3:
    iterations = st.slider(
        "Iterations",
        min_value=250,
        max_value=3000,
        value=1000,
        step=250
    )

# ---------------------------
# Data Preparation
# ---------------------------

X = df[selected_features]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---------------------------
# Run TSNE
# ---------------------------

if st.button("🚀 Run t-SNE"):

    with st.spinner(
        "Performing dimensionality reduction..."
    ):

        tsne = TSNE(
            n_components=2,
            perplexity=perplexity,
            learning_rate=learning_rate,
            max_iter=iterations,
            random_state=42
        )

        X_tsne = tsne.fit_transform(
            X_scaled
        )

        result_df = pd.DataFrame(
            X_tsne,
            columns=["TSNE-1", "TSNE-2"]
        )

        if "target" in df.columns:
            result_df["Target"] = df["target"]

    st.success("t-SNE Completed Successfully!")

    # -----------------------
    # Result Table
    # -----------------------

    st.subheader("📋 Transformed Data")

    st.dataframe(
        result_df.head(20)
    )

    # -----------------------
    # Visualization
    # -----------------------

    st.subheader("📈 t-SNE Visualization")

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    if "Target" in result_df.columns:

        scatter = ax.scatter(
            result_df["TSNE-1"],
            result_df["TSNE-2"],
            c=result_df["Target"]
        )

        legend = ax.legend(
            *scatter.legend_elements(),
            title="Classes"
        )

        ax.add_artist(legend)

    else:

        ax.scatter(
            result_df["TSNE-1"],
            result_df["TSNE-2"]
        )

    ax.set_xlabel("TSNE-1")
    ax.set_ylabel("TSNE-2")
    ax.set_title(
        f"t-SNE Projection ({dataset_option} Dataset)"
    )

    st.pyplot(fig)

    # -----------------------
    # Statistics
    # -----------------------

    st.subheader("📊 Summary")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric(
            "Samples",
            len(result_df)
        )

    with c2:
        st.metric(
            "Features Used",
            len(selected_features)
        )

    with c3:
        st.metric(
            "Output Dimensions",
            2
        )

    # -----------------------
    # Download
    # -----------------------

    csv = result_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="⬇️ Download t-SNE Output",
        data=csv,
        file_name="tsne_output.csv",
        mime="text/csv"
    )

# ---------------------------
# Footer
# ---------------------------

st.markdown("---")
st.info(
    "t-SNE is primarily used for visualization of high-dimensional data in 2D or 3D."
)