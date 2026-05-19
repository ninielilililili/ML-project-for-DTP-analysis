import streamlit as st
import pandas as pd
import numpy as np

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Unsupervised Accident Clustering",
    layout="wide"
)

# =========================
# LOAD & PREPARE DATA
# =========================
@st.cache_data
def load_data():
    df = pd.read_csv("AlmatyDTP.csv")
    df["Accident_Date"] = pd.to_datetime(df["Accident_Date"], errors="coerce")
    return df

df = load_data()

# Numeric features only (same logic as your notebook)
numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns
df_numeric = df[numeric_cols].dropna()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(df_numeric)

# =========================
# TRAIN KMEANS
# =========================
@st.cache_resource
def train_kmeans(X):
    kmeans = KMeans(n_clusters=3, random_state=42)
    labels = kmeans.fit_predict(X)
    return kmeans, labels

kmeans, labels = train_kmeans(X_scaled)
df_numeric["Cluster"] = labels

# =========================
# STREAMLIT UI
# =========================
st.title("Unsupervised Accident Clustering (KMeans)")
st.write(
    "This app groups accidents into clusters based on numeric features. "
    "Clusters represent different accident profiles."
)

st.divider()

# =========================
# CLUSTER OVERVIEW
# =========================
st.subheader(" Cluster Overview")

cluster_counts = df_numeric["Cluster"].value_counts().sort_index()
st.bar_chart(cluster_counts)

st.divider()

# =========================
# CLUSTER STATISTICS
# =========================
st.subheader("Cluster Characteristics")

cluster_means = df_numeric.groupby("Cluster").mean().round(2)
st.dataframe(cluster_means)

st.divider()

# =========================
# PCA VISUALIZATION
# =========================
st.subheader("Cluster Visualization (PCA)")

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

fig, ax = plt.subplots(figsize=(8,6))
scatter = ax.scatter(
    X_pca[:,0],
    X_pca[:,1],
    c=labels,
    cmap="Set2",
    alpha=0.6
)
ax.set_xlabel("PCA 1")
ax.set_ylabel("PCA 2")
ax.set_title("Accident Clusters (2D PCA Projection)")
st.pyplot(fig)

st.divider()

# =========================
# USER INPUT → CLUSTER ASSIGNMENT
# =========================
st.subheader(" Assign a New Accident to a Cluster")

input_data = {}

for col in numeric_cols:
    input_data[col] = st.number_input(
        f"{col}",
        value=float(df_numeric[col].median())
    )

if st.button("Assign Cluster"):
    input_df = pd.DataFrame([input_data])
    input_scaled = scaler.transform(input_df)
    cluster_pred = kmeans.predict(input_scaled)[0]

    st.success(f" This accident belongs to **Cluster {cluster_pred}**")

    st.write(" **Cluster profile (average values):**")
    st.dataframe(cluster_means.loc[[cluster_pred]])
