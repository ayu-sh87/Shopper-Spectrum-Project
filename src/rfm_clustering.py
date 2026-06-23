"""
rfm_clustering.py
-----------------
Build RFM features, scale them, choose the number of clusters with the
elbow + silhouette methods, fit KMeans, and label each cluster with a
business-friendly segment name.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


def build_rfm(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Recency, Frequency, Monetary per customer."""
    # Reference date = day after the last transaction in the dataset.
    snapshot_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

    rfm = df.groupby("CustomerID").agg(
        Recency=("InvoiceDate", lambda x: (snapshot_date - x.max()).days),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("TotalPrice", "sum"),
    ).reset_index()

    # Guard against any non-positive monetary values left over.
    rfm = rfm[rfm["Monetary"] > 0].reset_index(drop=True)
    return rfm


def scale_rfm(rfm: pd.DataFrame):
    """Standardise the three RFM columns. Returns (scaled_array, scaler)."""
    scaler = StandardScaler()
    scaled = scaler.fit_transform(rfm[["Recency", "Frequency", "Monetary"]])
    return scaled, scaler


def find_best_k(scaled, k_range=range(2, 11)):
    """Return inertias and silhouette scores for a range of k values.

    Useful for plotting the elbow curve in the notebook.
    """
    inertias, silhouettes = [], []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(scaled)
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(scaled, labels))
    return list(k_range), inertias, silhouettes


def fit_kmeans(scaled, n_clusters=4):
    """Fit the final KMeans model."""
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    km.fit(scaled)
    return km


def label_segments(rfm: pd.DataFrame, labels: np.ndarray) -> dict:
    """Map raw cluster numbers to business segment names using RFM averages.

    We rank clusters by a simple value score (high frequency + high monetary +
    low recency = more valuable) and assign the four standard labels.
    """
    rfm = rfm.copy()
    rfm["Cluster"] = labels
    summary = rfm.groupby("Cluster")[["Recency", "Frequency", "Monetary"]].mean()

    # Higher score = more valuable customer.
    score = summary["Frequency"].rank() + summary["Monetary"].rank() - summary["Recency"].rank()
    ordered = score.sort_values(ascending=False).index.tolist()

    names = ["High-Value", "Regular", "Occasional", "At-Risk"]
    mapping = {}
    for i, cluster_id in enumerate(ordered):
        mapping[int(cluster_id)] = names[i] if i < len(names) else f"Segment-{i}"
    return mapping


if __name__ == "__main__":
    from preprocessing import get_clean_data

    data = get_clean_data()
    rfm = build_rfm(data)
    scaled, _ = scale_rfm(rfm)
    km = fit_kmeans(scaled, n_clusters=4)
    mapping = label_segments(rfm, km.labels_)
    print("Cluster -> Segment label:", mapping)
