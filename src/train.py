"""
train.py
--------
Run the full pipeline and save every artefact the Streamlit app needs:

  models/kmeans.joblib          -> fitted KMeans model
  models/scaler.joblib          -> fitted StandardScaler
  models/segment_map.joblib     -> {cluster_id: "Segment label"}
  models/recommendations.joblib -> {product: [(similar_product, score), ...]}

Run from the project root:  python src/train.py
"""

import os
import sys

import joblib

# Make sibling modules importable whether run from root or from src/.
sys.path.append(os.path.dirname(__file__))

from preprocessing import get_clean_data
from rfm_clustering import build_rfm, scale_rfm, fit_kmeans, label_segments
from recommender import build_similarity, build_recommendations

MODELS_DIR = "models"
N_CLUSTERS = 4


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)

    print("1/4  Loading and cleaning data...")
    data = get_clean_data()
    print(f"     {len(data):,} clean transactions.")

    print("2/4  Building RFM features and clustering...")
    rfm = build_rfm(data)
    scaled, scaler = scale_rfm(rfm)
    kmeans = fit_kmeans(scaled, n_clusters=N_CLUSTERS)
    segment_map = label_segments(rfm, kmeans.labels_)
    print(f"     Segments: {segment_map}")

    print("3/4  Building product similarity and top-N recommendations...")
    sim_df, _ = build_similarity(data)
    recommendations = build_recommendations(sim_df, top_n=10)
    print(f"     {len(recommendations)} products with recommendations.")

    print("4/4  Saving models...")
    joblib.dump(kmeans, os.path.join(MODELS_DIR, "kmeans.joblib"))
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.joblib"))
    joblib.dump(segment_map, os.path.join(MODELS_DIR, "segment_map.joblib"))
    # Compact recommendations file (small enough to commit to GitHub / deploy).
    joblib.dump(recommendations, os.path.join(MODELS_DIR, "recommendations.joblib"), compress=3)

    print("\n✅ Done. Now run:  streamlit run app.py")


if __name__ == "__main__":
    main()
