"""
recommender.py
--------------
Item-based collaborative filtering.

We build a Customer x Product matrix from purchase history, then compute
cosine similarity between products. Given a product name, we return the
top-N most similar products.
"""

import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


def build_similarity(df: pd.DataFrame):
    """Build the product-product cosine similarity matrix.

    Returns (similarity_df, product_list).
    Rows/cols of similarity_df are product Descriptions.
    """
    # Customer x Product matrix: how many of each product a customer bought.
    matrix = df.pivot_table(
        index="CustomerID",
        columns="Description",
        values="Quantity",
        aggfunc="sum",
        fill_value=0,
    )

    # Similarity is between products, so compare the columns -> transpose.
    sim = cosine_similarity(matrix.T)
    sim_df = pd.DataFrame(sim, index=matrix.columns, columns=matrix.columns)

    return sim_df, list(matrix.columns)


def recommend(product_name: str, sim_df: pd.DataFrame, top_n: int = 5):
    """Return the top-N products most similar to product_name.

    Returns a list of (product_name, similarity_score) tuples, or None if the
    product is not found.
    """
    if product_name not in sim_df.index:
        return None

    scores = sim_df[product_name].sort_values(ascending=False)
    # Drop the product itself (similarity 1.0 with itself).
    scores = scores.drop(product_name)
    top = scores.head(top_n)
    return list(zip(top.index, top.values))


def build_recommendations(sim_df: pd.DataFrame, top_n: int = 10) -> dict:
    """Precompute the top-N similar products for every product.

    Returns a compact dict { product_name: [(similar_product, score), ...] }.
    This is tiny compared to the full similarity matrix, so it can be committed
    to GitHub and deployed to Streamlit Cloud without hitting file-size limits.
    """
    recommendations = {}
    for product in sim_df.index:
        scores = sim_df[product].sort_values(ascending=False).drop(product).head(top_n)
        recommendations[product] = [
            (name, float(score)) for name, score in zip(scores.index, scores.values)
        ]
    return recommendations


if __name__ == "__main__":
    from preprocessing import get_clean_data

    data = get_clean_data()
    sim_df, products = build_similarity(data)
    sample = products[0]
    print(f"Recommendations for '{sample}':")
    for name, score in recommend(sample, sim_df) or []:
        print(f"  {name}  (score={score:.3f})")
