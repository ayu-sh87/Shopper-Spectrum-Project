"""
app.py
------
Shopper Spectrum — a professional Streamlit web app.

Sidebar navigation with three pages:
  • Home            — project overview and dataset stats
  • Clustering      — customer segmentation (Recency / Frequency / Monetary)
  • Recommendation  — item-based product recommender

Run:  streamlit run app.py
(Run `python src/train.py` first if the models/ folder is empty.)
"""

import difflib
import os

import joblib
import pandas as pd
import streamlit as st

MODELS_DIR = "models"

# Real figures from the trained pipeline (see src/train.py output).
STATS = {
    "raw": "541,909",
    "clean": "392,692",
    "customers": "4,338",
    "products": "3,877",
    "segments": "4",
}

# Friendly display names + colours + guidance for each segment.
SEGMENT_INFO = {
    "High-Value": {
        "name": "High-Value Customer",
        "color": "#16A34A",
        "desc": "Frequent, recent, high-spending. Your best customers — reward and retain them.",
    },
    "Regular": {
        "name": "Regular Customer",
        "color": "#2563EB",
        "desc": "Loyal, steady buyers. Nurture them toward premium offers and loyalty perks.",
    },
    "Occasional": {
        "name": "Occasional Shopper",
        "color": "#F59E0B",
        "desc": "Shops now and then. Encourage repeat purchases with targeted promotions.",
    },
    "At-Risk": {
        "name": "At-Risk Customer",
        "color": "#DC2626",
        "desc": "Hasn't purchased in a long time. Re-engage with win-back campaigns.",
    },
}

st.set_page_config(page_title="Shopper Spectrum", page_icon="🛒", layout="wide")


# ============================================================== STYLING
def inject_css():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"], .stApp { font-family: 'Inter', -apple-system, sans-serif; }
        .stApp { background: #F7F8FA; }

        /* Hide Streamlit chrome for a cleaner look */
        #MainMenu, footer, header { visibility: hidden; }
        .block-container { padding-top: 2.5rem; padding-bottom: 3rem; max-width: 1100px; }

        /* ---------- Sidebar ---------- */
        section[data-testid="stSidebar"] {
            background: #FFFFFF;
            border-right: 1px solid #ECECF1;
        }
        section[data-testid="stSidebar"] .block-container { padding-top: 1.5rem; }

        .brand {
            font-size: 1.25rem; font-weight: 800; color: #1A1D29;
            display: flex; align-items: center; gap: 8px; margin-bottom: 0.25rem;
        }
        .brand-sub { font-size: 0.78rem; color: #8A8F9C; margin-bottom: 1.5rem; }

        /* Nav radio -> styled pill list */
        div[role="radiogroup"] { gap: 6px; }
        div[role="radiogroup"] > label {
            display: flex; align-items: center;
            padding: 11px 16px; border-radius: 10px;
            cursor: pointer; font-weight: 500; font-size: 0.95rem; color: #4B5160;
            transition: all .15s ease; margin: 0;
        }
        div[role="radiogroup"] > label:hover { background: #F3F4F6; }
        div[role="radiogroup"] > label:has(input:checked) {
            background: #E03131; color: #FFFFFF;
            box-shadow: 0 6px 16px rgba(224,49,49,.28);
        }
        /* hide the default radio circle */
        div[role="radiogroup"] > label > div:first-of-type { display: none; }

        /* ---------- Headings ---------- */
        .page-title { font-size: 2.3rem; font-weight: 800; color: #1A1D29; letter-spacing: -0.02em; margin-bottom: 0.2rem; }
        .page-sub { font-size: 1rem; color: #6B7280; margin-bottom: 2rem; }
        .eyebrow { font-size: 0.78rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: #E03131; margin-bottom: 0.6rem; }

        /* ---------- Buttons ---------- */
        .stButton > button {
            background: #FFFFFF; color: #E03131;
            border: 1.5px solid #E03131; border-radius: 10px;
            font-weight: 600; padding: 0.5rem 1.6rem; transition: all .15s ease;
        }
        .stButton > button:hover {
            background: #E03131; color: #FFFFFF;
            border-color: #E03131; box-shadow: 0 6px 16px rgba(224,49,49,.25);
        }

        /* ---------- Cards ---------- */
        .stat-card {
            background: #FFFFFF; border: 1px solid #ECECF1; border-radius: 14px;
            padding: 1.3rem 1.4rem; height: 100%;
        }
        .stat-num { font-size: 1.9rem; font-weight: 800; color: #1A1D29; letter-spacing: -0.02em; }
        .stat-label { font-size: 0.85rem; color: #6B7280; margin-top: 0.15rem; }

        .feature-card {
            background: #FFFFFF; border: 1px solid #ECECF1; border-radius: 14px;
            padding: 1.6rem 1.7rem; height: 100%;
        }
        .feature-card h3 { font-size: 1.15rem; font-weight: 700; color: #1A1D29; margin: 0.4rem 0 0.5rem; }
        .feature-card p { font-size: 0.93rem; color: #6B7280; line-height: 1.55; margin: 0; }

        .result-card {
            background: #FFFFFF; border: 1px solid #ECECF1; border-radius: 16px;
            padding: 1.8rem 2rem; margin-top: 1.5rem;
        }
        .result-eyebrow { font-size: 0.85rem; color: #8A8F9C; margin-bottom: 0.4rem; }
        .result-value { font-size: 1.9rem; font-weight: 800; letter-spacing: -0.01em; }
        .result-desc { font-size: 0.95rem; color: #6B7280; margin-top: 0.6rem; line-height: 1.55; }

        .rec-card {
            display: flex; align-items: center; gap: 16px;
            background: #FFFFFF; border: 1px solid #ECECF1; border-radius: 12px;
            padding: 0.9rem 1.2rem; margin-bottom: 0.6rem;
        }
        .rec-num {
            min-width: 30px; height: 30px; border-radius: 8px;
            background: #FEECEC; color: #E03131; font-weight: 700;
            display: flex; align-items: center; justify-content: center; font-size: 0.9rem;
        }
        .rec-name { flex: 1; font-weight: 600; color: #1A1D29; font-size: 0.96rem; }
        .rec-score { font-size: 0.82rem; color: #16A34A; font-weight: 600; }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ============================================================== MODELS
@st.cache_resource
def load_models():
    files = {
        "kmeans": "kmeans.joblib",
        "scaler": "scaler.joblib",
        "segment_map": "segment_map.joblib",
        "recommendations": "recommendations.joblib",
    }
    if any(not os.path.exists(os.path.join(MODELS_DIR, f)) for f in files.values()):
        return None
    return {k: joblib.load(os.path.join(MODELS_DIR, v)) for k, v in files.items()}


# ============================================================== PAGES
def page_home():
    st.markdown('<div class="eyebrow">E-Commerce & Retail Analytics</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-title">Shopper Spectrum</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-sub">Turning raw transaction data into customer segments and smart product recommendations.</div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    cards = [
        (c1, STATS["clean"], "Clean transactions"),
        (c2, STATS["customers"], "Customers analysed"),
        (c3, STATS["products"], "Products covered"),
        (c4, STATS["segments"], "Customer segments"),
    ]
    for col, num, label in cards:
        col.markdown(
            f'<div class="stat-card"><div class="stat-num">{num}</div>'
            f'<div class="stat-label">{label}</div></div>',
            unsafe_allow_html=True,
        )

    st.write("")
    st.write("")
    f1, f2 = st.columns(2)
    f1.markdown(
        '<div class="feature-card"><div class="eyebrow">Module 01</div>'
        '<h3>Customer Segmentation</h3>'
        '<p>Enter a customer&#39;s Recency, Frequency, and Monetary values and instantly '
        'see which segment they belong to — powered by RFM analysis and K-Means clustering. '
        'Open the <b>Clustering</b> tab to try it.</p></div>',
        unsafe_allow_html=True,
    )
    f2.markdown(
        '<div class="feature-card"><div class="eyebrow">Module 02</div>'
        '<h3>Product Recommender</h3>'
        '<p>Type any product name and get five similar products, ranked by purchase-pattern '
        'similarity using item-based collaborative filtering. Open the <b>Recommendation</b> '
        'tab to try it.</p></div>',
        unsafe_allow_html=True,
    )


def page_clustering(models):
    st.markdown('<div class="page-title">Customer Segmentation</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-sub">Enter a customer&#39;s purchase behaviour to predict their segment.</div>',
        unsafe_allow_html=True,
    )

    recency = st.number_input("Recency (days since last purchase)", min_value=0, value=30, step=1)
    frequency = st.number_input("Frequency (number of purchases)", min_value=0, value=5, step=1)
    monetary = st.number_input("Monetary (total spend)", min_value=0.0, value=500.0, step=50.0)

    if st.button("Predict Segment"):
        x = models["scaler"].transform(
            pd.DataFrame([[recency, frequency, monetary]], columns=["Recency", "Frequency", "Monetary"])
        )
        cluster = int(models["kmeans"].predict(x)[0])
        raw_label = models["segment_map"].get(cluster, "Unknown")
        info = SEGMENT_INFO.get(raw_label, {"name": raw_label, "color": "#444", "desc": ""})

        st.markdown(
            f'<div class="result-card" style="border-left:6px solid {info["color"]}">'
            f'<div class="result-eyebrow">This customer belongs to</div>'
            f'<div class="result-value" style="color:{info["color"]}">{info["name"]}</div>'
            f'<div class="result-desc">{info["desc"]}</div></div>',
            unsafe_allow_html=True,
        )


def page_recommendation(models):
    st.markdown('<div class="page-title">Product Recommender</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-sub">Enter a product name to find five similar products.</div>',
        unsafe_allow_html=True,
    )

    recs = models["recommendations"]
    # Case-insensitive lookup table: UPPERCASE -> original product name.
    lookup = {p.upper().strip(): p for p in recs.keys()}

    query = st.text_input("Enter Product Name", placeholder="e.g. WHITE HANGING HEART T-LIGHT HOLDER")

    if st.button("Recommend"):
        if not query.strip():
            st.warning("Please enter a product name to get recommendations.")
            return

        key = query.upper().strip()
        if key not in lookup:
            suggestions = difflib.get_close_matches(key, lookup.keys(), n=3, cutoff=0.4)
            st.error("That product wasn't found in the catalogue.")
            if suggestions:
                st.caption("Did you mean: " + "  ·  ".join(lookup[s] for s in suggestions))
            return

        product = lookup[key]
        top = recs[product][:5]

        st.markdown(
            f'<p style="color:#6B7280;margin:1.2rem 0 0.6rem;">Products similar to '
            f'<b style="color:#1A1D29;">{product}</b>:</p>',
            unsafe_allow_html=True,
        )
        for i, (name, score) in enumerate(top, start=1):
            st.markdown(
                f'<div class="rec-card"><span class="rec-num">{i}</span>'
                f'<span class="rec-name">{name}</span>'
                f'<span class="rec-score">{score:.0%} match</span></div>',
                unsafe_allow_html=True,
            )


# ============================================================== APP
def main():
    inject_css()

    with st.sidebar:
        st.markdown('<div class="brand">🛒 Shopper Spectrum</div>', unsafe_allow_html=True)
        st.markdown('<div class="brand-sub">Segmentation & Recommendations</div>', unsafe_allow_html=True)
        page = st.radio(
            "Navigation",
            ["🏠  Home", "📊  Clustering", "🛒  Recommendation"],
            label_visibility="collapsed",
        )

    models = load_models()
    if models is None:
        st.markdown('<div class="page-title">Shopper Spectrum</div>', unsafe_allow_html=True)
        st.error(
            "Models not found. Run **`python src/train.py`** first "
            "(after placing your dataset at `data/online_retail.csv`)."
        )
        return

    if "Home" in page:
        page_home()
    elif "Clustering" in page:
        page_clustering(models)
    else:
        page_recommendation(models)


if __name__ == "__main__":
    main()
