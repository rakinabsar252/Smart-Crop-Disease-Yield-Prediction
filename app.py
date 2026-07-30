"""
Smart Crop Disease & Yield Prediction
AI-Based Decision Support System for Farmers

Main entry point. Run with:
    streamlit run app.py
"""

import streamlit as st
from utils.sidebar_theme import apply_sidebar_theme

st.set_page_config(
    page_title="Smart Crop Disease & Yield Prediction",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_sidebar_theme()

# ---------------------------------------------------------------------------
# Global theme (matches the project's color spec)
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
:root {
    --primary: #2E7D32;
    --primary-dark: #1B5E20;
    --secondary: #A5D6A7;
    --button: #388E3C;
    --card-bg: #F5F5F5;
    --accent: #F9A825;
    --cream: #FAF7F0;
}

.stApp { background-color: #FFFFFF; }

section[data-testid="stSidebar"] {
    background-color: var(--secondary);
}
section[data-testid="stSidebar"] * { color: #1B3A1D; }

h1, h2, h3 { color: var(--primary); }

div.stButton > button {
    background-color: var(--button);
    color: white;
    border-radius: 8px;
    border: none;
    padding: 0.5rem 1.2rem;
    font-weight: 600;
    transition: all 0.2s ease;
}
div.stButton > button:hover {
    background-color: var(--primary);
    color: white;
    transform: translateY(-1px);
    box-shadow: 0 4px 10px rgba(46, 125, 50, 0.25);
}

.metric-card {
    background-color: var(--card-bg);
    border-radius: 10px;
    padding: 1rem 1.2rem;
    border-left: 6px solid var(--primary);
}

/* ---------------- Hero ---------------- */
.hero {
    background: linear-gradient(120deg, var(--primary-dark) 0%, var(--primary) 55%, #4CAF50 100%);
    border-radius: 18px;
    padding: 2.6rem 2.4rem;
    margin-bottom: 1.8rem;
    box-shadow: 0 10px 30px rgba(27, 94, 32, 0.25);
    position: relative;
    overflow: hidden;
}
.hero::after {
    content: "";
    position: absolute;
    right: -60px;
    top: -60px;
    width: 220px;
    height: 220px;
    background: radial-gradient(circle, rgba(255,255,255,0.14) 0%, rgba(255,255,255,0) 70%);
    border-radius: 50%;
}
.hero-eyebrow {
    display: inline-block;
    background: rgba(255, 255, 255, 0.18);
    color: #EAFBE7;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    padding: 0.3rem 0.8rem;
    border-radius: 999px;
    margin-bottom: 0.9rem;
}
.hero-title {
    color: #FFFFFF;
    font-size: 2.3rem;
    font-weight: 800;
    margin: 0 0 0.35rem 0;
    line-height: 1.2;
}
.hero-subtitle {
    color: #E3F2E1;
    font-size: 1.08rem;
    font-weight: 400;
    margin: 0;
}

/* ---------------- Welcome section ---------------- */
.welcome-box {
    background: var(--cream);
    border-radius: 14px;
    padding: 1.6rem 1.8rem;
    border: 1px solid #ECE6D6;
    margin-bottom: 1.6rem;
}
.welcome-box h3 {
    margin-top: 0;
}
.welcome-box p {
    color: #3E4C3A;
    font-size: 1rem;
    line-height: 1.65;
}

/* ---------------- Module cards ---------------- */
.module-card {
    background-color: var(--card-bg);
    border-radius: 14px;
    padding: 1.3rem 1.2rem 1.1rem 1.2rem;
    border-top: 5px solid var(--primary);
    height: 100%;
    transition: transform 0.18s ease, box-shadow 0.18s ease;
}
.module-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 12px 22px rgba(0, 0, 0, 0.08);
}
.module-card.locked {
    border-top-color: #C9C9C9;
    opacity: 0.85;
}
.module-icon {
    font-size: 1.8rem;
    margin-bottom: 0.4rem;
    display: block;
}
.module-name {
    font-weight: 700;
    font-size: 1.02rem;
    color: #1B3A1D;
    margin-bottom: 0.55rem;
}
.status-badge {
    display: inline-block;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.03em;
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
}
.status-available {
    background: #DCF5DC;
    color: var(--primary-dark);
}
.status-soon {
    background: #F1F1F1;
    color: #757575;
}

.footer-note {
    text-align: center;
    color: #8A8A8A;
    font-size: 0.85rem;
    margin-top: 2.2rem;
    padding-top: 1rem;
    border-top: 1px solid #EEEEEE;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Hero
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <span class="hero-eyebrow">🌱 AI-Based Decision Support System</span>
        <div class="hero-title">Smart Crop Disease & Yield Prediction</div>
        <p class="hero-subtitle">Helping farmers make smarter, data-driven decisions — from field to harvest.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Home content (Streamlit auto-discovers pages/ for the sidebar nav)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="welcome-box">
        <h3>🌾 Welcome, Farmer!</h3>
        <p>
        This platform uses Artificial Intelligence and Machine Learning to help
        farmers <b>detect crop diseases</b>, <b>predict crop yield</b>, <b>recommend
        fertilizers</b>, and provide <b>weather-based farming suggestions</b>.
        </p>
        <p>
        Use the sidebar to navigate to a module. This build currently ships the
        <b>Crop Disease Detection</b> module end-to-end; the other three modules
        follow the same project structure and can be added the same way.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

modules = [
    ("🌿", "Disease Detection", "Available", True),
    ("🌾", "Yield Prediction", "Coming Soon", False),
    ("🧪", "Fertilizer Rec.", "Coming Soon", False),
    ("☁️", "Weather Rec.", "Coming Soon", False),
]

col1, col2, col3, col4 = st.columns(4)
for col, (icon, label, value, available) in zip((col1, col2, col3, col4), modules):
    with col:
        card_class = "module-card" if available else "module-card locked"
        badge_class = "status-available" if available else "status-soon"
        st.markdown(
            f"""
            <div class="{card_class}">
                <span class="module-icon">{icon}</span>
                <div class="module-name">{label}</div>
                <span class="status-badge {badge_class}">{value}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.write("")
st.info("👉 Open **🌿 Crop Disease Detection** from the sidebar to try a prediction.")

st.markdown(
    '<div class="footer-note">Smart Crop Disease & Yield Prediction · AI Decision Support for Farmers</div>',
    unsafe_allow_html=True,
)