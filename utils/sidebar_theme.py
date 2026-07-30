"""
Shared sidebar styling.

Gives the auto-generated Streamlit page navigation a gradient background,
rounded hover/active nav pills, and a small brand header + footer. Import
and call `apply_sidebar_theme()` once near the top of any page (right
after st.set_page_config) to keep the sidebar look consistent across
every page of the app.
"""

import streamlit as st

_SIDEBAR_CSS = """
<style>
:root {
    --primary: #2E7D32;
    --primary-dark: #1B5E20;
    --secondary: #A5D6A7;
    --accent: #F9A825;
}

section[data-testid="stSidebar"] {
    background:
        radial-gradient(circle at 15% 0%, rgba(255,255,255,0.35) 0%, rgba(255,255,255,0) 40%),
        linear-gradient(160deg, #2E7D32 0%, #4CAF50 45%, #A5D6A7 100%);
    box-shadow: 3px 0 18px rgba(27, 94, 32, 0.22);
    position: relative;
}
section[data-testid="stSidebar"] * { color: #FFFFFF; }
section[data-testid="stSidebar"] > div:first-child {
    background-image:
        radial-gradient(rgba(255, 255, 255, 0.15) 1px, transparent 1.5px);
    background-size: 18px 18px;
    background-position: -4px -4px;
}

/* ---- brand header (glass card) ---- */
.sidebar-brand {
    display: flex;
    align-items: center;
    gap: 0.7rem;
    padding: 0.9rem 0.9rem;
    margin: 0.2rem 0.1rem 1rem 0.1rem;
    background: rgba(255, 255, 255, 0.14);
    border: 1px solid rgba(255, 255, 255, 0.28);
    border-radius: 16px;
    backdrop-filter: blur(6px);
    box-shadow: 0 6px 16px rgba(0, 0, 0, 0.12);
}
.sidebar-brand-icon-wrap {
    position: relative;
    width: 2.6rem;
    height: 2.6rem;
    min-width: 2.6rem;
}
.sidebar-brand-icon-wrap::before {
    content: "";
    position: absolute;
    inset: -5px;
    border-radius: 14px;
    background: rgba(249, 168, 37, 0.55);
    animation: sidebar-pulse 2.4s ease-in-out infinite;
}
.sidebar-brand-icon {
    position: relative;
    font-size: 1.4rem;
    background: linear-gradient(135deg, #FFFFFF 0%, #EAFBE7 100%);
    width: 2.6rem;
    height: 2.6rem;
    border-radius: 14px;
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 4px 10px rgba(0, 0, 0, 0.18);
}
@keyframes sidebar-pulse {
    0%   { transform: scale(1);   opacity: 0.7; }
    50%  { transform: scale(1.18); opacity: 0; }
    100% { transform: scale(1);   opacity: 0; }
}
.sidebar-brand-text b {
    display: block;
    font-size: 1rem;
    font-weight: 800;
    letter-spacing: 0.01em;
    line-height: 1.2;
}
.sidebar-brand-text span {
    font-size: 0.72rem;
    opacity: 0.9;
}

/* ---- module status dots ---- */
.sidebar-status {
    display: flex;
    align-items: center;
    gap: 0.35rem;
    margin: -0.4rem 0.2rem 1rem 0.2rem;
    padding: 0.4rem 0.7rem;
    background: rgba(255, 255, 255, 0.1);
    border-radius: 999px;
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.02em;
}
.sidebar-status .dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: rgba(255, 255, 255, 0.35);
    display: inline-block;
}
.sidebar-status .dot.on {
    background: var(--accent);
    box-shadow: 0 0 6px rgba(249, 168, 37, 0.9);
}

/* ---- nav links (auto page list Streamlit renders at the top) ---- */
[data-testid="stSidebarNav"] {
    padding-top: 0.2rem;
}
[data-testid="stSidebarNav"] ul {
    gap: 0.2rem;
}
[data-testid="stSidebarNav"] a {
    border-radius: 10px !important;
    margin: 0.12rem 0.3rem !important;
    padding: 0.55rem 0.75rem !important;
    transition: all 0.18s ease;
    font-weight: 600;
    letter-spacing: 0.01em;
}
[data-testid="stSidebarNav"] a:hover {
    background-color: rgba(255, 255, 255, 0.18) !important;
    transform: translateX(3px);
}
[data-testid="stSidebarNav"] a[aria-current="page"] {
    background: linear-gradient(90deg, rgba(255,255,255,0.22) 0%, rgba(255,255,255,0.1) 100%) !important;
    border-left: 4px solid var(--accent);
    box-shadow: 0 3px 10px rgba(0, 0, 0, 0.15);
    font-weight: 800;
}

/* ---- footer ---- */
.sidebar-footer {
    margin-top: 1.4rem;
    padding-top: 0.8rem;
    border-top: 1px solid rgba(255, 255, 255, 0.25);
    font-size: 0.75rem;
    text-align: center;
    opacity: 0.9;
}
.sidebar-footer .heart {
    display: inline-block;
    animation: heartbeat 1.4s ease-in-out infinite;
}
@keyframes heartbeat {
    0%, 100% { transform: scale(1); }
    50% { transform: scale(1.25); }
}
</style>
"""

_BRAND_HTML = """
<div class="sidebar-brand">
    <div class="sidebar-brand-icon-wrap">
        <div class="sidebar-brand-icon">🌱</div>
    </div>
    <div class="sidebar-brand-text">
        <b>Smart Crop AI</b>
        <span>Farmer Decision Support</span>
    </div>
</div>
<div class="sidebar-status">
    <span class="dot on"></span>
    <span class="dot"></span>
    <span class="dot"></span>
    <span class="dot"></span>
    &nbsp;1 of 4 modules live
</div>
"""

_FOOTER_HTML = """
<div class="sidebar-footer">Made with <span class="heart">💚</span> for Farmers</div>
"""


def apply_sidebar_theme():
    """Inject the shared sidebar CSS plus a brand header/footer.

    Call once per page, right after st.set_page_config(...).
    """
    st.markdown(_SIDEBAR_CSS, unsafe_allow_html=True)
    st.sidebar.markdown(_BRAND_HTML, unsafe_allow_html=True)
    st.sidebar.markdown(_FOOTER_HTML, unsafe_allow_html=True)