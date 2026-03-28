"""
AI-Assisted Data Wrangler & Visualizer
A Streamlit application for interactive data cleaning, transformation, and visualization.
Module: Data Wrangling and Visualization (5COSC038C)
"""

import warnings

import streamlit as st

warnings.filterwarnings('ignore')

st.set_page_config(
    page_title='Data Wrangler & Visualizer',
    page_icon='🔧',
    layout='wide',
    initial_sidebar_state='expanded',
)

# Local imports after page config (Streamlit requirement)
from ui_pages import ai_assistant, cleaning, export, upload, visualization  # noqa: E402
from utils.state import init_session_state  # noqa: E402

init_session_state()

# ── Sidebar navigation ─────────────────────────────────────────────────────────

st.sidebar.title('🔧 Data Wrangler')
st.sidebar.markdown('---')

_PAGES = {
    '📤 Upload & Overview': upload,
    '🧹 Cleaning & Preparation': cleaning,
    '📊 Visualization Builder': visualization,
    '💾 Export & Report': export,
    '🤖 AI Assistant': ai_assistant,
}

page = st.sidebar.radio('Navigate to:', list(_PAGES.keys()), index=0)

if st.session_state.transformation_log:
    st.sidebar.markdown('---')
    st.sidebar.metric('Transformations Applied', len(st.session_state.transformation_log))

if st.session_state.df_working is not None:
    st.sidebar.metric('Current Rows', st.session_state.df_working.shape[0])
    st.sidebar.metric('Current Columns', st.session_state.df_working.shape[1])

# ── Footer ─────────────────────────────────────────────────────────────────────

st.sidebar.markdown('---')
st.sidebar.markdown(
    """
    <div style='text-align: center; color: grey; font-size: 0.8em;'>
    Data Wrangler & Visualizer<br>
    Module: 5COSC038C<br>
    © 2025-26
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Render selected page ───────────────────────────────────────────────────────

_PAGES[page].render()
