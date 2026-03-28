"""Session state initialization and snapshot utilities."""

import streamlit as st


_DEFAULTS = {
    'df_original': None,
    'df_working': None,
    'transformation_log': [],
    'filename': None,
    'history_stack': [],
    'ai_enabled': False,
}


def init_session_state():
    """Initialize all session state keys with default values."""
    for key, value in _DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = value


def save_snapshot():
    """Save a copy of the working DataFrame for undo (max 20 snapshots)."""
    if st.session_state.df_working is not None:
        st.session_state.history_stack.append(st.session_state.df_working.copy())
        if len(st.session_state.history_stack) > 20:
            st.session_state.history_stack.pop(0)


def reset_session():
    """Clear all data and transformation history."""
    for key in ('df_original', 'df_working', 'filename'):
        st.session_state[key] = None
    for key in ('transformation_log', 'history_stack'):
        st.session_state[key] = []
