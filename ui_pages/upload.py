"""Page A: Upload & Data Overview."""

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from utils.dataframe import (
    get_categorical_cols, get_numeric_cols,
    load_csv, load_excel, load_json,
)
from utils.state import reset_session


# ── File loading ───────────────────────────────────────────────────────────────

_LOADERS = {
    '.csv': load_csv,
    '.xlsx': load_excel,
    '.xls': load_excel,
    '.json': load_json,
}


def _load_uploaded_file(uploaded_file):
    file_bytes = uploaded_file.read()
    ext = '.' + uploaded_file.name.rsplit('.', 1)[-1].lower()
    loader = _LOADERS.get(ext)
    if loader is None:
        st.error('Unsupported file type.')
        return None
    return loader(file_bytes)


def _handle_upload():
    uploaded_file = st.file_uploader(
        'Choose a file',
        type=['csv', 'xlsx', 'xls', 'json'],
        help='Upload a CSV, Excel, or JSON file.',
    )
    if uploaded_file is None:
        return

    try:
        df = _load_uploaded_file(uploaded_file)
    except Exception as e:
        st.error(f'Error loading file: {e}')
        return

    if df is not None:
        st.session_state.df_original = df.copy()
        st.session_state.df_working = df.copy()
        st.session_state.filename = uploaded_file.name
        st.session_state.transformation_log = []
        st.session_state.history_stack = []
        st.success(f'✅ **{uploaded_file.name}** loaded successfully!')


# ── Overview sections ──────────────────────────────────────────────────────────

def _render_metrics(df):
    cols = st.columns(5)
    cols[0].metric('Rows', f'{df.shape[0]:,}')
    cols[1].metric('Columns', f'{df.shape[1]:,}')
    cols[2].metric('Missing Values', f'{df.isnull().sum().sum():,}')
    cols[3].metric('Duplicates', f'{df.duplicated().sum():,}')
    cols[4].metric('Memory (MB)', f'{df.memory_usage(deep=True).sum() / 1e6:.2f}')


def _render_column_info(df):
    st.markdown('#### Column Information')
    info_df = pd.DataFrame({
        'Column': df.columns,
        'Type': df.dtypes.astype(str).values,
        'Non-Null Count': df.notnull().sum().values,
        'Missing Count': df.isnull().sum().values,
        'Missing %': (df.isnull().sum() / len(df) * 100).round(2).values,
        'Unique Values': df.nunique().values,
    })
    st.dataframe(info_df, use_container_width=True, hide_index=True)


def _render_summary_tabs(df):
    tab_num, tab_cat, tab_preview = st.tabs(
        ['📈 Numeric Summary', '📋 Categorical Summary', '👁️ Data Preview']
    )
    with tab_num:
        num_cols = get_numeric_cols(df)
        if num_cols:
            st.dataframe(df[num_cols].describe().round(3), use_container_width=True)
        else:
            st.info('No numeric columns found.')

    with tab_cat:
        cat_cols = get_categorical_cols(df)
        if cat_cols:
            st.dataframe(df[cat_cols].describe(), use_container_width=True)
        else:
            st.info('No categorical columns found.')

    with tab_preview:
        n_rows = st.slider('Rows to preview', 5, min(100, len(df)), 10)
        st.dataframe(df.head(n_rows), use_container_width=True)


def _render_missing_heatmap(df):
    if df.isnull().sum().sum() == 0:
        return

    st.markdown('#### Missing Values Heatmap')
    missing_cols = df.columns[df.isnull().any()].tolist()
    if not missing_cols:
        return

    missing_data = df[missing_cols].isnull().sum().sort_values(ascending=True)
    colors = [
        '#e74c3c' if v / len(df) > 0.1
        else '#f39c12' if v / len(df) > 0.05
        else '#2ecc71'
        for v in missing_data.values
    ]

    fig, ax = plt.subplots(figsize=(10, max(3, len(missing_cols) * 0.4)))
    missing_data.plot(kind='barh', ax=ax, color=colors)
    ax.set_xlabel('Missing Count')
    ax.set_title('Missing Values by Column')
    for i, (val, pct) in enumerate(
        zip(missing_data.values, (missing_data.values / len(df) * 100).round(1))
    ):
        ax.text(val + 0.5, i, f'{val} ({pct}%)', va='center', fontsize=9)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()


# ── Page entry point ───────────────────────────────────────────────────────────

def render():
    st.title('📤 Upload & Data Overview')
    st.markdown(
        'Upload your dataset to begin wrangling. '
        'Supports **CSV**, **Excel (.xlsx)**, and **JSON** files.'
    )

    col_upload, col_info = st.columns([2, 1])
    with col_upload:
        _handle_upload()
    with col_info:
        st.markdown('##### Sample Datasets')
        st.info(
            'Check the `sample_data/` folder for demo datasets: \n'
            '- `ecommerce_sales.csv`\n'
            '- `employee_hr_data.xlsx`'
        )

    if st.session_state.df_working is not None:
        if st.button('🔄 Reset Session', type='secondary'):
            reset_session()
            st.rerun()

        df = st.session_state.df_working
        st.markdown('---')
        st.subheader('Data Overview')
        _render_metrics(df)
        _render_column_info(df)
        _render_summary_tabs(df)
        _render_missing_heatmap(df)
