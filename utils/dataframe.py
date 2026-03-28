"""DataFrame column helpers, loaders, and profiling utilities."""

import io
import datetime

import numpy as np
import pandas as pd
import streamlit as st


# ── Column type helpers ────────────────────────────────────────────────────────

def get_numeric_cols(df):
    return df.select_dtypes(include=[np.number]).columns.tolist()


def get_categorical_cols(df):
    return df.select_dtypes(include=['object', 'category']).columns.tolist()


def get_datetime_cols(df):
    return df.select_dtypes(include=['datetime64', 'datetimetz']).columns.tolist()


# ── Cached file loaders ────────────────────────────────────────────────────────

@st.cache_data
def load_csv(file_bytes):
    return pd.read_csv(io.BytesIO(file_bytes))


@st.cache_data
def load_excel(file_bytes):
    return pd.read_excel(io.BytesIO(file_bytes))


@st.cache_data
def load_json(file_bytes):
    return pd.read_json(io.BytesIO(file_bytes))


# ── Transformation logging ─────────────────────────────────────────────────────

def log_transformation(operation, parameters, affected_columns):
    """Append a step to the transformation log in session state."""
    entry = {
        'step': len(st.session_state.transformation_log) + 1,
        'operation': operation,
        'parameters': parameters,
        'affected_columns': affected_columns,
        'timestamp': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'rows_after': len(st.session_state.df_working),
        'cols_after': len(st.session_state.df_working.columns),
    }
    st.session_state.transformation_log.append(entry)


# ── Data profiling ─────────────────────────────────────────────────────────────

@st.cache_data
def compute_profile(df_bytes, shape_key):
    """Compute summary stats. shape_key busts cache when data changes."""
    df = pd.read_json(io.BytesIO(df_bytes), orient='split')
    return {
        'shape': df.shape,
        'dtypes': df.dtypes.astype(str).to_dict(),
        'missing': df.isnull().sum().to_dict(),
        'missing_pct': (df.isnull().sum() / len(df) * 100).round(2).to_dict(),
        'duplicates': int(df.duplicated().sum()),
        'numeric_summary': df.describe().to_dict() if get_numeric_cols(df) else {},
        'categorical_summary': df[get_categorical_cols(df)].describe().to_dict()
            if get_categorical_cols(df) else {},
    }
