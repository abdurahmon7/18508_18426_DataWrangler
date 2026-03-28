"""Page C: Visualization Builder."""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import streamlit as st

from utils.dataframe import get_categorical_cols, get_datetime_cols, get_numeric_cols


# ── Filter panel ───────────────────────────────────────────────────────────────

def _apply_filters(df):
    df_viz = df.copy()
    num_cols = get_numeric_cols(df)
    cat_cols = get_categorical_cols(df)

    with st.expander('🔍 Data Filters (optional)', expanded=False):
        f_col1, f_col2 = st.columns(2)

        with f_col1:
            cat_filter_col = st.selectbox('Filter by category:', ['None'] + cat_cols, key='cat_filt')
            if cat_filter_col != 'None':
                unique_vals = df[cat_filter_col].dropna().unique().tolist()
                selected_vals = st.multiselect('Select values:', unique_vals, default=unique_vals, key='cat_filt_vals')
                df_viz = df_viz[df_viz[cat_filter_col].isin(selected_vals)]

        with f_col2:
            num_filter_col = st.selectbox('Filter by numeric range:', ['None'] + num_cols, key='num_filt')
            if num_filter_col != 'None':
                min_v = float(df[num_filter_col].min()) if df[num_filter_col].notna().any() else 0.0
                max_v = float(df[num_filter_col].max()) if df[num_filter_col].notna().any() else 100.0
                range_vals = st.slider('Range:', min_v, max_v, (min_v, max_v), key='num_filt_range')
                df_viz = df_viz[
                    (df_viz[num_filter_col] >= range_vals[0]) &
                    (df_viz[num_filter_col] <= range_vals[1])
                ]

        st.caption(f'Filtered data: **{len(df_viz)}** rows')

    return df_viz


# ── Chart renderers ────────────────────────────────────────────────────────────

def _render_histogram(df_viz, num_cols, cat_cols):
    c1, c2, c3 = st.columns(3)
    x_col = c1.selectbox('Column:', num_cols + cat_cols, key='hist_x')
    bins = c2.slider('Bins:', 5, 100, 30, key='hist_bins')
    color_col = c3.selectbox('Color by (optional):', ['None'] + cat_cols, key='hist_color')

    fig, ax = plt.subplots(figsize=(10, 5))
    if color_col != 'None':
        for g in df_viz[color_col].dropna().unique()[:10]:
            ax.hist(df_viz[df_viz[color_col] == g][x_col].dropna(), bins=bins, alpha=0.6, label=str(g))
        ax.legend()
    else:
        ax.hist(df_viz[x_col].dropna(), bins=bins, color='steelblue', edgecolor='white')
    ax.set_xlabel(x_col)
    ax.set_ylabel('Frequency')
    ax.set_title(f'Histogram of {x_col}')
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()


def _render_boxplot(df_viz, num_cols, cat_cols):
    c1, c2, c3 = st.columns(3)
    y_col = c1.selectbox('Numeric column:', num_cols, key='box_y')
    group_col = c2.selectbox('Group by (optional):', ['None'] + cat_cols, key='box_group')
    horizontal = c3.checkbox('Horizontal', key='box_h')

    fig, ax = plt.subplots(figsize=(10, 5))
    if group_col != 'None':
        groups = df_viz[group_col].dropna().unique()[:15]
        data = [df_viz[df_viz[group_col] == g][y_col].dropna() for g in groups]
        ax.boxplot(data, labels=[str(g)[:15] for g in groups], vert=not horizontal)
        if not horizontal:
            plt.xticks(rotation=45, ha='right')
    else:
        ax.boxplot(df_viz[y_col].dropna(), vert=not horizontal)
    ax.set_title(f'Box Plot of {y_col}')
    if horizontal:
        ax.set_xlabel(y_col)
    else:
        ax.set_ylabel(y_col)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()


def _render_scatter(df_viz, num_cols, cat_cols):
    c1, c2, c3 = st.columns(3)
    x_col = c1.selectbox('X axis:', num_cols, key='scatter_x')
    y_opts = [c for c in num_cols if c != x_col] or num_cols
    y_col = c2.selectbox('Y axis:', y_opts, key='scatter_y')
    color_col = c3.selectbox('Color by (optional):', ['None'] + cat_cols, key='scatter_color')

    fig, ax = plt.subplots(figsize=(10, 6))
    if color_col != 'None':
        for g in df_viz[color_col].dropna().unique()[:10]:
            sub = df_viz[df_viz[color_col] == g]
            ax.scatter(sub[x_col], sub[y_col], alpha=0.5, label=str(g), s=20)
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    else:
        ax.scatter(df_viz[x_col], df_viz[y_col], alpha=0.5, color='steelblue', s=20)
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    ax.set_title(f'{y_col} vs {x_col}')
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()


def _render_line(df_viz, num_cols, cat_cols, dt_cols):
    c1, c2, c3 = st.columns(3)
    x_col = c1.selectbox('X axis (time/order):', dt_cols + num_cols + cat_cols, key='line_x')
    y_col = c2.selectbox('Y axis:', num_cols, key='line_y')
    agg = c3.selectbox('Aggregation:', ['mean', 'sum', 'count', 'median'], key='line_agg')

    try:
        grouped = df_viz.groupby(x_col)[y_col].agg(agg).reset_index().sort_values(x_col)
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(grouped[x_col], grouped[y_col], marker='o', markersize=3, linewidth=1.5, color='steelblue')
        ax.set_xlabel(x_col)
        ax.set_ylabel(f'{agg}({y_col})')
        ax.set_title(f'Line Chart: {agg}({y_col}) by {x_col}')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
    except Exception as e:
        st.error(f'Error creating line chart: {e}')


def _render_bar(df_viz, num_cols, cat_cols, dt_cols):
    c1, c2, c3 = st.columns(3)
    x_col = c1.selectbox('Category column:', cat_cols + dt_cols, key='bar_x')
    y_col = c2.selectbox('Value column:', num_cols, key='bar_y')
    agg = c3.selectbox('Aggregation:', ['mean', 'sum', 'count', 'median'], key='bar_agg')

    top_n = st.slider('Show Top N categories:', 3, 50, 15, key='bar_topn')
    color_col = st.selectbox('Group by (optional):', ['None'] + [c for c in cat_cols if c != x_col], key='bar_color')

    try:
        fig, ax = plt.subplots(figsize=(10, 5))
        if color_col != 'None':
            grouped = df_viz.groupby([x_col, color_col])[y_col].agg(agg).reset_index()
            top_cats = df_viz[x_col].value_counts().head(top_n).index
            pivot = grouped[grouped[x_col].isin(top_cats)].pivot_table(
                index=x_col, columns=color_col, values=y_col, aggfunc='first'
            ).fillna(0)
            pivot.plot(kind='bar', ax=ax)
            ax.legend(title=color_col, bbox_to_anchor=(1.05, 1), loc='upper left')
        else:
            grouped = df_viz.groupby(x_col)[y_col].agg(agg).sort_values(ascending=False).head(top_n)
            grouped.plot(kind='bar', ax=ax, color='steelblue')

        ax.set_xlabel(x_col)
        ax.set_ylabel(f'{agg}({y_col})')
        ax.set_title(f'Bar Chart: {agg}({y_col}) by {x_col}')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
    except Exception as e:
        st.error(f'Error creating bar chart: {e}')


def _render_heatmap(df_viz, num_cols):
    if len(num_cols) < 2:
        st.info('Need at least 2 numeric columns for correlation matrix.')
        return

    selected = st.multiselect('Select columns (leave empty for all numeric):', num_cols, key='heat_cols')
    cols_to_use = selected or num_cols

    corr = df_viz[cols_to_use].corr()
    fig, ax = plt.subplots(figsize=(max(8, len(cols_to_use) * 0.8), max(6, len(cols_to_use) * 0.6)))
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdBu_r', center=0, ax=ax, square=True, linewidths=0.5)
    ax.set_title('Correlation Matrix')
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()


# ── Page entry point ───────────────────────────────────────────────────────────

_CHART_TYPES = [
    'Histogram', 'Box Plot', 'Scatter Plot',
    'Line Chart', 'Bar Chart (Grouped)', 'Heatmap / Correlation Matrix',
]

_RENDERERS = {
    'Histogram': _render_histogram,
    'Box Plot': _render_boxplot,
    'Scatter Plot': _render_scatter,
    'Line Chart': _render_line,
    'Bar Chart (Grouped)': _render_bar,
    'Heatmap / Correlation Matrix': _render_heatmap,
}


def render():
    st.title('📊 Visualization Builder')

    if st.session_state.df_working is None:
        st.warning('⚠️ Please upload a dataset first on the **Upload & Overview** page.')
        st.stop()

    df = st.session_state.df_working
    num_cols = get_numeric_cols(df)
    cat_cols = get_categorical_cols(df)
    dt_cols = get_datetime_cols(df)

    df_viz = _apply_filters(df)
    st.markdown('---')

    chart_type = st.selectbox('Select chart type:', _CHART_TYPES)
    renderer = _RENDERERS[chart_type]

    # Pass only the arguments each renderer needs
    if chart_type == 'Histogram':
        renderer(df_viz, num_cols, cat_cols)
    elif chart_type == 'Box Plot':
        renderer(df_viz, num_cols, cat_cols)
    elif chart_type == 'Scatter Plot':
        renderer(df_viz, num_cols, cat_cols)
    elif chart_type == 'Line Chart':
        renderer(df_viz, num_cols, cat_cols, dt_cols)
    elif chart_type == 'Bar Chart (Grouped)':
        renderer(df_viz, num_cols, cat_cols, dt_cols)
    elif chart_type == 'Heatmap / Correlation Matrix':
        renderer(df_viz, num_cols)
