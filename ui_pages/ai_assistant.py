"""Page E: AI Assistant."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from ai.diagnostics import auto_diagnose, parse_nl_command
from ai.suggestions import generate_dictionary, suggest_visualizations
from utils.dataframe import log_transformation
from utils.state import save_snapshot


# ── Operation appliers (shared between auto-diagnose and NL command) ───────────

def _apply_remove_duplicates(df, params, prefix='AI'):
    save_snapshot()
    keep = params.get('keep', 'first')
    st.session_state.df_working = df.drop_duplicates(keep=keep).reset_index(drop=True)
    log_transformation(f'{prefix}: Remove duplicates', params, ['all'])
    st.success('Applied!')
    st.rerun()


def _apply_fill_missing(df, col, params, prefix='AI'):
    save_snapshot()
    method = params.get('method', 'median')
    if method == 'median':
        val = df[col].median()
    elif method == 'mean':
        val = df[col].mean()
    elif method in ('ffill', 'bfill'):
        st.session_state.df_working[col] = getattr(df[col], method)()
        log_transformation(f'{prefix}: {method} fill', {'column': col}, [col])
        st.success('Applied!')
        st.rerun()
        return
    else:
        val = df[col].mode().iloc[0] if not df[col].mode().empty else 'Unknown'
    st.session_state.df_working[col] = df[col].fillna(val)
    log_transformation(f'{prefix}: Fill missing ({method})', {'column': col, 'value': str(val)}, [col])
    st.success('Applied!')
    st.rerun()


def _apply_drop_column(df, col, prefix='AI'):
    save_snapshot()
    st.session_state.df_working = df.drop(columns=[col])
    log_transformation(f'{prefix}: Drop column', {'column': col}, [col])
    st.success('Applied!')
    st.rerun()


def _apply_standardize(df, col, case='lower', prefix='AI'):
    save_snapshot()
    cleaned = df[col].astype(str).str.strip()
    cleaned = getattr(cleaned.str, case)()
    cleaned[df[col].isna()] = np.nan
    st.session_state.df_working[col] = cleaned
    log_transformation(f'{prefix}: Standardize case', {'column': col, 'case': case}, [col])
    st.success('Applied!')
    st.rerun()


def _apply_winsorize(df, col, params, prefix='AI'):
    save_snapshot()
    st.session_state.df_working[col] = df[col].clip(lower=params['lower'], upper=params['upper'])
    log_transformation(f'{prefix}: Winsorize', {'column': col, **params}, [col])
    st.success('Applied!')
    st.rerun()


def _apply_clean_numeric(df, col, prefix='AI'):
    save_snapshot()
    cleaned = df[col].astype(str).str.replace(r'[\$€£,\s]', '', regex=True)
    st.session_state.df_working[col] = pd.to_numeric(cleaned, errors='coerce')
    log_transformation(f'{prefix}: Clean dirty numeric', {'column': col}, [col])
    st.success('Applied!')
    st.rerun()


def _apply_convert_datetime(df, col, prefix='AI'):
    save_snapshot()
    st.session_state.df_working[col] = pd.to_datetime(df[col], errors='coerce')
    log_transformation(f'{prefix}: Convert to datetime', {'column': col}, [col])
    st.success('Applied!')
    st.rerun()


def _apply_convert_numeric(df, col, prefix='AI'):
    save_snapshot()
    st.session_state.df_working[col] = pd.to_numeric(df[col], errors='coerce')
    log_transformation(f'{prefix}: Convert to numeric', {'column': col}, [col])
    st.success('Applied!')
    st.rerun()


def _apply_scale(df, col, method, prefix='AI'):
    save_snapshot()
    if method == 'minmax':
        mn, mx = df[col].min(), df[col].max()
        st.session_state.df_working[col] = (df[col] - mn) / (mx - mn) if mx != mn else 0
    else:
        m, s = df[col].mean(), df[col].std()
        st.session_state.df_working[col] = (df[col] - m) / s if s != 0 else 0
    log_transformation(f'{prefix}: Scale ({method})', {'column': col}, [col])
    st.success('Applied!')
    st.rerun()


def _apply_drop_rows(df, cols, prefix='AI'):
    save_snapshot()
    st.session_state.df_working = df.dropna(subset=cols).reset_index(drop=True)
    log_transformation(f'{prefix}: Drop rows with nulls', {'columns': cols}, cols)
    st.success('Applied!')
    st.rerun()


# ── Auto-diagnose feature ──────────────────────────────────────────────────────

_OP_EMOJI = {
    'Duplicates': '🔁', 'Missing Values': '❓',
    'Categorical Cleaning': '🏷️', 'Outliers': '📈', 'Type Conversion': '🔄',
}


def _render_auto_diagnose(df):
    st.subheader('Auto-Diagnose & Fix')
    st.markdown('The AI scans your entire dataset and identifies all issues that need fixing, ranked by priority.')

    if st.button('🔍 Run Full Diagnosis', type='primary', key='ai_diag_btn'):
        with st.spinner('Analyzing your dataset...'):
            suggestions = auto_diagnose(df)
        if suggestions:
            st.success(f'Found **{len(suggestions)}** issues to address:')
            st.session_state['ai_diag_suggestions'] = suggestions
        else:
            st.success('Your dataset looks clean! No issues detected.')

    suggestions = st.session_state.get('ai_diag_suggestions', [])
    for i, s in enumerate(suggestions):
        emoji = _OP_EMOJI.get(s['category'], '🔧')
        with st.expander(f"{emoji} #{s['priority']} — {s['category']}: {s['issue']}", expanded=(i < 3)):
            st.write(f"**Suggested action:** {s['action']}")
            st.write(f"**Impact:** {s['impact']}")
            _render_diagnose_apply_button(df, s, i)


def _render_diagnose_apply_button(df, s, i):
    op = s['operation']
    col = s['column']
    if not st.button(f"✅ Apply: {s['action']}", key=f'ai_fix_{i}'):
        return

    st.session_state.pop('ai_diag_suggestions', None)

    if op == 'remove_duplicates':
        _apply_remove_duplicates(df, s['params'])
    elif op == 'fill_missing':
        _apply_fill_missing(df, col, s['params'])
    elif op == 'drop_column':
        _apply_drop_column(df, col)
    elif op == 'standardize_case':
        _apply_standardize(df, col)
    elif op == 'winsorize':
        _apply_winsorize(df, col, s['params'])
    elif op == 'clean_numeric':
        _apply_clean_numeric(df, col)
    elif op == 'convert_datetime':
        _apply_convert_datetime(df, col)


# ── Natural language command feature ──────────────────────────────────────────

def _render_nl_command(df):
    st.subheader('Natural Language Cleaning')
    st.markdown('Describe what you want to do in plain English. The assistant parses your command and suggests operations.')

    user_cmd = st.text_area(
        'Your command:',
        placeholder='e.g., Fill missing values in salary with median, standardize is_returned to lowercase, and remove duplicates',
        height=100, key='ai_nl_cmd',
    )

    if st.button('🤖 Parse Command', type='primary', key='ai_nl_btn') and user_cmd.strip():
        operations = parse_nl_command(df, user_cmd)
        if operations:
            n_real = sum(1 for o in operations if o['operation'] != 'info')
            st.success(f'Parsed **{n_real}** operations from your command:')
            st.session_state['ai_nl_ops'] = operations
        else:
            st.warning("Could not parse any operations. Try being more specific (e.g., 'fill missing values in salary with median').")

    for i, op in enumerate(st.session_state.get('ai_nl_ops', [])):
        if op['operation'] == 'info':
            st.info(op['description'])
            continue
        with st.expander(f"Step {i + 1}: {op['description']}", expanded=True):
            st.write(f"**Operation:** `{op['operation']}` | **Column:** `{op['column']}`")
            _render_nl_apply_button(df, op, i)


def _render_nl_apply_button(df, op, i):
    col = op['column']
    if not st.button('✅ Apply', key=f'ai_nl_apply_{i}'):
        return

    operation = op['operation']
    if operation == 'fill_missing' and col in df.columns:
        _apply_fill_missing(df, col, op['params'], prefix='AI-NL')
    elif operation == 'drop_rows':
        cols = col if isinstance(col, list) else [col]
        _apply_drop_rows(df, cols, prefix='AI-NL')
    elif operation == 'remove_duplicates':
        _apply_remove_duplicates(df, {'keep': 'first'}, prefix='AI-NL')
    elif operation == 'standardize_case' and col in df.columns:
        _apply_standardize(df, col, op['params'].get('case', 'lower'), prefix='AI-NL')
    elif operation == 'winsorize' and col in df.columns:
        _apply_winsorize(df, col, op['params'], prefix='AI-NL')
    elif operation == 'scale' and col in df.columns:
        _apply_scale(df, col, op['params'].get('method', 'minmax'), prefix='AI-NL')
    elif operation == 'convert_datetime' and col in df.columns:
        _apply_convert_datetime(df, col, prefix='AI-NL')
    elif operation == 'convert_numeric' and col in df.columns:
        _apply_convert_numeric(df, col, prefix='AI-NL')


# ── Smart chart suggestions feature ───────────────────────────────────────────

def _render_chart_suggestions(df):
    st.subheader('Smart Chart Suggestions')
    st.markdown('The AI analyzes your columns, types, and correlations to recommend the most insightful visualizations.')

    if st.button('📊 Get Suggestions', type='primary', key='ai_chart_btn'):
        st.session_state['ai_chart_suggestions'] = suggest_visualizations(df)

    for i, s in enumerate(st.session_state.get('ai_chart_suggestions', [])):
        with st.expander(f"📈 {s['title']}", expanded=(i < 3)):
            st.write(f"**Chart type:** {s['type']} | **Why:** {s['reason']}")
            try:
                _render_suggestion_chart(df, s)
            except Exception as e:
                st.caption(f'(Could not render chart: {e})')


def _render_suggestion_chart(df, s):
    fig, ax = plt.subplots(figsize=(9, 4))

    if s['type'] == 'heatmap':
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if len(num_cols) >= 2:
            sns.heatmap(df[num_cols].corr(), annot=True, fmt='.2f', cmap='RdBu_r', center=0, ax=ax, square=True, linewidths=0.5)
            ax.set_title('Correlation Matrix')

    elif s['type'] == 'scatter' and s['x'] in df.columns and s['y'] in df.columns:
        if s.get('color') and s['color'] in df.columns:
            for g in df[s['color']].dropna().unique()[:8]:
                sub = df[df[s['color']] == g]
                ax.scatter(sub[s['x']], sub[s['y']], alpha=0.5, s=20, label=str(g))
            ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        else:
            ax.scatter(df[s['x']], df[s['y']], alpha=0.5, s=20, color='steelblue')
        ax.set_xlabel(s['x'])
        ax.set_ylabel(s['y'])
        ax.set_title(s['title'])

    elif s['type'] == 'histogram' and s['x'] in df.columns:
        ax.hist(df[s['x']].dropna(), bins=30, color='steelblue', edgecolor='white')
        ax.set_xlabel(s['x'])
        ax.set_ylabel('Frequency')
        ax.set_title(s['title'])

    elif s['type'] == 'bar' and s['x'] in df.columns and s['y'] in df.columns:
        grouped = df.groupby(s['x'])[s['y']].agg(s.get('agg', 'mean')).sort_values(ascending=False).head(15)
        grouped.plot(kind='bar', ax=ax, color='steelblue')
        ax.set_ylabel(f"{s.get('agg', 'mean')}({s['y']})")
        ax.set_title(s['title'])
        plt.xticks(rotation=45, ha='right')

    elif s['type'] == 'box' and s['x'] in df.columns and s['y'] in df.columns:
        groups = df[s['x']].dropna().unique()[:10]
        data = [df[df[s['x']] == g][s['y']].dropna() for g in groups]
        ax.boxplot(data, labels=[str(g)[:12] for g in groups])
        ax.set_ylabel(s['y'])
        ax.set_title(s['title'])
        plt.xticks(rotation=45, ha='right')

    elif s['type'] == 'line' and s['x'] in df.columns and s['y'] in df.columns:
        grouped = df.groupby(s['x'])[s['y']].agg(s.get('agg', 'mean')).reset_index().sort_values(s['x'])
        ax.plot(grouped[s['x']], grouped[s['y']], marker='o', markersize=3, color='steelblue')
        ax.set_xlabel(s['x'])
        ax.set_ylabel(f"{s.get('agg', 'mean')}({s['y']})")
        ax.set_title(s['title'])
        plt.xticks(rotation=45, ha='right')

    plt.tight_layout()
    st.pyplot(fig)
    plt.close()


# ── Data dictionary feature ────────────────────────────────────────────────────

def _render_data_dictionary(df):
    st.subheader('Data Dictionary')
    st.markdown('Auto-generates a data dictionary by analyzing column names, types, and patterns.')

    if st.button('📖 Generate Dictionary', type='primary', key='ai_dict_btn'):
        dictionary = generate_dictionary(df)
        dict_df = pd.DataFrame(dictionary)
        dict_df.columns = ['Column', 'Current Type', 'Inferred Type', 'Meaning', 'Quality Issues']
        st.dataframe(dict_df, use_container_width=True, hide_index=True)
        st.download_button(
            '📥 Download Data Dictionary (JSON)',
            json.dumps(dictionary, indent=2, default=str),
            file_name='data_dictionary.json', mime='application/json', key='ai_dict_dl',
        )


# ── Page entry point ───────────────────────────────────────────────────────────

_FEATURES = {
    '🔍 Auto-Diagnose & Fix': _render_auto_diagnose,
    '💬 Natural Language Command': _render_nl_command,
    '📊 Smart Chart Suggestions': _render_chart_suggestions,
    '📖 Data Dictionary Generator': _render_data_dictionary,
}


def render():
    st.title('🤖 AI Assistant')
    st.caption('Smart data analysis powered by built-in heuristics — no API key needed.')

    if st.session_state.df_working is None:
        st.warning('⚠️ Please upload a dataset first on the **Upload & Overview** page.')
        st.stop()

    df = st.session_state.df_working
    ai_feature = st.selectbox('Choose an AI feature:', list(_FEATURES.keys()), key='ai_feature_select')
    st.markdown('---')
    _FEATURES[ai_feature](df)
