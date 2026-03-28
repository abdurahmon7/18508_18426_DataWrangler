"""Page D: Export & Report."""

import datetime
import io
import json

import streamlit as st


# ── Dataset export ─────────────────────────────────────────────────────────────

def _render_export(df):
    st.subheader('📦 Export Cleaned Dataset')
    col_e1, col_e2 = st.columns(2)

    with col_e1:
        st.download_button(
            '📥 Download as CSV', df.to_csv(index=False),
            file_name='cleaned_dataset.csv', mime='text/csv', type='primary',
        )

    with col_e2:
        buffer = io.BytesIO()
        df.to_excel(buffer, index=False, engine='openpyxl')
        st.download_button(
            '📥 Download as Excel', buffer.getvalue(),
            file_name='cleaned_dataset.xlsx',
            mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
        )


# ── Transformation log ─────────────────────────────────────────────────────────

def _render_log():
    import pandas as pd
    st.subheader('📝 Transformation Log')
    if st.session_state.transformation_log:
        st.dataframe(pd.DataFrame(st.session_state.transformation_log), use_container_width=True, hide_index=True)
    else:
        st.info('No transformations applied yet.')


# ── JSON transformation report ─────────────────────────────────────────────────

def _build_report(df):
    original = st.session_state.df_original
    return {
        'report_title': 'Data Wrangling Transformation Report',
        'generated_at': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'original_file': st.session_state.filename,
        'original_shape': {
            'rows': original.shape[0] if original is not None else None,
            'columns': original.shape[1] if original is not None else None,
        },
        'final_shape': {'rows': df.shape[0], 'columns': df.shape[1]},
        'total_steps': len(st.session_state.transformation_log),
        'steps': st.session_state.transformation_log,
    }


def _render_report(df):
    st.subheader('📄 Transformation Report')
    if not st.session_state.transformation_log:
        st.info('Apply some transformations first to generate a report.')
        return

    report = _build_report(df)
    report_json = json.dumps(report, indent=2, default=str)
    st.download_button(
        '📥 Download Transformation Report (JSON)', report_json,
        file_name='transformation_report.json', mime='application/json', type='primary',
    )
    st.markdown('##### Report Preview')
    st.json(report)


# ── Reproducible recipe ────────────────────────────────────────────────────────

def _render_recipe():
    st.subheader('🧪 Reproducible Recipe (JSON)')
    if not st.session_state.transformation_log:
        st.info('Apply some transformations first.')
        return

    recipe = {
        'recipe_name': f"Recipe for {st.session_state.filename}",
        'created_at': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'steps': [
            {
                'step': s['step'],
                'operation': s['operation'],
                'parameters': s['parameters'],
                'affected_columns': s['affected_columns'],
            }
            for s in st.session_state.transformation_log
        ],
    }
    recipe_json = json.dumps(recipe, indent=2, default=str)
    st.download_button(
        '📥 Download Recipe (JSON)', recipe_json,
        file_name='transformation_recipe.json', mime='application/json',
    )


# ── Python script snippet ──────────────────────────────────────────────────────

def _render_script():
    st.subheader('🐍 Python Script Snippet')
    if not st.session_state.transformation_log:
        st.info('Apply some transformations first.')
        return

    lines = [
        'import pandas as pd',
        'import numpy as np',
        '',
        '# Load data',
        "df = pd.read_csv('your_data.csv')  # adjust for your file",
        '',
        '# === Transformation Pipeline ===',
    ]

    for step in st.session_state.transformation_log:
        lines.extend(['', f"# Step {step['step']}: {step['operation']}", f"# Parameters: {step['parameters']}"])
        lines.append(_step_to_code(step))

    lines += ['', "# Save cleaned data", "df.to_csv('cleaned_dataset.csv', index=False)", "print('Pipeline complete!')"]
    script = '\n'.join(lines)
    st.code(script, language='python')
    st.download_button(
        '📥 Download Python Script', script,
        file_name='transformation_pipeline.py', mime='text/plain',
    )


def _step_to_code(step):
    op = step['operation']
    p = step['parameters']
    col = p.get('column', '')

    code_map = {
        lambda: 'Drop rows' in op:
            lambda: f"df = df.dropna(subset={p.get('columns', [])}).reset_index(drop=True)",
        lambda: 'Drop columns above' in op:
            lambda: f"df = df.drop(columns={p.get('dropped', [])})",
        lambda: 'Fill with constant' in op:
            lambda: f"df['{col}'] = df['{col}'].fillna({repr(p.get('value', ''))})",
        lambda: 'Fill with statistic' in op:
            lambda: f"df['{col}'] = df['{col}'].fillna(df['{col}'].{p.get('statistic', 'mean')}())",
        lambda: 'duplicate' in op.lower() and 'Remove' in op:
            lambda: _dup_code(p),
        lambda: 'Min-Max' in op:
            lambda: _minmax_code(p),
        lambda: 'Z-score' in op:
            lambda: _zscore_code(p),
        lambda: 'Rename' in op:
            lambda: f"df = df.rename(columns={{'{p.get('old', '')}': '{p.get('new', '')}'}})",
        lambda: op == 'Drop columns':
            lambda: f"df = df.drop(columns={p.get('columns', [])})",
        lambda: 'One-hot' in op:
            lambda: f"df = pd.get_dummies(df, columns={p.get('columns', [])}, drop_first={p.get('drop_first', True)})",
        lambda: 'Standardize' in op:
            lambda: f"df['{col}'] = df['{col}'].astype(str).str.strip().str.{p.get('case', 'lower')}()",
        lambda: 'Winsorize' in op:
            lambda: f"df['{col}'] = df['{col}'].clip(lower={p.get('lower', 0)}, upper={p.get('upper', 0)})",
        lambda: 'Convert to numeric' in op:
            lambda: f"df['{col}'] = pd.to_numeric(df['{col}'], errors='coerce')",
        lambda: 'Convert to datetime' in op:
            lambda: _datetime_code(col, p),
    }

    for condition, code_fn in code_map.items():
        try:
            if condition():
                return code_fn()
        except Exception:
            continue

    return f"# (Manual implementation needed for: {op})"


def _dup_code(p):
    keep = p.get('keep', 'first')
    subset = p.get('columns')
    if subset and subset != ['all']:
        return f"df = df.drop_duplicates(subset={subset}, keep='{keep}').reset_index(drop=True)"
    return f"df = df.drop_duplicates(keep='{keep}').reset_index(drop=True)"


def _minmax_code(p):
    lines = []
    for c in p.get('columns', []):
        lines.append(f"df['{c}'] = (df['{c}'] - df['{c}'].min()) / (df['{c}'].max() - df['{c}'].min())")
    return '\n'.join(lines)


def _zscore_code(p):
    lines = []
    for c in p.get('columns', []):
        lines.append(f"df['{c}'] = (df['{c}'] - df['{c}'].mean()) / df['{c}'].std()")
    return '\n'.join(lines)


def _datetime_code(col, p):
    fmt = p.get('format', 'auto')
    if fmt == 'auto':
        return f"df['{col}'] = pd.to_datetime(df['{col}'], errors='coerce')"
    return f"df['{col}'] = pd.to_datetime(df['{col}'], format='{fmt}', errors='coerce')"


# ── Page entry point ───────────────────────────────────────────────────────────

def render():
    st.title('💾 Export & Report')

    if st.session_state.df_working is None:
        st.warning('⚠️ Please upload a dataset first on the **Upload & Overview** page.')
        st.stop()

    df = st.session_state.df_working

    _render_export(df)
    st.markdown('---')
    _render_log()
    st.markdown('---')
    _render_report(df)
    st.markdown('---')
    _render_recipe()
    st.markdown('---')
    _render_script()
