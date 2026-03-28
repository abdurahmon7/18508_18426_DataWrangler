"""Page B: Cleaning & Preparation Studio."""

import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from utils.dataframe import (
    get_categorical_cols, get_numeric_cols, log_transformation,
)
from utils.state import save_snapshot


# ── Top controls ───────────────────────────────────────────────────────────────

def _render_controls(df):
    undo_col, reset_col, info_col = st.columns([1, 1, 3])
    with undo_col:
        if st.button('↩️ Undo Last Step', disabled=not st.session_state.history_stack):
            st.session_state.df_working = st.session_state.history_stack.pop()
            if st.session_state.transformation_log:
                st.session_state.transformation_log.pop()
            st.rerun()
    with reset_col:
        if st.button('🔄 Reset All Changes'):
            st.session_state.df_working = st.session_state.df_original.copy()
            st.session_state.transformation_log = []
            st.session_state.history_stack = []
            st.rerun()
    with info_col:
        st.caption(
            f'Current shape: **{df.shape[0]}** rows × **{df.shape[1]}** columns '
            f'| Undo stack: {len(st.session_state.history_stack)} snapshots'
        )


# ── 4.1 Missing values ─────────────────────────────────────────────────────────

def _section_missing_values(df):
    with st.expander('4.1 — Missing Values (Null Handling)', expanded=False):
        missing_info = df.isnull().sum()
        missing_info = missing_info[missing_info > 0]

        if missing_info.empty:
            st.success('No missing values found in the dataset!')
            return

        st.dataframe(
            pd.DataFrame({
                'Column': missing_info.index,
                'Missing Count': missing_info.values,
                'Missing %': (missing_info.values / len(df) * 100).round(2),
            }),
            use_container_width=True, hide_index=True,
        )

        action = st.radio(
            'Choose an action:',
            ['Drop rows with missing values', 'Drop columns above threshold',
             'Fill with constant', 'Fill with statistic', 'Forward/Backward fill'],
            key='mv_action',
        )

        if action == 'Drop rows with missing values':
            _mv_drop_rows(df, missing_info)
        elif action == 'Drop columns above threshold':
            _mv_drop_cols(df)
        elif action == 'Fill with constant':
            _mv_fill_constant(df, missing_info)
        elif action == 'Fill with statistic':
            _mv_fill_statistic(df, missing_info)
        elif action == 'Forward/Backward fill':
            _mv_ffill(df, missing_info)


def _mv_drop_rows(df, missing_info):
    cols = st.multiselect(
        'Select columns to check for missing values:',
        missing_info.index.tolist(), default=missing_info.index.tolist(), key='mv_drop_cols',
    )
    if cols and st.button('Apply: Drop Rows', type='primary', key='mv_btn_drop'):
        save_snapshot()
        before = len(df)
        st.session_state.df_working = df.dropna(subset=cols).reset_index(drop=True)
        after = len(st.session_state.df_working)
        log_transformation('Drop rows with nulls', {'columns': cols}, cols)
        st.success(f'Dropped **{before - after}** rows. ({before} → {after})')
        st.rerun()


def _mv_drop_cols(df):
    threshold = st.slider('Missing % threshold', 1, 100, 50, key='mv_threshold')
    cols_to_drop = [c for c in df.columns if df[c].isnull().sum() / len(df) * 100 > threshold]
    st.write(f'Columns above {threshold}% missing: **{cols_to_drop or "None"}**')
    if cols_to_drop and st.button('Apply: Drop Columns', type='primary', key='mv_btn_dropcol'):
        save_snapshot()
        st.session_state.df_working = df.drop(columns=cols_to_drop)
        log_transformation(
            'Drop columns above missing threshold',
            {'threshold_%': threshold, 'dropped': cols_to_drop}, cols_to_drop,
        )
        st.success(f'Dropped columns: {cols_to_drop}')
        st.rerun()


def _mv_fill_constant(df, missing_info):
    col = st.selectbox('Select column:', missing_info.index.tolist(), key='mv_const_col')
    fill_val = st.text_input('Fill value:', '0', key='mv_const_val')
    if st.button('Apply: Fill Constant', type='primary', key='mv_btn_const'):
        save_snapshot()
        try:
            parsed = float(fill_val) if df[col].dtype in ['float64', 'int64'] else fill_val
            st.session_state.df_working[col] = df[col].fillna(parsed)
            log_transformation('Fill with constant', {'column': col, 'value': fill_val}, [col])
            st.success(f'Filled missing values in **{col}** with `{fill_val}`')
            st.rerun()
        except ValueError:
            st.error('Invalid fill value for this column type.')


def _mv_fill_statistic(df, missing_info):
    col = st.selectbox('Select column:', missing_info.index.tolist(), key='mv_stat_col')
    stat_opts = ['mean', 'median', 'mode'] if col in get_numeric_cols(df) else ['mode', 'most frequent']
    stat = st.selectbox('Statistic:', stat_opts, key='mv_stat_type')
    if st.button('Apply: Fill with Statistic', type='primary', key='mv_btn_stat'):
        save_snapshot()
        if stat == 'mean':
            val = df[col].mean()
        elif stat == 'median':
            val = df[col].median()
        else:
            val = df[col].mode().iloc[0] if not df[col].mode().empty else 'Unknown'
        st.session_state.df_working[col] = df[col].fillna(val)
        log_transformation('Fill with statistic', {'column': col, 'statistic': stat, 'value': str(val)}, [col])
        st.success(f'Filled **{col}** with {stat} = `{val}`')
        st.rerun()


def _mv_ffill(df, missing_info):
    col = st.selectbox('Select column:', missing_info.index.tolist(), key='mv_ffill_col')
    direction = st.selectbox('Direction:', ['Forward fill (ffill)', 'Backward fill (bfill)'], key='mv_ffill_dir')
    if st.button('Apply: Fill', type='primary', key='mv_btn_ffill'):
        save_snapshot()
        method = 'ffill' if 'Forward' in direction else 'bfill'
        st.session_state.df_working[col] = df[col].fillna(method=method)
        log_transformation(direction, {'column': col}, [col])
        st.success(f'Applied {direction} on **{col}**')
        st.rerun()


# ── 4.2 Duplicates ─────────────────────────────────────────────────────────────

def _section_duplicates(df):
    with st.expander('4.2 — Duplicates', expanded=False):
        dup_type = st.radio(
            'Duplicate detection type:',
            ['Full row duplicates', 'Duplicates by selected columns'],
            key='dup_type',
        )
        if dup_type == 'Full row duplicates':
            _dup_full_rows(df)
        else:
            _dup_by_subset(df)


def _dup_full_rows(df):
    n_dups = df.duplicated().sum()
    st.metric('Full Row Duplicates', n_dups)
    if n_dups == 0:
        st.success('No full-row duplicates found!')
        return

    with st.expander('Show duplicate rows'):
        st.dataframe(df[df.duplicated(keep=False)].sort_values(df.columns.tolist()), use_container_width=True)

    keep = st.selectbox('Keep:', ['first', 'last'], key='dup_keep_full')
    if st.button('Remove Duplicates', type='primary', key='dup_btn_full'):
        save_snapshot()
        st.session_state.df_working = df.drop_duplicates(keep=keep).reset_index(drop=True)
        log_transformation('Remove full-row duplicates', {'keep': keep, 'removed': int(n_dups)}, ['all'])
        st.success(f'Removed **{n_dups}** duplicate rows.')
        st.rerun()


def _dup_by_subset(df):
    subset_cols = st.multiselect('Select key columns for duplicate check:', df.columns.tolist(), key='dup_subset_cols')
    if not subset_cols:
        return

    n_dups = df.duplicated(subset=subset_cols).sum()
    st.metric(f'Duplicates by {subset_cols}', n_dups)
    if n_dups == 0:
        st.success('No duplicates found for selected columns!')
        return

    with st.expander('Show duplicate groups'):
        st.dataframe(df[df.duplicated(subset=subset_cols, keep=False)].sort_values(subset_cols), use_container_width=True)

    keep = st.selectbox('Keep:', ['first', 'last'], key='dup_keep_sub')
    if st.button('Remove Duplicates', type='primary', key='dup_btn_sub'):
        save_snapshot()
        st.session_state.df_working = df.drop_duplicates(subset=subset_cols, keep=keep).reset_index(drop=True)
        log_transformation('Remove duplicates by subset', {'columns': subset_cols, 'keep': keep, 'removed': int(n_dups)}, subset_cols)
        st.success(f'Removed **{n_dups}** duplicate rows.')
        st.rerun()


# ── 4.3 Data types ─────────────────────────────────────────────────────────────

def _section_data_types(df):
    with st.expander('4.3 — Data Types & Parsing', expanded=False):
        st.dataframe(
            pd.DataFrame({'Column': df.columns, 'Current Type': df.dtypes.astype(str).values}),
            use_container_width=True, hide_index=True,
        )

        convert_type = st.selectbox(
            'Conversion type:',
            ['To Numeric', 'To Categorical', 'To Datetime', 'Clean dirty numeric strings'],
            key='dt_convert_type',
        )

        if convert_type == 'To Numeric':
            _dt_to_numeric(df)
        elif convert_type == 'To Categorical':
            _dt_to_categorical(df)
        elif convert_type == 'To Datetime':
            _dt_to_datetime(df)
        elif convert_type == 'Clean dirty numeric strings':
            _dt_clean_dirty(df)


def _dt_to_numeric(df):
    col = st.selectbox('Select column:', df.columns.tolist(), key='dt_num_col')
    if st.button('Convert to Numeric', type='primary', key='dt_btn_num'):
        save_snapshot()
        st.session_state.df_working[col] = pd.to_numeric(df[col], errors='coerce')
        log_transformation('Convert to numeric', {'column': col}, [col])
        st.success(f'Converted **{col}** to numeric.')
        st.rerun()


def _dt_to_categorical(df):
    col = st.selectbox('Select column:', df.columns.tolist(), key='dt_cat_col')
    if st.button('Convert to Category', type='primary', key='dt_btn_cat'):
        save_snapshot()
        st.session_state.df_working[col] = df[col].astype('category')
        log_transformation('Convert to category', {'column': col}, [col])
        st.success(f'Converted **{col}** to categorical.')
        st.rerun()


def _dt_to_datetime(df):
    col = st.selectbox('Select column:', df.columns.tolist(), key='dt_datetime_col')
    fmt = st.text_input('Date format (leave blank for auto):', placeholder='e.g., %Y-%m-%d', key='dt_datetime_fmt')
    if st.button('Convert to Datetime', type='primary', key='dt_btn_datetime'):
        save_snapshot()
        try:
            parsed = pd.to_datetime(df[col], format=fmt.strip() or None, errors='coerce')
            st.session_state.df_working[col] = parsed
            log_transformation('Convert to datetime', {'column': col, 'format': fmt or 'auto'}, [col])
            st.success(f'Converted **{col}** to datetime.')
            st.rerun()
        except Exception as e:
            st.error(f'Error: {e}')


def _dt_clean_dirty(df):
    col = st.selectbox('Select column:', get_categorical_cols(df) + get_numeric_cols(df), key='dt_dirty_col')
    st.caption('Removes $, €, £, commas, and whitespace, then converts to numeric.')
    if st.button('Clean & Convert', type='primary', key='dt_btn_dirty'):
        save_snapshot()
        cleaned = df[col].astype(str).str.replace(r'[\$€£,\s]', '', regex=True)
        st.session_state.df_working[col] = pd.to_numeric(cleaned, errors='coerce')
        log_transformation('Clean dirty numeric', {'column': col}, [col])
        st.success(f'Cleaned and converted **{col}** to numeric.')
        st.rerun()


# ── 4.4 Categorical tools ──────────────────────────────────────────────────────

def _section_categorical(df):
    with st.expander('4.4 — Categorical Data Tools', expanded=False):
        cat_cols = get_categorical_cols(df)
        if not cat_cols:
            st.info('No categorical (object) columns found.')
            return

        cat_action = st.selectbox(
            'Select tool:',
            ['Value Standardization (trim/case)', 'Mapping / Replacement',
             'Rare Category Grouping', 'One-Hot Encoding'],
            key='cat_tool',
        )

        if cat_action == 'Value Standardization (trim/case)':
            _cat_standardize(df, cat_cols)
        elif cat_action == 'Mapping / Replacement':
            _cat_mapping(df, cat_cols)
        elif cat_action == 'Rare Category Grouping':
            _cat_rare_grouping(df, cat_cols)
        elif cat_action == 'One-Hot Encoding':
            _cat_ohe(df, cat_cols)


def _cat_standardize(df, cat_cols):
    col = st.selectbox('Select column:', cat_cols, key='cat_std_col')
    case_option = st.selectbox(
        'Case conversion:', ['lower', 'upper', 'title', 'strip whitespace only'], key='cat_std_case'
    )
    st.write('**Preview (unique values before):**', df[col].dropna().unique()[:20].tolist())
    if st.button('Apply Standardization', type='primary', key='cat_btn_std'):
        save_snapshot()
        s = df[col].astype(str).str.strip()
        if case_option == 'lower':
            s = s.str.lower()
        elif case_option == 'upper':
            s = s.str.upper()
        elif case_option == 'title':
            s = s.str.title()
        s[df[col].isna()] = np.nan
        st.session_state.df_working[col] = s
        log_transformation('Standardize categorical', {'column': col, 'case': case_option}, [col])
        st.success(f'Standardized **{col}** with {case_option}.')
        st.rerun()


def _cat_mapping(df, cat_cols):
    col = st.selectbox('Select column:', cat_cols, key='cat_map_col')
    unique_vals = df[col].dropna().unique().tolist()
    st.write(f'**Unique values ({len(unique_vals)}):**', unique_vals[:30])
    st.markdown("Enter mappings (one per line, format: `old_value -> new_value`):")
    mapping_text = st.text_area('Mappings:', placeholder='e.g.\nyes -> Yes\nno -> No', key='cat_map_text')
    set_unmatched = st.checkbox("Set unmatched values to 'Other'", key='cat_map_unmatched')

    if st.button('Apply Mapping', type='primary', key='cat_btn_map') and mapping_text.strip():
        save_snapshot()
        mapping = {
            line.split('->')[0].strip(): line.split('->')[1].strip()
            for line in mapping_text.strip().split('\n') if '->' in line
        }
        if mapping:
            new_col = df[col].replace(mapping)
            if set_unmatched:
                matched = set(mapping.keys()) | set(mapping.values())
                new_col = new_col.apply(lambda x: x if pd.isna(x) or x in matched else 'Other')
            st.session_state.df_working[col] = new_col
            log_transformation('Value mapping', {'column': col, 'mapping': mapping, 'unmatched_to_other': set_unmatched}, [col])
            st.success(f'Applied mapping on **{col}**.')
            st.rerun()


def _cat_rare_grouping(df, cat_cols):
    col = st.selectbox('Select column:', cat_cols, key='cat_rare_col')
    freq = df[col].value_counts(normalize=True) * 100
    st.dataframe(freq.reset_index().rename(columns={'index': 'Value', col: 'Frequency %'}), use_container_width=True, hide_index=True)

    threshold = st.slider('Frequency threshold (%)', 0.1, 20.0, 5.0, 0.1, key='cat_rare_thresh')
    rare_cats = freq[freq < threshold].index.tolist()
    st.write(f'Categories below {threshold}%: **{rare_cats[:20]}**')

    if rare_cats and st.button("Group Rare into 'Other'", type='primary', key='cat_btn_rare'):
        save_snapshot()
        st.session_state.df_working[col] = df[col].apply(lambda x: 'Other' if x in rare_cats else x)
        log_transformation('Rare category grouping', {'column': col, 'threshold_%': threshold, 'grouped': rare_cats}, [col])
        st.success(f"Grouped {len(rare_cats)} rare categories into 'Other'.")
        st.rerun()


def _cat_ohe(df, cat_cols):
    cols = st.multiselect('Select columns to encode:', cat_cols, key='cat_ohe_cols')
    drop_first = st.checkbox('Drop first category (avoid multicollinearity)', value=True, key='cat_ohe_drop')
    if cols and st.button('Apply One-Hot Encoding', type='primary', key='cat_btn_ohe'):
        save_snapshot()
        st.session_state.df_working = pd.get_dummies(df, columns=cols, drop_first=drop_first, dtype=int)
        log_transformation('One-hot encoding', {'columns': cols, 'drop_first': drop_first}, cols)
        st.success(f'One-hot encoded: {cols}')
        st.rerun()


# ── 4.5 Outliers ───────────────────────────────────────────────────────────────

def _section_outliers(df):
    with st.expander('4.5 — Numeric Cleaning (Outliers)', expanded=False):
        num_cols = get_numeric_cols(df)
        if not num_cols:
            st.info('No numeric columns found.')
            return

        col = st.selectbox('Select numeric column:', num_cols, key='out_col')
        method = st.selectbox('Detection method:', ['IQR (Interquartile Range)', 'Z-Score'], key='out_method')
        lower, upper = _compute_bounds(df, col, method)
        outliers = df[(df[col] < lower) | (df[col] > upper)]
        st.metric('Outliers Detected', len(outliers))

        if len(outliers) == 0:
            st.success('No outliers detected with current settings.')
            return

        with st.expander('Show outlier rows'):
            st.dataframe(outliers, use_container_width=True)

        fig, ax = plt.subplots(figsize=(8, 3))
        ax.boxplot(df[col].dropna(), vert=False)
        ax.set_xlabel(col)
        ax.set_title(f'Box Plot of {col}')
        st.pyplot(fig)
        plt.close()

        out_action = st.radio('Action:', ['Do nothing', 'Cap/Winsorize at bounds', 'Remove outlier rows'], key='out_action')
        if out_action != 'Do nothing' and st.button('Apply Outlier Action', type='primary', key='out_btn'):
            save_snapshot()
            if out_action == 'Cap/Winsorize at bounds':
                st.session_state.df_working[col] = df[col].clip(lower=lower, upper=upper)
                log_transformation('Winsorize outliers', {'column': col, 'lower': float(lower), 'upper': float(upper), 'method': method}, [col])
                st.success(f'Capped **{col}** to [{lower:.2f}, {upper:.2f}].')
            else:
                mask = (df[col] >= lower) & (df[col] <= upper) | df[col].isna()
                st.session_state.df_working = df[mask].reset_index(drop=True)
                removed = len(df) - len(st.session_state.df_working)
                log_transformation('Remove outlier rows', {'column': col, 'removed': removed, 'method': method}, [col])
                st.success(f'Removed **{removed}** outlier rows.')
            st.rerun()


def _compute_bounds(df, col, method):
    if method == 'IQR (Interquartile Range)':
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        st.write(f'**IQR:** {iqr:.4f} | **Lower bound:** {lower:.4f} | **Upper bound:** {upper:.4f}')
    else:
        mean, std = df[col].mean(), df[col].std()
        z_threshold = st.slider('Z-score threshold:', 1.0, 5.0, 3.0, 0.1, key='out_zscore')
        lower, upper = mean - z_threshold * std, mean + z_threshold * std
        st.write(f'**Mean:** {mean:.4f} | **Std:** {std:.4f} | **Bounds:** [{lower:.4f}, {upper:.4f}]')
    return lower, upper


# ── 4.6 Scaling ────────────────────────────────────────────────────────────────

def _section_scaling(df):
    with st.expander('4.6 — Normalization / Scaling', expanded=False):
        num_cols = get_numeric_cols(df)
        if not num_cols:
            st.info('No numeric columns found.')
            return

        cols = st.multiselect('Select columns to scale:', num_cols, key='scale_cols')
        scale_method = st.selectbox(
            'Scaling method:', ['Min-Max Scaling (0 to 1)', 'Z-Score Standardization'], key='scale_method'
        )

        if not cols:
            return

        st.markdown('**Before scaling:**')
        st.dataframe(df[cols].describe().round(4), use_container_width=True)

        if st.button('Apply Scaling', type='primary', key='scale_btn'):
            save_snapshot()
            if 'Min-Max' in scale_method:
                for c in cols:
                    mn, mx = df[c].min(), df[c].max()
                    st.session_state.df_working[c] = (df[c] - mn) / (mx - mn) if mx != mn else 0
                log_transformation('Min-Max scaling', {'columns': cols}, cols)
            else:
                for c in cols:
                    m, s = df[c].mean(), df[c].std()
                    st.session_state.df_working[c] = (df[c] - m) / s if s != 0 else 0
                log_transformation('Z-score standardization', {'columns': cols}, cols)
            st.success(f'Applied {scale_method} on {cols}.')
            st.rerun()


# ── 4.7 Column operations ──────────────────────────────────────────────────────

def _section_column_ops(df):
    with st.expander('4.7 — Column Operations', expanded=False):
        col_op = st.selectbox(
            'Operation:',
            ['Rename Columns', 'Drop Columns', 'Create Column (Formula)', 'Bin Numeric Column'],
            key='colop_type',
        )

        if col_op == 'Rename Columns':
            _colop_rename(df)
        elif col_op == 'Drop Columns':
            _colop_drop(df)
        elif col_op == 'Create Column (Formula)':
            _colop_formula(df)
        elif col_op == 'Bin Numeric Column':
            _colop_bin(df)


def _colop_rename(df):
    col = st.selectbox('Select column to rename:', df.columns.tolist(), key='colop_rename_col')
    new_name = st.text_input('New name:', value=col, key='colop_rename_name')
    if st.button('Rename', type='primary', key='colop_btn_rename') and new_name and new_name != col:
        save_snapshot()
        st.session_state.df_working = df.rename(columns={col: new_name})
        log_transformation('Rename column', {'old': col, 'new': new_name}, [col])
        st.success(f'Renamed **{col}** → **{new_name}**')
        st.rerun()


def _colop_drop(df):
    cols = st.multiselect('Select columns to drop:', df.columns.tolist(), key='colop_drop_cols')
    if cols and st.button('Drop Selected Columns', type='primary', key='colop_btn_drop'):
        save_snapshot()
        st.session_state.df_working = df.drop(columns=cols)
        log_transformation('Drop columns', {'columns': cols}, cols)
        st.success(f'Dropped: {cols}')
        st.rerun()


def _colop_formula(df):
    new_col_name = st.text_input('New column name:', placeholder='e.g., revenue_per_unit', key='colop_formula_name')
    formula = st.text_input(
        'Formula (use column names as variables):',
        placeholder='e.g., unit_price * quantity, or log(salary)',
        key='colop_formula_expr',
    )
    st.caption('Supported: basic math (+, -, *, /), `log()`, `sqrt()`, `abs()`, `mean()`, `median()`, `std()`')

    if new_col_name and formula and st.button('Create Column', type='primary', key='colop_btn_formula'):
        save_snapshot()
        try:
            namespace = {c: df[c] for c in df.columns}
            namespace.update({'log': np.log, 'sqrt': np.sqrt, 'abs': np.abs, 'np': np,
                               'mean': lambda x: x.mean(), 'median': lambda x: x.median(),
                               'std': lambda x: x.std()})
            # Replace mean(col), median(col), std(col) with scalar values
            formula_eval = formula
            for func in ('mean', 'median', 'std'):
                for match in re.findall(rf'{func}\((\w+)\)', formula_eval):
                    if match in df.columns:
                        val = getattr(df[match], func)()
                        formula_eval = formula_eval.replace(f'{func}({match})', str(val))
            st.session_state.df_working[new_col_name] = eval(formula_eval, {'__builtins__': {}}, namespace)
            log_transformation('Create column', {'name': new_col_name, 'formula': formula}, [new_col_name])
            st.success(f'Created column **{new_col_name}**')
            st.rerun()
        except Exception as e:
            st.error(f'Formula error: {e}')


def _colop_bin(df):
    num_cols = get_numeric_cols(df)
    if not num_cols:
        st.info('No numeric columns available.')
        return

    col = st.selectbox('Select column:', num_cols, key='colop_bin_col')
    n_bins = st.slider('Number of bins:', 2, 20, 5, key='colop_bin_n')
    bin_method = st.selectbox('Binning method:', ['Equal Width', 'Quantile (Equal Frequency)'], key='colop_bin_method')
    new_col_name = st.text_input('New column name:', value=f'{col}_binned', key='colop_bin_name')

    if st.button('Create Bins', type='primary', key='colop_btn_bin'):
        save_snapshot()
        try:
            if bin_method == 'Equal Width':
                st.session_state.df_working[new_col_name] = pd.cut(df[col], bins=n_bins, labels=False)
            else:
                st.session_state.df_working[new_col_name] = pd.qcut(df[col], q=n_bins, labels=False, duplicates='drop')
            log_transformation('Bin numeric column', {'column': col, 'bins': n_bins, 'method': bin_method, 'new_col': new_col_name}, [new_col_name])
            st.success(f'Created binned column **{new_col_name}**')
            st.rerun()
        except Exception as e:
            st.error(f'Binning error: {e}')


# ── 4.8 Validation rules ───────────────────────────────────────────────────────

def _section_validation(df):
    with st.expander('4.8 — Data Validation Rules', expanded=False):
        rule_type = st.selectbox(
            'Rule type:',
            ['Numeric Range Check', 'Allowed Categories', 'Non-Null Constraint'],
            key='val_rule_type',
        )

        if rule_type == 'Numeric Range Check':
            _val_numeric_range(df)
        elif rule_type == 'Allowed Categories':
            _val_allowed_categories(df)
        elif rule_type == 'Non-Null Constraint':
            _val_non_null(df)


def _val_numeric_range(df):
    num_cols = get_numeric_cols(df)
    if not num_cols:
        st.info('No numeric columns.')
        return

    col = st.selectbox('Select column:', num_cols, key='val_num_col')
    c1, c2 = st.columns(2)
    min_val = c1.number_input('Minimum allowed:', value=float(df[col].min()) if pd.notna(df[col].min()) else 0.0, key='val_num_min')
    max_val = c2.number_input('Maximum allowed:', value=float(df[col].max()) if pd.notna(df[col].max()) else 100.0, key='val_num_max')
    violations = df[(df[col] < min_val) | (df[col] > max_val)]
    st.metric('Violations', len(violations))
    if len(violations) > 0:
        st.dataframe(violations, use_container_width=True)
        st.download_button('📥 Export Violations', violations.to_csv(index=False), 'violations_numeric.csv', 'text/csv', key='val_dl_num')


def _val_allowed_categories(df):
    cat_cols = get_categorical_cols(df)
    if not cat_cols:
        st.info('No categorical columns.')
        return

    col = st.selectbox('Select column:', cat_cols, key='val_cat_col')
    current = df[col].dropna().unique().tolist()
    st.write('Current unique values:', current[:30])
    allowed = st.text_input('Allowed values (comma-separated):', ', '.join(str(v) for v in current[:10]), key='val_cat_allowed')
    if allowed:
        allowed_list = [v.strip() for v in allowed.split(',')]
        violations = df[~df[col].isin(allowed_list) & df[col].notna()]
        st.metric('Violations', len(violations))
        if len(violations) > 0:
            st.dataframe(violations, use_container_width=True)
            st.download_button('📥 Export Violations', violations.to_csv(index=False), 'violations_category.csv', 'text/csv', key='val_dl_cat')


def _val_non_null(df):
    cols = st.multiselect('Select columns that must not be null:', df.columns.tolist(), key='val_null_cols')
    if cols:
        violations = df[df[cols].isnull().any(axis=1)]
        st.metric('Rows with nulls in selected columns', len(violations))
        if len(violations) > 0:
            st.dataframe(violations, use_container_width=True)
            st.download_button('📥 Export Violations', violations.to_csv(index=False), 'violations_null.csv', 'text/csv', key='val_dl_null')


# ── Page entry point ───────────────────────────────────────────────────────────

def render():
    st.title('🧹 Cleaning & Preparation Studio')

    if st.session_state.df_working is None:
        st.warning('⚠️ Please upload a dataset first on the **Upload & Overview** page.')
        st.stop()

    df = st.session_state.df_working
    _render_controls(df)
    st.markdown('---')

    _section_missing_values(df)
    _section_duplicates(df)
    _section_data_types(df)
    _section_categorical(df)
    _section_outliers(df)
    _section_scaling(df)
    _section_column_ops(df)
    _section_validation(df)
