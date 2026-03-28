"""Heuristic AI: dataset diagnostics and natural-language command parsing."""

import numpy as np
import pandas as pd


# ── Auto-diagnosis ─────────────────────────────────────────────────────────────

def auto_diagnose(df):
    """Scan the dataset and return a prioritised list of cleaning suggestions."""
    suggestions = []
    priority = 0

    priority = _check_duplicates(df, suggestions, priority)
    priority = _check_missing(df, suggestions, priority)
    priority = _check_inconsistent_categoricals(df, suggestions, priority)
    priority = _check_outliers(df, suggestions, priority)
    priority = _check_type_conversions(df, suggestions, priority)

    return suggestions


def _check_duplicates(df, suggestions, priority):
    n_dups = df.duplicated().sum()
    if n_dups > 0:
        priority += 1
        suggestions.append({
            'priority': priority, 'category': 'Duplicates',
            'issue': f'{n_dups} duplicate rows found ({n_dups / len(df) * 100:.1f}%)',
            'action': 'Remove duplicates (keep first)',
            'operation': 'remove_duplicates', 'column': 'all',
            'params': {'keep': 'first'},
            'impact': f'Will remove {n_dups} rows',
        })
    return priority


def _check_missing(df, suggestions, priority):
    for col in df.columns:
        n_miss = df[col].isnull().sum()
        if n_miss == 0:
            continue
        pct = n_miss / len(df) * 100
        priority += 1
        if pct > 50:
            suggestions.append({
                'priority': priority, 'category': 'Missing Values',
                'issue': f'Column "{col}" has {pct:.1f}% missing values',
                'action': f'Consider dropping column "{col}" (too many missing)',
                'operation': 'drop_column', 'column': col,
                'params': {}, 'impact': f'Will remove column with {n_miss} missing values',
            })
        elif df[col].dtype in ['float64', 'int64']:
            median_val = df[col].median()
            suggestions.append({
                'priority': priority, 'category': 'Missing Values',
                'issue': f'Column "{col}" has {n_miss} missing values ({pct:.1f}%)',
                'action': f'Fill with median ({median_val:.2f})',
                'operation': 'fill_missing', 'column': col,
                'params': {'method': 'median', 'value': median_val},
                'impact': f'Will fill {n_miss} null values',
            })
        else:
            mode_val = df[col].mode().iloc[0] if not df[col].mode().empty else 'Unknown'
            suggestions.append({
                'priority': priority, 'category': 'Missing Values',
                'issue': f'Column "{col}" has {n_miss} missing values ({pct:.1f}%)',
                'action': f'Fill with most frequent value ("{mode_val}")',
                'operation': 'fill_missing', 'column': col,
                'params': {'method': 'mode', 'value': mode_val},
                'impact': f'Will fill {n_miss} null values',
            })
    return priority


def _check_inconsistent_categoricals(df, suggestions, priority):
    for col in df.select_dtypes(include='object').columns:
        vals = df[col].dropna().unique()
        stripped = pd.Series(vals).str.strip().str.lower()
        if len(stripped.unique()) < len(vals):
            priority += 1
            suggestions.append({
                'priority': priority, 'category': 'Categorical Cleaning',
                'issue': (
                    f'Column "{col}" has inconsistent casing/whitespace '
                    f'({len(vals)} unique → {len(stripped.unique())} after cleanup)'
                ),
                'action': 'Standardize: trim whitespace + lowercase',
                'operation': 'standardize_case', 'column': col,
                'params': {'case': 'lower'},
                'impact': f'Will reduce unique values from {len(vals)} to ~{len(stripped.unique())}',
            })
    return priority


def _check_outliers(df, suggestions, priority):
    for col in df.select_dtypes(include=[np.number]).columns:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        if iqr <= 0:
            continue
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_outliers = ((df[col] < lower) | (df[col] > upper)).sum()
        if 0 < n_outliers / len(df) < 0.15:
            priority += 1
            suggestions.append({
                'priority': priority, 'category': 'Outliers',
                'issue': f'Column "{col}" has {n_outliers} outliers (IQR method)',
                'action': f'Cap/Winsorize to [{lower:.2f}, {upper:.2f}]',
                'operation': 'winsorize', 'column': col,
                'params': {'lower': lower, 'upper': upper},
                'impact': f'Will cap {n_outliers} extreme values',
            })
    return priority


def _check_type_conversions(df, suggestions, priority):
    for col in df.select_dtypes(include='object').columns:
        sample = df[col].dropna().head(50)
        num_pattern = sample.str.match(r'^[\s\$€£\-]?[\d,]+\.?\d*$')
        if num_pattern.sum() > len(sample) * 0.7:
            priority += 1
            suggestions.append({
                'priority': priority, 'category': 'Type Conversion',
                'issue': f'Column "{col}" looks numeric but is stored as text',
                'action': 'Clean currency/comma chars and convert to numeric',
                'operation': 'clean_numeric', 'column': col,
                'params': {}, 'impact': 'Will enable numeric operations on this column',
            })
        else:
            try:
                parsed = pd.to_datetime(sample, errors='coerce')
                if parsed.notna().sum() > len(sample) * 0.8:
                    priority += 1
                    suggestions.append({
                        'priority': priority, 'category': 'Type Conversion',
                        'issue': f'Column "{col}" looks like datetime but stored as text',
                        'action': 'Convert to datetime',
                        'operation': 'convert_datetime', 'column': col,
                        'params': {}, 'impact': 'Will enable time-series analysis',
                    })
            except Exception:
                pass
    return priority


# ── Natural language command parser ───────────────────────────────────────────

_FILL_KEYWORDS = {'fill', 'replace null', 'replace missing', 'impute',
                  'handle missing', 'fill na', 'fill null'}
_DROP_NULL_KEYWORDS = {'drop null', 'drop missing', 'remove null',
                       'remove missing', 'delete null'}
_DEDUP_KEYWORDS = {'duplicate', 'dedup', 'deduplicate', 'remove dup'}
_STANDARDIZE_KEYWORDS = {'standardize', 'standard', 'casing', 'lowercase',
                         'lower case', 'uppercase', 'trim', 'whitespace',
                         'clean text', 'normalize text'}
_OUTLIER_KEYWORDS = {'outlier', 'winsorize', 'cap', 'clip', 'extreme'}
_SCALE_KEYWORDS = {'scale', 'normalize', 'normalise', 'min-max', 'minmax',
                   'z-score', 'zscore', 'standardize num'}
_CONVERT_KEYWORDS = {'convert', 'parse', 'to numeric', 'to datetime',
                     'to date', 'to number'}


def parse_nl_command(df, command):
    """Parse a natural-language cleaning command into a list of operations."""
    cmd = command.lower()
    mentioned_cols = [col for col in df.columns if col.lower() in cmd]
    operations = []

    if any(kw in cmd for kw in _FILL_KEYWORDS):
        operations.extend(_parse_fill(df, cmd, mentioned_cols))

    if any(kw in cmd for kw in _DROP_NULL_KEYWORDS):
        target = mentioned_cols or [c for c in df.columns if df[c].isnull().sum() > 0]
        operations.append({
            'description': f'Drop rows with missing values in {target}',
            'operation': 'drop_rows', 'column': target, 'params': {},
        })

    if any(kw in cmd for kw in _DEDUP_KEYWORDS):
        operations.append({
            'description': 'Remove duplicate rows (keep first)',
            'operation': 'remove_duplicates', 'column': 'all',
            'params': {'keep': 'first'},
        })

    if any(kw in cmd for kw in _STANDARDIZE_KEYWORDS):
        operations.extend(_parse_standardize(df, cmd, mentioned_cols))

    if any(kw in cmd for kw in _OUTLIER_KEYWORDS):
        operations.extend(_parse_winsorize(df, mentioned_cols))

    if any(kw in cmd for kw in _SCALE_KEYWORDS):
        operations.extend(_parse_scale(df, cmd, mentioned_cols))

    if any(kw in cmd for kw in _CONVERT_KEYWORDS):
        operations.extend(_parse_convert(df, cmd, mentioned_cols))

    if not operations:
        operations = _fallback_to_auto_diagnose(df)

    return operations


def _parse_fill(df, cmd, mentioned_cols):
    ops = []
    target = mentioned_cols or [c for c in df.columns if df[c].isnull().sum() > 0]
    for col in target:
        if df[col].isnull().sum() == 0:
            continue
        if any(w in cmd for w in ('mean', 'average')):
            method = 'mean'
        elif any(w in cmd for w in ('median', 'middle')):
            method = 'median'
        elif any(w in cmd for w in ('mode', 'frequent', 'common')):
            method = 'mode'
        elif any(w in cmd for w in ('zero', '0')):
            method = 'constant'
        elif any(w in cmd for w in ('forward', 'ffill')):
            method = 'ffill'
        elif any(w in cmd for w in ('backward', 'bfill')):
            method = 'bfill'
        else:
            method = 'median' if df[col].dtype in ['float64', 'int64'] else 'mode'
        ops.append({
            'description': f'Fill missing values in "{col}" with {method}',
            'operation': 'fill_missing', 'column': col, 'params': {'method': method},
        })
    return ops


def _parse_standardize(df, cmd, mentioned_cols):
    case = 'upper' if any(w in cmd for w in ('upper', 'uppercase')) else \
           'title' if 'title' in cmd else 'lower'
    target = mentioned_cols or df.select_dtypes(include='object').columns.tolist()
    return [
        {
            'description': f'Standardize "{col}": trim whitespace + {case}case',
            'operation': 'standardize_case', 'column': col, 'params': {'case': case},
        }
        for col in target if df[col].dtype == 'object'
    ]


def _parse_winsorize(df, mentioned_cols):
    ops = []
    target = mentioned_cols or df.select_dtypes(include=[np.number]).columns.tolist()
    for col in target:
        if df[col].dtype not in ['float64', 'int64']:
            continue
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        if iqr > 0:
            ops.append({
                'description': f'Cap outliers in "{col}" using IQR method',
                'operation': 'winsorize', 'column': col,
                'params': {'lower': q1 - 1.5 * iqr, 'upper': q3 + 1.5 * iqr},
            })
    return ops


def _parse_scale(df, cmd, mentioned_cols):
    method = 'zscore' if any(w in cmd for w in ('z-score', 'zscore', 'z score')) else 'minmax'
    target = mentioned_cols or df.select_dtypes(include=[np.number]).columns.tolist()
    return [
        {
            'description': f'Apply {method} scaling to "{col}"',
            'operation': 'scale', 'column': col, 'params': {'method': method},
        }
        for col in target if df[col].dtype in ['float64', 'int64']
    ]


def _parse_convert(df, cmd, mentioned_cols):
    ops = []
    for col in mentioned_cols:
        if 'date' in cmd or 'time' in cmd:
            ops.append({
                'description': f'Convert "{col}" to datetime',
                'operation': 'convert_datetime', 'column': col, 'params': {},
            })
        elif 'num' in cmd:
            ops.append({
                'description': f'Convert "{col}" to numeric',
                'operation': 'convert_numeric', 'column': col, 'params': {},
            })
    return ops


def _fallback_to_auto_diagnose(df):
    ops = [
        {
            'description': s['action'],
            'operation': s['operation'], 'column': s['column'],
            'params': s.get('params', {}),
        }
        for s in auto_diagnose(df)[:5]
    ]
    if ops:
        ops.insert(0, {
            'description': (
                '⚡ Could not parse your exact command. '
                'Here are auto-detected suggestions instead:'
            ),
            'operation': 'info', 'column': '', 'params': {},
        })
    return ops
