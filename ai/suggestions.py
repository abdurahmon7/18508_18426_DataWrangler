"""Heuristic AI: visualization suggestions and data dictionary generation."""

import numpy as np
import pandas as pd


# ── Visualization suggestions ──────────────────────────────────────────────────

def suggest_visualizations(df):
    """Recommend the best visualizations based on column types and correlations."""
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
    dt_cols = df.select_dtypes(include=['datetime64', 'datetimetz']).columns.tolist()
    suggestions = []

    if len(num_cols) >= 3:
        suggestions.extend(_correlation_suggestions(df, num_cols, cat_cols))

    for col in num_cols[:2]:
        suggestions.append(_histogram_suggestion(df, col))

    if cat_cols and num_cols:
        suggestion = _bar_suggestion(df, cat_cols, num_cols)
        if suggestion:
            suggestions.append(suggestion)

    if cat_cols and len(num_cols) >= 2:
        suggestion = _box_suggestion(df, cat_cols, num_cols)
        if suggestion:
            suggestions.append(suggestion)

    if dt_cols and num_cols:
        suggestions.append({
            'type': 'line', 'title': f'{num_cols[0]} over time',
            'x': dt_cols[0], 'y': num_cols[0], 'color': None, 'agg': 'mean',
            'reason': f'Time series trend of {num_cols[0]} over {dt_cols[0]}.',
        })

    return suggestions


def _correlation_suggestions(df, num_cols, cat_cols):
    corr = df[num_cols].corr()
    strong_pairs = sorted(
        [
            (num_cols[i], num_cols[j], corr.iloc[i, j])
            for i in range(len(num_cols))
            for j in range(i + 1, len(num_cols))
            if abs(corr.iloc[i, j]) > 0.3
        ],
        key=lambda x: abs(x[2]), reverse=True,
    )

    summary = ', '.join(
        f'{a} vs {b} (r={c:.2f})' for a, b, c in strong_pairs[:3]
    ) if strong_pairs else 'Explore relationships between variables.'

    suggestions = [{
        'type': 'heatmap', 'title': 'Correlation Matrix',
        'x': None, 'y': None, 'color': None, 'agg': None,
        'reason': f'Dataset has {len(num_cols)} numeric columns. {summary}',
    }]

    for a, b, r in strong_pairs[:2]:
        direction = 'positive' if r > 0 else 'negative'
        suggestions.append({
            'type': 'scatter', 'title': f'{a} vs {b}',
            'x': a, 'y': b,
            'color': cat_cols[0] if cat_cols else None,
            'agg': None,
            'reason': (
                f'These columns have a {direction} correlation (r={r:.2f}). '
                'Scatter plot reveals the pattern and outliers.'
            ),
        })

    return suggestions


def _histogram_suggestion(df, col):
    q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    iqr = q3 - q1
    n_out = ((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum()
    note = f'Has {n_out} outliers worth investigating.' if n_out > 0 else 'Appears normally distributed.'
    return {
        'type': 'histogram', 'title': f'Distribution of {col}',
        'x': col, 'y': None, 'color': None, 'agg': None,
        'reason': f'Shows the spread of {col}. {note}',
    }


def _bar_suggestion(df, cat_cols, num_cols):
    for cat in cat_cols:
        if 2 <= df[cat].nunique() <= 15:
            return {
                'type': 'bar', 'title': f'Average {num_cols[0]} by {cat}',
                'x': cat, 'y': num_cols[0], 'color': None, 'agg': 'mean',
                'reason': f'Compare average {num_cols[0]} across {df[cat].nunique()} categories in {cat}.',
            }
    return None


def _box_suggestion(df, cat_cols, num_cols):
    for cat in cat_cols:
        if 2 <= df[cat].nunique() <= 10:
            return {
                'type': 'box', 'title': f'{num_cols[1]} by {cat}',
                'x': cat, 'y': num_cols[1], 'color': None, 'agg': None,
                'reason': f'Shows distribution and outliers of {num_cols[1]} across {cat} groups.',
            }
    return None


# ── Data dictionary ────────────────────────────────────────────────────────────

def generate_dictionary(df):
    """Auto-generate a data dictionary by analysing column names and content."""
    return [_describe_column(df, col) for col in df.columns]


def _describe_column(df, col):
    n_miss = df[col].isnull().sum()
    n_unique = df[col].nunique()
    name_lower = col.lower().replace('_', ' ')

    entry = {
        'column': col,
        'dtype': str(df[col].dtype),
        'inferred_type': _infer_type(df, col, name_lower, n_unique),
        'meaning': _infer_meaning(df, col, name_lower, n_unique),
        'issues': _detect_issues(df, col, n_miss),
    }
    return entry


_TYPE_KEYWORDS = {
    'Identifier': ('id', 'key', 'code'),
    'Datetime': ('date', 'time', 'created', 'updated', 'hire'),
    'Monetary': ('price', 'cost', 'amount', 'salary', 'revenue', 'fee', 'bonus'),
    'Quantity': ('count', 'quantity', 'qty', 'num', 'number', 'total'),
    'Metric': ('pct', 'percent', 'rate', 'ratio', 'score'),
    'Text': ('name', 'title', 'label', 'description'),
    'Boolean-like': ('is ', 'has ', 'flag', 'bool', 'returned', 'remote', 'active'),
    'Categorical': ('category', 'type', 'group', 'class', 'department',
                    'region', 'city', 'level', 'method'),
}


def _infer_type(df, col, name_lower, n_unique):
    for inferred, keywords in _TYPE_KEYWORDS.items():
        if any(kw in name_lower for kw in keywords):
            return inferred
    return 'Numeric' if df[col].dtype in ['float64', 'int64'] else 'Text/Categorical'


def _infer_meaning(df, col, name_lower, n_unique):
    for inferred, keywords in _TYPE_KEYWORDS.items():
        if any(kw in name_lower for kw in keywords):
            if inferred == 'Identifier':
                return f'Unique identifier or key field ({n_unique} unique values)'
            if inferred == 'Categorical':
                return f'Category with {n_unique} distinct values'
            return {
                'Datetime': 'Date/time field',
                'Monetary': 'Monetary/financial value',
                'Quantity': 'Count or quantity field',
                'Metric': 'Percentage, rate, or score metric',
                'Text': 'Descriptive text field',
                'Boolean-like': 'Yes/No or True/False flag',
            }.get(inferred, '')
    if df[col].dtype in ['float64', 'int64']:
        return f'Numeric field (range: {df[col].min():.2f} - {df[col].max():.2f})'
    return f'Text field with {n_unique} unique values'


def _detect_issues(df, col, n_miss):
    issues = []
    if n_miss > 0:
        issues.append(f'{n_miss} missing values ({n_miss / len(df) * 100:.1f}%)')
    if df[col].dtype == 'object':
        vals = df[col].dropna()
        if len(vals.str.strip().str.lower().unique()) < len(vals.unique()):
            issues.append('Inconsistent casing/whitespace')
    if df[col].dtype in ['float64', 'int64']:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        if iqr > 0:
            n_out = ((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum()
            if n_out > 0:
                issues.append(f'{n_out} outliers detected')
    return '; '.join(issues) if issues else 'None detected'
