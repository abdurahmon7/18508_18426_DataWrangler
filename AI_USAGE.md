# AI Usage Disclosure

## AI Tools Used

- **Claude (Anthropic)** — Used for code generation assistance, debugging, and structuring the application architecture.
- **Built-in Smart Assistant (in-app)** — The app includes a rule-based AI assistant that uses heuristic analysis and pattern detection (no external API or key required) for auto-diagnosis, natural language command parsing, chart suggestions, and data dictionary generation.

## What AI Was Used For

1. **Application architecture** — AI helped plan the multi-page Streamlit app structure and feature organization.
2. **Code generation** — AI assisted in writing the core data wrangling functions and Streamlit UI components.
3. **Sample dataset generation** — AI helped create realistic sample datasets with intentional data quality issues and meaningful correlations for testing.
4. **Debugging** — AI helped identify and fix issues during development.
5. **In-app smart assistant** — The app includes a built-in assistant (no API key needed) that can:
   - Auto-diagnose all data quality issues (missing values, duplicates, inconsistent casing, outliers, type mismatches)
   - Parse natural language cleaning commands into structured operations
   - Suggest insightful visualizations based on column types and correlations
   - Generate data dictionaries with inferred column meanings

## What Was Verified Manually

1. **Feature completeness** — Manually tested each cleaning operation (missing values, duplicates, type conversion, etc.) against both sample datasets to confirm correct behavior.
2. **Data integrity** — Verified that transformations produced correct results by comparing before/after data states manually.
3. **UI/UX flow** — Tested the full user workflow from upload through cleaning to export to ensure logical navigation and clear feedback.
4. **Edge cases** — Tested with empty datasets, single-column data, and datasets with all-null columns to confirm error handling works.
5. **Export accuracy** — Verified that exported CSV, Excel, transformation reports, and recipe JSON files contain accurate data.
6. **Chart rendering** — Confirmed all 6 chart types render correctly with various column combinations and filters.
7. **Session state** — Verified undo functionality and reset feature work correctly across page navigation.
8. **AI assistant outputs** — All AI-suggested operations require user confirmation before applying. Verified that AI suggestions are clearly labelled as potentially imperfect.

## What AI Was NOT Used For

- The 2-page reflection report (written entirely by the team without AI assistance, as required).
- Manual testing and quality assurance.
- Final design decisions and UI layout choices.
