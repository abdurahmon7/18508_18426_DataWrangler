# 🔧 AI-Assisted Data Wrangler & Visualizer

A comprehensive Streamlit application for interactive data cleaning, transformation, and visualization.

**Module:** Data Wrangling and Visualization (5COSC038C)

## Features

### Page A — Upload & Overview
- Upload CSV, Excel (.xlsx), and JSON files
- Automatic data profiling: shape, types, missing values, duplicates
- Summary statistics for numeric and categorical columns
- Missing values heatmap visualization

### Page B — Cleaning & Preparation Studio
- **Missing Values:** Drop rows/columns, fill with constant/statistic/forward-backward fill
- **Duplicates:** Detect and remove full-row or subset duplicates
- **Data Types:** Convert to numeric/categorical/datetime, clean dirty strings
- **Categorical Tools:** Standardize case, value mapping, rare category grouping, one-hot encoding
- **Outlier Detection:** IQR and Z-score methods with cap/remove options
- **Normalization:** Min-Max scaling and Z-score standardization
- **Column Operations:** Rename, drop, create from formula, bin numeric columns
- **Data Validation:** Numeric range checks, allowed categories, non-null constraints

### Page C — Visualization Builder
- 6 chart types: Histogram, Box Plot, Scatter Plot, Line Chart, Bar Chart, Heatmap
- Dynamic column selection with optional color/group by
- Data filtering by category and numeric range
- Top N categories for bar charts

### Page D — Export & Report
- Export cleaned dataset as CSV or Excel
- Transformation report (JSON) with steps, parameters, and timestamps
- Reproducible recipe (JSON)
- Auto-generated Python script snippet for pipeline replay

## Installation

```bash
pip install -r requirements.txt
```
or 
```bash
py -m pip install -r requirements.txt
```

## Usage

```bash
streamlit run app.py
```
or 
```bash
py -m streamlit run app.py
```

Then open `http://localhost:8501` in your browser.

## Sample Datasets

Two sample datasets are included in the `sample_data/` folder:

1. **ecommerce_sales.csv** — 1,230 rows, 14 columns (e-commerce transactions with missing values, duplicates, dirty strings, and outliers)
2. **employee_hr_data.xlsx** — 1,120 rows, 12 columns (HR data with mixed types, inconsistent categories, and outliers)

Both datasets contain:
- ≥ 1,000 rows
- ≥ 8 columns
- Mixed types (numeric + categorical + datetime)
- Missing values, duplicates, and outliers for testing

## Deployment

To deploy on Streamlit Community Cloud:
1. Push this repository to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repo
4. Set the main file to `app.py`
5. Click Deploy

## Project Structure

```
data_wrangler/
├── app.py                  # Main Streamlit application
├── requirements.txt        # Python dependencies
├── README.md               # This file
├── AI_USAGE.md             # AI usage disclosure
├── sample_data/
│   ├── ecommerce_sales.csv
│   └── employee_hr_data.xlsx
```

## Technology Stack

- **Python 3.10+**
- **Streamlit** — Web application framework
- **Pandas** — Data manipulation and analysis
- **NumPy** — Numerical computing
- **Matplotlib** — Static visualizations
- **Seaborn** — Statistical data visualization
- **OpenPyXL** — Excel file handling
