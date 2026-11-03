# Jeju Tourism AI — Forecasting and Disruption Detection

AI & Data Analysis team project, Ewha Womans University (Fall 2026).

**Proposal:** November 11, 2026 · **Final:** December 2, 2026

## Research question
Can AI-based forecasting combined with sliding-window stream processing improve the detection of unusual tourism demand fluctuations in Jeju Island compared with traditional seasonal methods?

## Project plan
1. Validate and clean daily visitor arrivals and extreme-weather records (2019–2025).
2. Analyze seasonality and missing / suspicious observations.
3. Build previous-day and previous-week seasonal baselines.
4. Train a Random Forest forecasting model with time-safe features.
5. Detect anomalies based on forecast residuals; compare alerts with weather-event days.
6. Replay records chronologically, update sliding-window statistics, and visualize in Streamlit.

## Data source
Song & Chang (2026), *A Linked Panel Dataset of Daily Tourism Arrivals, Sectoral Spending, Local-Unit Consumption, and Extreme-Weather Indicators for Jeju Island, South Korea (2019–2025)*.
https://doi.org/10.17632/3gvsnh4d7f.1

The four original spreadsheets are stored locally in `data/raw/` (ignored by Git). Download them from the dataset source if not included in your local working copy. Do not commit raw datasets without checking redistribution terms.

## Setup
Use Python 3.10+:

```bash
python3 -m venv .venv
source .venv/bin/activate       # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.data_check
```

Expected initial data files in `data/raw/`:
- `1_Daily_Tourism_Arrivals_Jeju_2019-2025.xlsx`
- `2_Sectoral_Tourism_Spending_Jeju_2019-2025.xlsx`
- `3_Local_Unit_Tourism_Spending_Jeju_2019-2025.xlsx`
- `4_Extreme_Weather_Indicators_Jeju_2019-2025.xlsx`

The `data_check` command prints sheet names, row counts, column names, date ranges where recognizable, and missing-value counts. It does **not** change your original data.

## Collaboration
- Create a GitHub issue for each work item.
- Work in short branches (e.g. `feature/data-cleaning`).
- Open a pull request to merge work into `main`.
- Never commit `.venv/`, notebook outputs containing secrets, or raw data files without permission.

## Evaluation rules
- Chronological train/validation/test separation; no future information used in historical forecasts.
- Evaluate forecasting using MAE and RMSE, and compare with seasonal baselines.
- Do not equate forecast anomalies with verified weather-related travel disruptions without external evidence.
