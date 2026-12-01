from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Jeju Tourism Dashboard",
    layout="wide"
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = (
    PROJECT_ROOT / "data" / "processed" / "forecasting_outputs"
    / "multi_horizon_experiment"
    / "2025_predictions_by_horizon.csv"
)

st.title("Jeju Tourism Demand Forecasting & Anomaly Detection")
st.caption("Exploratory 2025 results | 7, 14, 21 and 30 days ahead")

if not DATA_FILE.exists():
    st.error(f"Data file not found: {DATA_FILE}")
    st.stop()

df = pd.read_csv(DATA_FILE)
df["Date"] = pd.to_datetime(df["Date"])

horizons = ["1_week", "2_weeks", "3_weeks", "1_month"]

selected = st.selectbox(
    "Choose forecast horizon",
    horizons,
    format_func=lambda x: {
        "1_week": "7 days",
        "2_weeks": "14 days",
        "3_weeks": "21 days",
        "1_month": "30 days",
    }[x]
)

view = df[df["Horizon"] == selected].sort_values("Date").copy()
view["Absolute_Error"] = (
    view["Total_arrivals"] - view["Prediction"]
).abs()

mae = view["Absolute_Error"].mean()
rmse = (
    ((view["Total_arrivals"] - view["Prediction"]) ** 2).mean()
) ** 0.5

col1, col2, col3 = st.columns(3)
col1.metric("Forecast horizon", selected.replace("_", " "))
col2.metric("MAE", f"{mae:,.2f}")
col3.metric("RMSE", f"{rmse:,.2f}")

st.subheader("Actual vs Predicted Visitors")

chart_df = view.set_index("Date")[
    ["Total_arrivals", "Prediction"]
].rename(columns={
    "Total_arrivals": "Actual visitors",
    "Prediction": "Predicted visitors"
})

st.line_chart(chart_df)

st.subheader("Largest Negative Forecast Residuals")

view["Residual"] = view["Total_arrivals"] - view["Prediction"]

anomalies = view.nsmallest(10, "Residual")[
    ["Date", "Total_arrivals", "Prediction", "Residual"]
]

st.dataframe(anomalies, hide_index=True)

st.info(
    "These are exploratory anomaly candidates, "
    "not verified weather-caused tourism disruptions."
)
