"""Jeju tourism dashboard: visitor forecasts, anomaly alerts, and monthly spending baseline."""
from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Jeju Tourism Dashboard", layout="wide")

# dashboard/app.py is one level below the project root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Also support running this standalone file directly from the project root.
if not (PROJECT_ROOT / "data").is_dir() and (Path(__file__).resolve().parent / "data").is_dir():
    PROJECT_ROOT = Path(__file__).resolve().parent

DATA_ROOT = PROJECT_ROOT / "data" / "processed"
FORECAST_ROOT = DATA_ROOT / "forecasting_outputs" / "multi_horizon_experiment"
FORECAST_FILE = FORECAST_ROOT / "2025_predictions_by_horizon.csv"
ANOMALY_FILE = FORECAST_ROOT / "2025_multi_horizon_anomaly_overlap.csv"
SPENDING_FILE = DATA_ROOT / "jeju_monthly_sectoral_spending.csv"
SPENDING_TOTAL_COLUMN = "Sector_Spending_Total_100M_KRW"


@st.cache_data
def load_spending(path):
    data = pd.read_csv(path)
    data["Month"] = pd.to_datetime(data["Month"].astype(str), errors="coerce")
    return data.sort_values("Month")


st.title("Jeju Tourism Demand Forecasting & Anomaly Detection")
st.caption("Exploratory 2025 visitor forecasts and anomaly alerts | Monthly spending analysis")

spending_data_available = False
st.header("Monthly Tourism Spending")
if SPENDING_FILE.exists():
    spending = load_spending(SPENDING_FILE)
    spending_col = SPENDING_TOTAL_COLUMN
    if "Month" not in spending.columns or spending_col not in spending.columns:
        st.error(f"Monthly spending data must contain Month and {spending_col} columns.")
    else:
        spending = spending.dropna(subset=["Month"]).copy()
        spending[spending_col] = pd.to_numeric(spending[spending_col], errors="coerce")
        spending = spending.dropna(subset=[spending_col])
        spending = spending.drop_duplicates(subset="Month", keep="last").sort_values("Month")
        if spending.empty:
            st.warning("Monthly spending data is empty.")
        else:
            spending_data_available = True
            spending_columns = [
                column for column in spending.columns
                if column.endswith("(100M KRW)")
            ]
            st.caption(
                "Observed monthly spending by sector and total, in 100 million KRW (억 원)."
            )
            st.subheader("Observed Monthly Spending Trend")
            spending_figure = go.Figure(
                go.Scatter(
                    x=spending["Month"],
                    y=spending[spending_col],
                    mode="lines+markers",
                    name="Observed spending",
                    marker={"size": 6},
                )
            )
            spending_figure.update_layout(
                xaxis_title="Month",
                yaxis_title="Spending (100M KRW)",
                xaxis={"range": [spending["Month"].min(), spending["Month"].max()]},
                margin={"t": 20},
            )
            st.plotly_chart(spending_figure, use_container_width=True)
            st.dataframe(
                spending[["Month", *spending_columns]].rename(
                    columns={spending_col: "Total spending (100M KRW)"}
                ),
                hide_index=True,
                use_container_width=True,
            )

            st.subheader("Next-Month Spending Estimate")
            # Prefer the same calendar month last year; fall back to the latest observation.
            latest = spending["Month"].max().to_period("M")
            target = latest + 1
            reference = (target - 12).to_timestamp()
            previous = spending.loc[
                spending["Month"].dt.to_period("M").eq(reference.to_period("M"))
            ]
            if not previous.empty:
                estimate = float(previous[spending_col].iloc[0])
                method = f"Seasonal naive baseline using {reference:%B %Y}"
            else:
                previous = spending.loc[
                    spending["Month"].dt.to_period("M").eq(latest)
                ]
                estimate = float(previous[spending_col].iloc[-1])
                reference = previous["Month"].iloc[-1]
                method = f"Last-observation naive baseline using {reference:%B %Y}"

            st.metric(f"Estimated spending for {target}", f"{estimate:,.2f} × 100M KRW")
            st.write(f"Method: {method}.")
            st.caption(
                "This is a simple baseline estimate, not a trained or validated "
                "spending forecast. No actual spending data is available after the "
                "last observed month."
            )
            recent = spending.tail(18)
            estimate_figure = go.Figure(
                go.Scatter(
                    x=recent["Month"],
                    y=recent[spending_col],
                    mode="lines+markers",
                    name="Observed spending",
                    marker={"size": 6},
                )
            )
            estimate_figure.add_trace(
                go.Scatter(
                    x=[target.to_timestamp()],
                    y=[estimate],
                    mode="markers",
                    name="Next-month baseline estimate",
                    marker={"size": 13, "symbol": "star", "color": "#d62728"},
                )
            )
            estimate_figure.update_layout(
                xaxis_title="Month",
                yaxis_title="Spending (100M KRW)",
                xaxis={
                    "range": [recent["Month"].min(), target.to_timestamp()],
                },
                margin={"t": 20},
            )
            st.plotly_chart(estimate_figure, use_container_width=True)
else:
    st.warning(f"Monthly spending data not found: {SPENDING_FILE}. Run Notebook 02 first.")

if not FORECAST_FILE.exists():
    st.error(f"Forecast data not found: {FORECAST_FILE}")
    st.info("Run the project notebooks first, or check that this script is inside dashboard/app.py.")
    st.stop()

@st.cache_data
def load_forecasts(path):
    data = pd.read_csv(path, parse_dates=["Date"])
    return data

@st.cache_data
def load_anomaly_overlap(path):
    data = pd.read_csv(path, parse_dates=["Date"])
    for col in ["1_week", "2_weeks", "3_weeks", "1_month"]:
        if col in data:
            data[col] = data[col].astype(str).str.lower().eq("true")
    return data

forecast = load_forecasts(FORECAST_FILE)
options = {"1_week": "7 days", "2_weeks": "14 days", "3_weeks": "21 days", "1_month": "30 days"}
selected = st.selectbox("Choose forecast horizon", list(options), format_func=lambda h: options[h])
view = forecast.loc[forecast["Horizon"].eq(selected)].sort_values("Date").copy()
if view.empty:
    st.warning("No forecast records for this horizon.")
    st.stop()
view["Residual"] = view["Total_arrivals"] - view["Prediction"]
mae = view["Residual"].abs().mean()
rmse = (view["Residual"].pow(2).mean()) ** 0.5

c1, c2, c3 = st.columns(3)
c1.metric("Forecast horizon", options[selected])
c2.metric("MAE (visitors)", f"{mae:,.2f}")
c3.metric("RMSE (visitors)", f"{rmse:,.2f}")

st.subheader("Actual vs Predicted Visitors")
forecast_figure = go.Figure()
forecast_figure.add_trace(
    go.Scatter(
        x=view["Date"], y=view["Total_arrivals"], mode="lines", name="Actual visitors"
    )
)
forecast_figure.add_trace(
    go.Scatter(
        x=view["Date"], y=view["Prediction"], mode="lines", name="Predicted visitors"
    )
)
forecast_figure.update_layout(
    xaxis_title="Date",
    yaxis_title="Visitors",
    xaxis={"range": [view["Date"].min(), view["Date"].max()]},
    margin={"t": 20},
)
st.plotly_chart(forecast_figure, use_container_width=True)

st.subheader("Potential Low-Arrival Anomalies")
st.caption("Flags are imported from Notebook 09. They indicate unusually low arrivals relative to forecasts, not confirmed weather-caused events.")
if ANOMALY_FILE.exists():
    overlap = load_anomaly_overlap(ANOMALY_FILE)
    merged = view.merge(overlap, on="Date", how="left")
    merged["Number_of_Horizons"] = pd.to_numeric(merged["Number_of_Horizons"], errors="coerce").fillna(0).astype(int)
    merged["Flagged_in_selected_horizon"] = merged[selected].fillna(False).astype(bool)
    flagged = merged.loc[merged["Flagged_in_selected_horizon"]].copy()
    any_flagged = overlap.loc[pd.to_numeric(overlap["Number_of_Horizons"], errors="coerce").fillna(0).gt(0)]
    all_flagged = overlap.loc[pd.to_numeric(overlap["Number_of_Horizons"], errors="coerce").fillna(0).eq(4)]
    a, b, c = st.columns(3)
    a.metric("Flagged in selected horizon", len(flagged))
    b.metric("Flagged in any horizon", len(any_flagged))
    c.metric("Flagged in all four", len(all_flagged))

    # Make the selected horizon's flagged low-arrival dates visible on the chart.
    alert_figure = go.Figure()
    alert_figure.add_trace(
        go.Scatter(
            x=merged["Date"],
            y=merged["Total_arrivals"],
            mode="lines",
            name="Actual visitors",
        )
    )
    alert_figure.add_trace(
        go.Scatter(
            x=merged["Date"],
            y=merged["Prediction"],
            mode="lines",
            name="Predicted visitors",
        )
    )
    alert_figure.add_trace(
        go.Scatter(
            x=flagged["Date"],
            y=flagged["Total_arrivals"],
            mode="markers",
            name="Flagged low arrivals",
            marker={"size": 12, "symbol": "x", "color": "#d62728"},
        )
    )
    alert_figure.update_layout(
        xaxis_title="Date",
        yaxis_title="Visitors",
        xaxis={"range": [merged["Date"].min(), merged["Date"].max()]},
        margin={"t": 20},
    )
    st.plotly_chart(alert_figure, use_container_width=True)
    st.dataframe(
        flagged[["Date", "Total_arrivals", "Prediction", "Residual", "Number_of_Horizons"]]
        .sort_values("Residual").rename(columns={
            "Total_arrivals": "Actual visitors", "Prediction": "Predicted visitors",
            "Number_of_Horizons": "Horizons flagging date"
        }),
        hide_index=True, use_container_width=True
    )
else:
    st.warning("Notebook 09 anomaly flags are not available. Run Notebook 09 to generate the overlap CSV.")
    st.dataframe(view.nsmallest(10, "Residual")[["Date", "Total_arrivals", "Prediction", "Residual"]],
                 hide_index=True, use_container_width=True)

st.info("These are exploratory anomaly candidates, not verified weather-caused tourism disruptions.")

st.divider()
st.header("Estimated Spending Impact")
st.caption(
    "Scenario-based estimate using the selected horizon's complete monthly visitor "
    "predictions and historical spending-per-arrival proxy."
)
if not spending_data_available or "Total_arrivals" not in spending.columns:
    st.warning(
        "Spending impact is unavailable because the monthly spending file is "
        "missing usable total spending or Total_arrivals data."
    )
else:
    spending["Total_arrivals"] = pd.to_numeric(
        spending["Total_arrivals"], errors="coerce"
    )
    spending["Spending_per_arrival_proxy"] = (
        spending[spending_col] / spending["Total_arrivals"].where(
            spending["Total_arrivals"].gt(0)
        )
    )
    monthly_predictions = view.copy()
    monthly_predictions["Month"] = monthly_predictions["Date"].dt.to_period("M")
    monthly_coverage = monthly_predictions.groupby("Month").agg(
        forecast_days=("Date", "nunique"),
    )
    expected_days = pd.Series(
        {month: month.days_in_month for month in monthly_coverage.index}
    )
    complete_months = monthly_coverage.index[
        monthly_coverage["forecast_days"].eq(expected_days)
    ]

    reference_periods = set(spending["Month"].dt.to_period("M").dropna())
    impact_months = [
        month for month in complete_months
        if month - 12 in reference_periods
        and spending.loc[
            spending["Month"].dt.to_period("M").eq(month - 12),
            "Spending_per_arrival_proxy",
        ].notna().any()
    ]
    if not impact_months:
        st.info(
            "No complete forecast month has a corresponding same-calendar-month "
            "historical spending-per-arrival observation, so no impact scenario "
            "can be calculated from the available data."
        )
    else:
        month_labels = {str(month): month for month in impact_months}
        selected_month_label = st.selectbox(
            "Forecast month for spending impact",
            list(month_labels),
            key="spending_impact_month",
        )
        impact_month = month_labels[selected_month_label]
        historical_month = impact_month - 12
        historical_rows = spending.loc[
            spending["Month"].dt.to_period("M").eq(historical_month)
        ]
        spending_per_arrival = float(
            historical_rows["Spending_per_arrival_proxy"].dropna().iloc[-1]
        )
        forecast_month = monthly_predictions.loc[
            monthly_predictions["Month"].eq(impact_month)
        ]
        baseline_visitors = float(forecast_month["Prediction"].sum())
        arrival_decrease = st.slider(
            "Potential decrease in predicted arrivals",
            min_value=0,
            max_value=50,
            value=10,
            step=1,
            format="%d%%",
            key="spending_impact_decrease",
        )
        baseline_spending = baseline_visitors * spending_per_arrival
        adjusted_spending = baseline_spending * (1 - arrival_decrease / 100)
        potential_loss = baseline_spending - adjusted_spending

        st.caption(
            f"Method: sum of {len(forecast_month)} daily {options[selected]} predictions "
            f"for {impact_month}, multiplied by the observed aggregate spending-per-arrival "
            f"proxy from {historical_month} ({spending_per_arrival:,.6f} × 100M KRW "
            "per arrival). The proxy assumes spending per arrival remains constant; "
            "it is not individual visitor spending."
        )
        st.caption(
            "Only complete calendar months present in the daily forecast are offered; "
            "daily forecasts are summed for those months and are not extrapolated."
        )
        base, adjusted, loss = st.columns(3)
        base.metric("Baseline spending", f"{baseline_spending:,.2f} × 100M KRW")
        adjusted.metric("Adjusted spending", f"{adjusted_spending:,.2f} × 100M KRW")
        loss.metric("Potential spending loss", f"{potential_loss:,.2f} × 100M KRW")
        st.info(
            "This is a scenario-based estimate—not a validated economic forecast. "
            "It applies a user-selected arrivals decrease to the forecast-based "
            "spending estimate while holding the historical spending-per-arrival "
            "proxy constant."
        )
