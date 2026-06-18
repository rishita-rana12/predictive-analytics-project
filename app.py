import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

st.title("Predictive Analytics Dashboard")

st.write("Forecast future sales using historical data")
st.markdown("---")

# Load Data
df = pd.read_csv("historical_data.csv")

# Features
X = df[["Month"]]
y = df["Sales"]

# Model
model = LinearRegression()
model.fit(X, y)

# Predictions
df["Predicted Sales"] = model.predict(X)

# Accuracy
accuracy = r2_score(y, df["Predicted Sales"])

# KPIs
col1, col2, col3, col4 = st.columns(4)

col1.metric("Records", len(df))
col2.metric("Average Sales", round(df["Sales"].mean()))
col3.metric("Model Accuracy", f"{accuracy:.2f}")

st.subheader("Historical Sales Data")

st.dataframe(df)
# Actual vs Predicted
st.subheader("Actual vs Predicted Sales")

fig = px.line(
    df,
    x="Month",
    y=["Sales", "Predicted Sales"]
)

st.plotly_chart(fig)

# Future Forecast
future_months = pd.DataFrame({
    "Month": [13, 14, 15, 16, 17]
})

future_predictions = model.predict(future_months)
future_sales = round(future_predictions[-1])

st.metric("Future Sales Forecast", future_sales)

forecast_df = pd.DataFrame({
    "Month": [13, 14, 15, 16, 17],
    "Forecasted Sales": future_predictions
})

st.subheader("Future Forecast")

st.dataframe(forecast_df)

st.success(
    "The model predicts a steady increase in future sales based on historical trends."
)

st.subheader("Business Insights")

if future_predictions[-1] > df["Sales"].iloc[-1]:
    st.success(
        "Forecast indicates continued sales growth. Businesses may consider increasing inventory and marketing efforts."
    )
else:
    st.warning(
        "Forecast indicates slowing growth. Businesses should review sales strategies."
    )