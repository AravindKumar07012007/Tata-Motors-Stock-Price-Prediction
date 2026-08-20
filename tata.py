# ============================================================
# TATA MOTORS STOCK PRICE PREDICTION
# Using Random Forest Regression
# ============================================================

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# 1. DOWNLOAD STOCK DATA
# ============================================================

ticker = "TMCV.NS"

print("Downloading Tata Motors stock data...")

data = yf.download(
    ticker,
    start="2015-01-01",
    end="2026-08-20",
    auto_adjust=False
)

print("\nData downloaded successfully!")
print(data.head())


# ============================================================
# 2. CLEAN DATA
# ============================================================

# Handle MultiIndex columns if returned by yfinance
if isinstance(data.columns, pd.MultiIndex):
    data.columns = data.columns.get_level_values(0)

data = data.reset_index()

print("\nColumns:")
print(data.columns)


# ============================================================
# 3. EXPLORATORY DATA ANALYSIS
# ============================================================

print("\nDataset Information:")
print(data.info())

print("\nStatistical Summary:")
print(data.describe())

print("\nMissing Values:")
print(data.isnull().sum())


# ============================================================
# 4. STOCK PRICE VISUALIZATION
# ============================================================

plt.figure(figsize=(14, 6))

plt.plot(
    data["Date"],
    data["Close"],
    label="Tata Motors Closing Price"
)

plt.title("Tata Motors Stock Price")
plt.xlabel("Date")
plt.ylabel("Price (₹)")
plt.legend()
plt.grid(True)

plt.show()


# ============================================================
# 5. CREATE TECHNICAL INDICATORS
# ============================================================

# Moving Average - 10 days
data["MA10"] = data["Close"].rolling(window=10).mean()

# Moving Average - 20 days
data["MA20"] = data["Close"].rolling(window=20).mean()

# Moving Average - 50 days
data["MA50"] = data["Close"].rolling(window=50).mean()

# Daily return
data["Daily_Return"] = data["Close"].pct_change()

# Price difference
data["Price_Change"] = data["Close"].diff()

# Volatility
data["Volatility"] = data["Daily_Return"].rolling(window=10).std()


# ============================================================
# 6. CREATE LAG FEATURES
# ============================================================

data["Close_Lag1"] = data["Close"].shift(1)
data["Close_Lag2"] = data["Close"].shift(2)
data["Close_Lag3"] = data["Close"].shift(3)
data["Close_Lag5"] = data["Close"].shift(5)
data["Close_Lag10"] = data["Close"].shift(10)


# ============================================================
# 7. CREATE TARGET
# ============================================================

# Tomorrow's closing price
data["Target"] = data["Close"].shift(-1)


# ============================================================
# 8. REMOVE MISSING VALUES
# ============================================================

data = data.dropna()

print("\nFinal dataset shape:")
print(data.shape)


# ============================================================
# 9. SELECT FEATURES
# ============================================================

features = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
    "MA10",
    "MA20",
    "MA50",
    "Daily_Return",
    "Price_Change",
    "Volatility",
    "Close_Lag1",
    "Close_Lag2",
    "Close_Lag3",
    "Close_Lag5",
    "Close_Lag10"
]

X = data[features]
y = data["Target"]


# ============================================================
# 10. TRAIN-TEST SPLIT
# ============================================================

# IMPORTANT:
# For time-series data, don't randomly shuffle the data.

split = int(len(data) * 0.80)

X_train = X.iloc[:split]
X_test = X.iloc[split:]

y_train = y.iloc[:split]
y_test = y.iloc[split:]

print("\nTraining samples:", len(X_train))
print("Testing samples :", len(X_test))


# ============================================================
# 11. TRAIN RANDOM FOREST MODEL
# ============================================================

model = RandomForestRegressor(
    n_estimators=200,
    max_depth=15,
    random_state=42,
    n_jobs=-1
)

print("\nTraining model...")

model.fit(X_train, y_train)

print("Model training completed!")


# ============================================================
# 12. MAKE PREDICTIONS
# ============================================================

predictions = model.predict(X_test)


# ============================================================
# 13. MODEL EVALUATION
# ============================================================

mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

r2 = r2_score(y_test, predictions)

print("\n======================================")
print("MODEL PERFORMANCE")
print("======================================")

print(f"MAE  : ₹{mae:.2f}")
print(f"RMSE : ₹{rmse:.2f}")
print(f"R²   : {r2:.4f}")


# ============================================================
# 14. ACTUAL VS PREDICTED PRICE
# ============================================================

plt.figure(figsize=(14, 6))

plt.plot(
    data["Date"].iloc[split:],
    y_test,
    label="Actual Price"
)

plt.plot(
    data["Date"].iloc[split:],
    predictions,
    label="Predicted Price"
)

plt.title("Tata Motors - Actual vs Predicted Stock Price")

plt.xlabel("Date")
plt.ylabel("Price (₹)")

plt.legend()
plt.grid(True)

plt.show()


# ============================================================
# 15. PREDICTION DATAFRAME
# ============================================================

results = pd.DataFrame({
    "Date": data["Date"].iloc[split:].values,
    "Actual": y_test.values,
    "Predicted": predictions
})

print("\nPrediction Results:")
print(results.tail(20))


# ============================================================
# 16. FEATURE IMPORTANCE
# ============================================================

importance = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance:")
print(importance)


# ============================================================
# 17. FEATURE IMPORTANCE GRAPH
# ============================================================

plt.figure(figsize=(12, 7))

plt.barh(
    importance["Feature"],
    importance["Importance"]
)

plt.xlabel("Importance")
plt.ylabel("Feature")

plt.title("Random Forest Feature Importance")

plt.gca().invert_yaxis()

plt.grid(axis="x")

plt.show()


# ============================================================
# 18. PREDICT NEXT TRADING DAY
# ============================================================

latest_data = data[features].iloc[-1:]

next_day_prediction = model.predict(latest_data)[0]

last_price = data["Close"].iloc[-1]

print("\n======================================")
print("NEXT TRADING DAY PREDICTION")
print("======================================")

print(f"Last Closing Price : ₹{last_price:.2f}")
print(f"Predicted Price    : ₹{next_day_prediction:.2f}")

change = next_day_prediction - last_price

percentage_change = (
    change / last_price
) * 100

print(f"Expected Change    : ₹{change:.2f}")
print(f"Expected Change %  : {percentage_change:.2f}%")

if next_day_prediction > last_price:
    print("Prediction: UP")
else:
    print("Prediction: DOWN")


# ============================================================
# 19. SAVE RESULTS
# ============================================================

results.to_csv(
    "tata_motors_predictions.csv",
    index=False
)

importance.to_csv(
    "tata_motors_feature_importance.csv",
    index=False
)

print("\nResults saved successfully!")
