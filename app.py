import streamlit as st
import pandas as pd
import numpy as np

from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

# ---------------------------------------
# TITLE
# ---------------------------------------
st.title("SVR Regression App")

st.write("This app demonstrates Support Vector Regression (SVR).")

# ---------------------------------------
# CREATE DATASET
# ---------------------------------------
X, y = make_regression(
    n_samples=200,
    n_features=1,
    noise=10,
    random_state=42
)

# dataframe
df = pd.DataFrame(X, columns=["Feature"])
df["Target"] = y

st.subheader("Dataset")
st.dataframe(df.head())

# ---------------------------------------
# TRAIN TEST SPLIT
# ---------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ---------------------------------------
# FEATURE SCALING
# ---------------------------------------
scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_train = scaler_X.fit_transform(X_train)
X_test = scaler_X.transform(X_test)

y_train = scaler_y.fit_transform(
    y_train.reshape(-1, 1)
).ravel()

# ---------------------------------------
# SIDEBAR PARAMETERS
# ---------------------------------------
st.sidebar.header("SVR Parameters")

kernel = st.sidebar.selectbox(
    "Kernel",
    ["rbf", "linear", "poly", "sigmoid"]
)

C_value = st.sidebar.slider(
    "C Value",
    min_value=0.1,
    max_value=500.0,
    value=100.0
)

gamma_value = st.sidebar.slider(
    "Gamma",
    min_value=0.001,
    max_value=1.0,
    value=0.1
)

epsilon_value = st.sidebar.slider(
    "Epsilon",
    min_value=0.01,
    max_value=1.0,
    value=0.1
)

# ---------------------------------------
# MODEL
# ---------------------------------------
model = SVR(
    kernel=kernel,
    C=C_value,
    gamma=gamma_value,
    epsilon=epsilon_value
)

# train
model.fit(X_train, y_train)

# predict
y_pred_scaled = model.predict(X_test)

# inverse transform predictions
y_pred = scaler_y.inverse_transform(
    y_pred_scaled.reshape(-1, 1)
).ravel()

# ---------------------------------------
# EVALUATION
# ---------------------------------------
mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

st.subheader("Evaluation Metrics")

st.write("Mean Squared Error:", mse)
st.write("Mean Absolute Error:", mae)
st.write("R2 Score:", r2)

# ---------------------------------------
# USER INPUT
# ---------------------------------------
st.subheader("Make Prediction")

user_input = st.number_input("Enter Feature Value")

if st.button("Predict"):

    input_data = np.array([[user_input]])

    input_scaled = scaler_X.transform(input_data)

    prediction_scaled = model.predict(input_scaled)

    prediction = scaler_y.inverse_transform(
        prediction_scaled.reshape(-1, 1)
    )

    st.success(f"Predicted Value: {prediction[0][0]:.2f}")

# ---------------------------------------
# ACTUAL VS PREDICTED
# ---------------------------------------
results = pd.DataFrame({
    "Actual": y_test,
    "Predicted": y_pred
})

st.subheader("Actual vs Predicted")
st.dataframe(results.head(10))