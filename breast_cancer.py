import streamlit as st
import pandas as pd
import numpy as np

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

@st.cache_data
def load_data():
    df = pd.read_csv("breast-cancer.csv")
    return df

df = load_data()
if "id" in df.columns:
    df.drop(columns=["id"], inplace=True)

label_encoder = LabelEncoder()
df["diagnosis"] = label_encoder.fit_transform(df["diagnosis"])

X = df.drop(columns=["diagnosis"])
y = df["diagnosis"]

x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)

knn = KNeighborsClassifier(n_neighbors=5, metric="euclidean")
knn.fit(x_train_scaled, y_train)

st.title("Breast Cancer Diagnosis Prediction")

st.markdown("""
Enter the feature values below to predict whether the tumor is benign or malignant.
""")

def user_input_features():
    data = {}
    for col in X.columns:
        min_val = float(X[col].min())
        max_val = float(X[col].max())
        mean_val = float(X[col].mean())
        data[col] = st.number_input(
            label=f"{col} [{min_val:.2f} - {max_val:.2f}]",
            min_value=min_val,
            max_value=max_val,
            value=mean_val,
            format="%.5f"
        )
    features = pd.DataFrame(data, index=[0])
    return features

input_df = user_input_features()

if st.button("Predict"):
    input_scaled = scaler.transform(input_df)
    prediction = knn.predict(input_scaled)
    pred_label = label_encoder.inverse_transform(prediction)[0]

    if pred_label == "M":
        st.error("Prediction: Malignant tumor (Consult your doctor immediately!)")
    else:
        st.success("Prediction: Benign tumor (Lower risk)")

    st.write(f"Predicted Class: **{pred_label}**")

