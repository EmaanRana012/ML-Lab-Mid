import streamlit as st
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression

data = load_breast_cancer()
X = data.data[:, :2]
y = data.target
model = LogisticRegression(max_iter=1000).fit(X, y)

st.title("Tumor Predictor")
radius = st.number_input("Mean radius", value=14.0)
texture = st.number_input("Mean texture", value=19.0)

if st.button("Predict"):
    result = model.predict([[radius, texture]])[0]
    st.write(data.target_names[result])
