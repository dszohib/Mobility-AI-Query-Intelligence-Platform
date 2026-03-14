import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

from src.load_data import load_mobility_dataset
from src.preprocess import preprocess

st.set_page_config(
    page_title="Mobility AI Query Intelligence",
    layout="wide"
)

st.title("Mobility AI Query Intelligence Platform")

st.write("""
Analytics platform for analyzing mobility assistant queries
and predicting user intent using machine learning.
""")

# load data
df = preprocess(load_mobility_dataset())

# dataset overview
st.subheader("Dataset Overview")

st.write(df.head())

# intent distribution
st.subheader("Intent Distribution")

fig = px.histogram(
    df,
    x="intent_family",
    title="Mobility Intent Distribution"
)

st.plotly_chart(fig, use_container_width=True)

# scenario distribution
st.subheader("Task Scenario Distribution")

fig2 = px.histogram(
    df,
    x="task_scenario",
    title="Mobility Task Scenario"
)

st.plotly_chart(fig2, use_container_width=True)

# load ML model
model = joblib.load("intent_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

st.subheader("Test Mobility Query")

query = st.text_input("Enter a mobility query")

if query:

    vec = vectorizer.transform([query])

    pred = model.predict(vec)[0]

    st.success(f"Predicted Intent: {pred}")