# Mobility AI Query Intelligence Platform

This project analyzes **mobility assistant queries** and predicts the **user's intent** using machine learning.

The system uses the **MobilityBench dataset** to study how AI assistants understand transportation-related questions such as route planning, navigation, and travel assistance.

---

## Dataset

Dataset: **MobilityBench (HuggingFace)**

Main fields used:

- **query** – user mobility question
- **task_scenario** – type of mobility task
- **intent_family** – intent category
- **tool_list** – tools used by the assistant
- **route_ans** – expected route answer

---

## Project Structure

Mobility-AI-Query-Intelligence-Platform
│
├── src
│   ├── load_data.py
│   ├── preprocess.py
│   ├── train_model.py
│   └── evaluate.py
│
├── app.py
├── requirements.txt
└── README.md

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Train Model

```bash
python -m src.train_model
```

---

## Evaluate Model

```bash
python -m src.evaluate
```

---

## Run Dashboard

```bash
streamlit run app.py
```

---

## Features

- Mobility query analysis
- Intent classification
- Dataset analytics
- Interactive dashboard
- Real-time query prediction

---

## Technologies

- Python
- Scikit-learn
- HuggingFace Datasets
- Streamlit
- Plotly
# Mobility-AI-Query-Intelligence-Platform
