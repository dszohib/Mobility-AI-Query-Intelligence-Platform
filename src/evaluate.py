import joblib
from sklearn.metrics import accuracy_score, classification_report

from src.load_data import load_mobility_dataset
from src.preprocess import preprocess

df = preprocess(load_mobility_dataset())

X = df["query"]
y = df["intent_family"]

vectorizer = joblib.load("vectorizer.pkl")
model = joblib.load("intent_model.pkl")

X_vec = vectorizer.transform(X)

pred = model.predict(X_vec)

print("Accuracy:", accuracy_score(y, pred))

print("\nClassification Report:")
print(classification_report(y, pred))