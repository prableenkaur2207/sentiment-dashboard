import joblib
from flask import Flask, jsonify, render_template, request

from src.preprocess import clean_text

app = Flask(__name__)

# Load the trained model once when the server starts
vectorizer = joblib.load("models/vectorizer.joblib")
model = joblib.load("models/model.joblib")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    text = str(data.get("text", "")).strip()

    if not text:
        return jsonify({"error": "Please enter some text."}), 400

    cleaned = clean_text(text)
    if not cleaned:
        return jsonify({"error": "Not enough meaningful words to analyse."}), 400

    features = vectorizer.transform([cleaned])
    label = model.predict(features)[0]
    probabilities = model.predict_proba(features)[0]
    scores = {c: round(float(p) * 100, 1) for c, p in zip(model.classes_, probabilities)}

    return jsonify({"sentiment": label, "scores": scores})


if __name__ == "__main__":
    app.run(debug=True)