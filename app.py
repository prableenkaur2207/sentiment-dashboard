import joblib
from flask import Flask, jsonify, render_template, request

from src.preprocess import clean_text

app = Flask(__name__)

# Tweet model (3 classes) and review model (2 classes)
MODELS = {
    "tweets": (
        joblib.load("models/vectorizer.joblib"),
        joblib.load("models/model.joblib"),
    ),
    "reviews": (
        joblib.load("models/review_vectorizer.joblib"),
        joblib.load("models/review_model.joblib"),
    ),
}


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    text = str(data.get("text", "")).strip()
    mode = data.get("mode", "tweets")

    if mode not in MODELS:
        return jsonify({"error": "Unknown mode."}), 400
    if not text:
        return jsonify({"error": "Please enter some text."}), 400

    cleaned = clean_text(text)
    if not cleaned:
        return jsonify({"error": "Not enough meaningful words to analyse."}), 400

    vectorizer, model = MODELS[mode]
    features = vectorizer.transform([cleaned])
    label = model.predict(features)[0]
    probabilities = model.predict_proba(features)[0]
    scores = {c: round(float(p) * 100, 1) for c, p in zip(model.classes_, probabilities)}

    return jsonify({"sentiment": label, "scores": scores})


if __name__ == "__main__":
    app.run(debug=True)