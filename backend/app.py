from flask import Flask, request, jsonify, render_template_string
import pickle
import os
from textblob import TextBlob
from werkzeug.utils import secure_filename
import pandas as pd
from flask_cors import CORS

app = Flask(__name__)
CORS(app)
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model", "sentiment_model.pkl")
VECTORIZER_PATH = os.path.join(os.path.dirname(__file__), "model", "vectorizer.pkl")

# Load trained ML model if exists
model, vectorizer = None, None
if os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH):
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(VECTORIZER_PATH, "rb") as f:
        vectorizer = pickle.load(f)


@app.route("/")
def home():
    return "server running fine"


@app.route("/status")
def status():
    """API status endpoint"""
    return jsonify(
        {
            "status": "running",
            "service": "sentiment-analyzer-api",
            "version": "1.0.0",
            "model_loaded": model is not None,
            "endpoints": {
                "/": "Home page with API documentation",
                "/analyze": "POST - Analyze text sentiment",
                "/status": "GET - API status information",
            },
        }
    )


@app.route("/analyze", methods=["POST"])
def analyze():
    if "text" in request.form:
        text = request.form["text"]
        return jsonify(process_text(text))

    if "file" in request.files:
        file = request.files["file"]
        filename = secure_filename(file.filename)
        ext = filename.split(".")[-1].lower()

        if ext == "txt":
            text = file.read().decode("utf-8")
            return jsonify(process_text(text))

        elif ext == "csv":
            df = pd.read_csv(file)
            results = df.iloc[:, 0].apply(process_text)
            return jsonify(list(results))

        elif ext == "json":
            df = pd.read_json(file)
            results = df.iloc[:, 0].apply(process_text)
            return jsonify(list(results))

        return jsonify({"error": "Unsupported file type"}), 400

    return jsonify({"error": "No input provided"}), 400


def process_text(text):
    # If ML model exists, use it
    if model and vectorizer:
        X = vectorizer.transform([text])
        prediction = model.predict(X)[0]
        confidence = max(model.predict_proba(X)[0])  # Get confidence score
        return {
            "text": text,
            "sentiment": str(prediction),
            "confidence": float(confidence),
            "model": "custom_ml_model",
        }

    # Fallback to TextBlob quick analysis
    analysis = TextBlob(text)
    polarity = analysis.sentiment.polarity
    sentiment = (
        "positive" if polarity > 0 else "negative" if polarity < 0 else "neutral"
    )

    return {
        "text": text,
        "sentiment": sentiment,
        "confidence": abs(polarity),
        "polarity": polarity,
        "subjectivity": analysis.sentiment.subjectivity,
        "model": "textblob_fallback",
    }


if __name__ == "__main__":
    print("🚀 Starting Sentiment Analyzer API...")
    print("📡 Visit http://127.0.0.1:5000 to see the API documentation")
    print("🔧 API endpoint: http://127.0.0.1:5000/analyze")
    app.run(debug=True, host="127.0.0.1", port=5000)
