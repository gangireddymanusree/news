from pathlib import Path
import joblib
from flask import Flask, render_template, request, jsonify

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "fake_news_model.pkl"

app = Flask(__name__)

def load_model():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return None

model_bundle = load_model()

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/verify")
def verify_page():
    return render_template("verify.html")

@app.route("/how-it-works")
def how_page():
    return render_template("how-it-works.html")

@app.route("/about")
def about_page():
    return render_template("about.html")

@app.route("/resources")
def resources_page():
    return render_template("resources.html")

@app.post("/api/verify")
def verify_news():
    global model_bundle
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()

    if len(text) < 40:
        return jsonify({
            "error": "Please enter at least 40 characters so the model has enough context."
        }), 400

    if model_bundle is None:
        model_bundle = load_model()

    if model_bundle is None:
        return jsonify({
            "error": "The AI model has not been trained yet. Add your labelled news dataset to dataset/news.csv and run: python train_model.py"
        }), 503

    pipeline = model_bundle["pipeline"]
    labels = model_bundle["labels"]
    prediction = str(pipeline.predict([text])[0])

    confidence = None
    if hasattr(pipeline, "predict_proba"):
        probabilities = pipeline.predict_proba([text])[0]
        confidence = round(float(max(probabilities)) * 100, 1)

    normalized = prediction.strip().lower()
    if normalized in {"fake", "false", "1", "fake news"}:
        result = "Likely Fake"
        category = "fake"
    else:
        result = "Likely Real"
        category = "real"

    return jsonify({
        "prediction": result,
        "category": category,
        "confidence": confidence,
        "disclaimer": "This is a machine-learning prediction, not proof. Verify important claims with reliable independent sources."
    })

if __name__ == "__main__":
    app.run(debug=True)
