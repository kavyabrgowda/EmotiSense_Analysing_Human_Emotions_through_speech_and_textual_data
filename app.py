from flask import Flask, render_template, request
from transformers import pipeline
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # force CPU

app = Flask(__name__)

# Lightweight emotion classifier (Render-safe)
classifier = pipeline(
    "text-classification",
    model="j-hartmann/emotion-english-distilroberta-base",
    top_k=5,
    device=-1
)

@app.route("/")
def home():
    return render_template("home.html")

@app.route("/text", methods=["GET", "POST"])
def text_input():
    prediction = None
    if request.method == "POST":
        user_input = request.form["user_input"]
        results = classifier(user_input)
        prediction = sorted(
    [(r["label"].title(), round(r["score"] * 100, 2)) for r in results[0]],
    key=lambda x: x[1],
    reverse=True
)

    return render_template("text.html", prediction=prediction)

@app.route("/voice", methods=["GET", "POST"])
def voice_input():
    prediction = None
    audio_text = ""

    if request.method == "POST" and "audio_data" in request.form:
        audio_text = request.form["audio_data"]
        results = classifier(audio_text)
        prediction = sorted(
    [(r["label"].title(), round(r["score"] * 100, 2)) for r in results[0]],
    key=lambda x: x[1],
    reverse=True
)


    return render_template("voice.html", prediction=prediction, audio_text=audio_text)

if __name__ == "__main__":
    # Use PORT provided by host (Render/Heroku). Default to 5000 locally.
    port = int(os.environ.get("PORT", 5000))
    # Never run debug=True in production
    app.run(host="0.0.0.0", port=port, debug=False)
