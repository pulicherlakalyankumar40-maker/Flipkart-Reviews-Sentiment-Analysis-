from flask import Flask, request, jsonify, render_template
import joblib
import re

app = Flask(__name__)

# ---------- LOAD ----------
model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

# ---------- CLEAN ----------
def clean_text(text):
    text = re.sub(r'READ MORE', '', text)
    text = re.sub(r'[^\w\s]', '', text)
    return text.lower().strip()

# ---------- ROUTES ----------
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    review = request.form.get("review")

    cleaned = clean_text(review)
    vectorized = vectorizer.transform([cleaned])

    prediction = model.predict(vectorized)[0]

    # sentiment mapping
    if prediction >= 4:
        sentiment = "Positive"
    elif prediction == 3:
        sentiment = "Neutral"
    else:
        sentiment = "Negative"

    return jsonify({
        "sentiment": sentiment,
        "rating": f"{prediction} Stars"
    })

# ---------- RUN ----------
if __name__ == "__main__":
    app.run(debug=True)