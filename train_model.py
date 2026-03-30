import pandas as pd
import joblib
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# ---------- CLEANING ----------
def clean_text(text):
    text = re.sub(r'READ MORE', '', text)
    text = re.sub(r'[^\w\s]', '', text)
    return text.lower().strip()

# ---------- AUTO LABELING ----------
def get_rating(text):
    if any(w in text for w in ["worst", "waste", "bad", "terrible"]):
        return 1
    elif any(w in text for w in ["poor", "not good", "issue", "problem"]):
        return 2
    elif any(w in text for w in ["average", "ok", "fine", "normal"]):
        return 3
    elif any(w in text for w in ["good", "nice", "satisfied"]):
        return 4
    elif any(w in text for w in ["excellent", "awesome", "amazing", "best"]):
        return 5
    else:
        return 3  # default neutral

# ---------- LOAD DATA ----------
with open("flipkart_data.csv", encoding="utf-8") as f:
    reviews = f.readlines()

data = []
for r in reviews:
    if len(r.strip()) > 5:
        cleaned = clean_text(r)
        rating = get_rating(cleaned)
        data.append((cleaned, rating))

df = pd.DataFrame(data, columns=["review", "rating"])

# ---------- VECTORIZE ----------
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(df["review"])
y = df["rating"]

# ---------- MODEL ----------
model = LogisticRegression(max_iter=1000)
model.fit(X, y)

# ---------- SAVE ----------
joblib.dump(model, "sentiment_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")

print("Model trained & saved ✅")