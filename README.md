# 🛍️ Flipkart Review Sentiment Analysis

A machine learning web app that analyzes Flipkart product reviews and predicts sentiment (Positive/Negative) with a 1–5 star rating.

---

## 🗂️ Project Structure

```
flipkart-sentiment-analysis/
│
├── app.py                  # Flask backend
├── train_model.py          # Model training script
├── sentiment_model.pkl     # Trained model (generated)
├── tfidf_vectorizer.pkl    # TF-IDF vectorizer (generated)
├── templates/
│   └── index.html          # Frontend page
└── flipkart_data.csv       # Dataset (not included)
```

---

## ⚙️ Setup

### 1. Install Dependencies

```bash
pip install flask scikit-learn nltk joblib pandas
```

### 2. Download NLTK Stopwords

```python
import nltk
nltk.download('stopwords')
```

### 3. Train the Model

Update the dataset path in `train_model.py`, then run:

```bash
python train_model.py
```

This generates `sentiment_model.pkl` and `tfidf_vectorizer.pkl`.

---

## 🚀 Usage

```bash
python app.py
```

Open your browser at `http://127.0.0.1:5000`, enter a product review, and get instant sentiment and star rating.

---

## 📊 How It Works

1. Review text is lowercased and stopwords are removed
2. TF-IDF vectorizer (7000 features, bigrams) converts text to numbers
3. Logistic Regression predicts the probability of positive sentiment
4. Probability is mapped to a sentiment label and star rating (1–5)
