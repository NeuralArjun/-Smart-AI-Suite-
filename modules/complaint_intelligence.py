import re
import time
import joblib
import os
from collections import Counter
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from transformers import pipeline as hf_pipeline

STOP_WORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()
MODEL_DIR = "saved_models"
os.makedirs(MODEL_DIR, exist_ok=True)

TRAINING_DATA = [
    ("The delivery arrived on time.", "positive", "delivery"), ("Package delayed 3 days.", "negative", "delivery"),
    ("Payment went smoothly.", "positive", "payment"), ("Card charged twice!", "negative", "payment"),
    ("Product quality is excellent.", "positive", "product_quality"), ("Item broke after one use.", "negative", "product_quality"),
    ("Support resolved issue quickly.", "positive", "customer_service"), ("Waited 45 mins on hold.", "negative", "customer_service"),
]

TEST_DATA = [
    ("Product arrived quickly but damaged.", "negative", "delivery"), ("Payment failed twice.", "negative", "payment"),
    ("Great customer service.", "positive", "customer_service"), ("Product works perfectly.", "positive", "product_quality"),
]

def clean_text(text):
    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def preprocess(text, remove_sw=True, do_lemmatize=True):
    text = clean_text(text)
    tokens = word_tokenize(text)
    if remove_sw: tokens = [t for t in tokens if t not in STOP_WORDS]
    if do_lemmatize: tokens = [LEMMATIZER.lemmatize(t) for t in tokens]
    return " ".join(tokens)

# --- Sentiment Models ---
class TfIdfLogRegSentiment:
    name = "TF-IDF + LogisticRegression"
    def __init__(self):
        self.path = os.path.join(MODEL_DIR, "sentiment_logreg.pkl")
        if os.path.exists(self.path): self.pipe = joblib.load(self.path)
        else: self._train()
    def _train(self):
        X = [preprocess(t) for t, _, _ in TRAINING_DATA]
        y = [s for _, s, _ in TRAINING_DATA]
        self.pipe = Pipeline([("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2))), ("clf", LogisticRegression(max_iter=1000, C=1.0))])
        self.pipe.fit(X, y); joblib.dump(self.pipe, self.path)
    def predict(self, text):
        x = preprocess(text); t0 = time.perf_counter()
        pred = self.pipe.predict([x])[0]; proba = self.pipe.predict_proba([x])[0]
        elapsed = time.perf_counter() - t0
        return {"label": pred, "confidence": {c: float(p) for c, p in zip(self.pipe.classes_, proba)}, "time_s": elapsed}

class TransformerSentiment:
    name = "RoBERTa Transformer"
    def __init__(self):
        self.pipe = hf_pipeline("sentiment-analysis", model="cardiffnlp/twitter-roberta-base-sentiment-latest", tokenizer="cardiffnlp/twitter-roberta-base-sentiment-latest", truncation=True, max_length=128)
        self.label_map = {"negative": "negative", "neutral": "neutral", "positive": "positive"}
    def predict(self, text):
        x = clean_text(text); t0 = time.perf_counter()
        out = self.pipe(x)[0]; elapsed = time.perf_counter() - t0
        label = self.label_map.get(out["label"], out["label"])
        return {"label": label, "confidence": {label: float(out["score"])}, "time_s": elapsed}

# --- Category Models ---
CATEGORY_KEYWORDS = {
    "delivery": ["deliver", "shipping", "ship", "courier", "package", "arrived"],
    "payment": ["pay", "payment", "card", "charge", "refund", "billing"],
    "product_quality": ["product", "quality", "item", "broke", "broken", "material"],
    "customer_service": ["service", "support", "agent", "hold", "email", "response"],
}

class RuleBasedCategory:
    name = "Rule-based (keywords)"
    def predict(self, text):
        t0 = time.perf_counter(); text_low = text.lower(); scores = {}
        for cat, kws in CATEGORY_KEYWORDS.items():
            scores[cat] = sum(1 for kw in kws if re.search(rf"\b{kw}\w*\b", text_low))
        best = max(scores, key=lambda c: scores[c])
        if scores[best] == 0: best = "unknown"
        return {"label": best, "confidence": {c: s/max(sum(scores.values()),1) for c, s in scores.items()}, "time_s": time.perf_counter() - t0}

class TrainedCategory:
    name = "TF-IDF + LogisticRegression (trained)"
    def __init__(self):
        self.path = os.path.join(MODEL_DIR, "category_logreg.pkl")
        if os.path.exists(self.path): self.pipe = joblib.load(self.path)
        else: self._train()
    def _train(self):
        X = [preprocess(t) for t, _, _ in TRAINING_DATA]; y = [c for _, _, c in TRAINING_DATA]
        self.pipe = Pipeline([("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2))), ("clf", LogisticRegression(max_iter=1000, C=1.0))])
        self.pipe.fit(X, y); joblib.dump(self.pipe, self.path)
    def predict(self, text):
        x = preprocess(text); t0 = time.perf_counter()
        pred = self.pipe.predict([x])[0]; proba = self.pipe.predict_proba([x])[0]
        elapsed = time.perf_counter() - t0
        return {"label": pred, "confidence": {c: float(p) for c, p in zip(self.pipe.classes_, proba)}, "time_s": elapsed}

# --- Intelligence Features ---
DEPARTMENT_MAP = {"delivery": "Logistics & Shipping", "payment": "Refund & Finance", "product_quality": "Quality Assurance", "customer_service": "Customer Support", "unknown": "General Support"}
URGENCY_KEYWORDS = ["urgent", "immediately", "asap", "emergency", "fraud", "scam", "stolen", "angry", "furious"]
ACTIONS = {("payment", "negative"): "Check refund processing status.", ("delivery", "negative"): "Track shipment, contact courier.", ("product_quality", "negative"): "Initiate quality check; offer replacement.", ("customer_service", "negative"): "Escalate to supervisor; follow up within 24 hours."}

def detect_priority(text, sentiment):
    text_low = text.lower()
    if sentiment == "negative" and any(kw in text_low for kw in URGENCY_KEYWORDS): return "HIGH"
    if sentiment == "negative": return "MEDIUM"
    return "LOW"

def extract_keywords(text, top_n=5):
    tokens = word_tokenize(text.lower())
    tokens = [t for t in tokens if t.isalpha() and t not in STOP_WORDS and len(t) > 2]
    return [w for w, _ in Counter(tokens).most_common(top_n)]

def full_analysis(text, sent_out, cat_out):
    sentiment = sent_out["label"]; category = cat_out["label"]
    return {
        "sentiment": sentiment, "category": category,
        "priority": detect_priority(text, sentiment),
        "department": DEPARTMENT_MAP.get(category, "General Support"),
        "keywords": extract_keywords(text),
        "action": ACTIONS.get((category, sentiment), "Log for review."),
        "sent_conf": max(sent_out["confidence"].values()),
        "cat_conf": max(cat_out["confidence"].values()),
    }