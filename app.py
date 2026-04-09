"""
Email Spam Detection — Step 2: Deploy (Flask API)
==================================================
Run this file to start the web server.
The browser UI (index.html) sends emails here and gets predictions back.
 
How to run:
    pip install flask
    python app.py
Then open: http://localhost:5000
"""
 
from flask import Flask, request, jsonify, send_from_directory
import pickle
import re
import string
import os
 
app = Flask(__name__)
 
# ── LOAD SAVED MODEL & VECTORIZER ─────────────────────────────────────────────
# These were saved at the end of Step 1 (spam_detector_step1.py)
# Make sure spam_model.pkl and tfidf_vectorizer.pkl are in the same folder!
 
with open('spam_model.pkl', 'rb') as f:
    model = pickle.load(f)
 
with open('tfidf_vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)
 
print("Model loaded successfully!")
 
 
# ── SAME PREPROCESSING AS STEP 1 ──────────────────────────────────────────────
# IMPORTANT: Must match exactly what we used during training.
# If preprocessing differs, the model sees different features → bad predictions.
 
STOPWORDS = {
    "the", "is", "in", "it", "of", "and", "a", "to", "was", "that",
    "for", "on", "are", "with", "as", "at", "be", "by", "this", "have",
    "from", "or", "an", "but", "not", "what", "all", "were", "we", "when",
    "your", "can", "said", "there", "use", "each", "which", "she", "do",
    "how", "their", "if", "will", "up", "other", "about", "out", "many"
}
 
def preprocess(text: str) -> str:
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\d+', '', text)
    tokens = text.split()
    tokens = [w for w in tokens if w not in STOPWORDS]
    return ' '.join(tokens)
 
 
# ── ROUTES ────────────────────────────────────────────────────────────────────
 
@app.route('/')
def home():
    """Serve the HTML frontend (index.html from same folder)."""
    return send_from_directory('.', 'index.html')
 
 
@app.route('/predict', methods=['POST'])
def predict():
    """
    Receive email text from the browser, return spam prediction.
 
    Expected JSON input : { "email": "Your email text here" }
    Returns JSON output : {
        "prediction": "spam" or "ham",
        "spam_prob": 0.97,
        "ham_prob": 0.03,
        "label": "SPAM" or "HAM"
    }
    """
    data = request.get_json()
 
    # Validate input
    if not data or 'email' not in data:
        return jsonify({'error': 'No email text provided'}), 400
 
    email_text = data['email'].strip()
    if not email_text:
        return jsonify({'error': 'Email text is empty'}), 400
 
    # Preprocess → vectorize → predict
    cleaned   = preprocess(email_text)
    features  = vectorizer.transform([cleaned])
    prediction = model.predict(features)[0]          # 0 = ham, 1 = spam
    proba     = model.predict_proba(features)[0]     # [ham_prob, spam_prob]
 
    result = {
        'prediction': 'spam' if prediction == 1 else 'ham',
        'label':      'SPAM'  if prediction == 1 else 'HAM',
        'spam_prob':  round(float(proba[1]) * 100, 1),   # e.g. 97.3
        'ham_prob':   round(float(proba[0]) * 100, 1),   # e.g. 2.7
        'cleaned_text': cleaned   # show what the model actually saw
    }
 
    return jsonify(result)
 
 
@app.route('/health')
def health():
    """Simple health check — useful when deploying to a server."""
    return jsonify({'status': 'ok', 'model': 'Naive Bayes Spam Detector'})
 
 
# ── START SERVER ──────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("Starting Spam Detection API...")