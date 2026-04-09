"""
Email Spam Detection — Step 1: Build the Model
================================================
Algorithm : Naive Bayes (MultinomialNB)
Dataset   : SMS Spam Collection (built-in via sklearn's fetch)
Concepts  : Text preprocessing, TF-IDF, train/test split, evaluation
"""
 
# ── 1. IMPORTS ────────────────────────────────────────────────────────────────
import re
import string
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix
)
import pickle  # to save the trained model for Step 2 (deploy)
 
 
# ── 2. LOAD DATA ──────────────────────────────────────────────────────────────
# Using the classic SMS Spam dataset (also works with any CSV that has
# a 'label' column with 'spam'/'ham' and a 'text' column)
 
# Option A: Download from URL
url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
df = pd.read_csv(url, sep='\t', header=None, names=['label', 'text'])
 
# Option B: Load local CSV
# df = pd.read_csv('spam.csv')
 
print("Dataset shape:", df.shape)
print("\nLabel distribution:")
print(df['label'].value_counts())
print("\nSample rows:")
print(df.head())
 
 
# ── 3. TEXT PREPROCESSING ─────────────────────────────────────────────────────
# This is the NLP basics step: we clean raw text before feeding it to the model.
 
# Common English stopwords (subset)
STOPWORDS = {
    "the", "is", "in", "it", "of", "and", "a", "to", "was", "that",
    "for", "on", "are", "with", "as", "at", "be", "by", "this", "have",
    "from", "or", "an", "but", "not", "what", "all", "were", "we", "when",
    "your", "can", "said", "there", "use", "each", "which", "she", "do",
    "how", "their", "if", "will", "up", "other", "about", "out", "many"
}
 
def preprocess(text: str) -> str:
    """
    Clean and normalize email text:
    1. Lowercase            → consistent casing ("FREE" == "free")
    2. Remove punctuation   → strip noise like !, ?, ...
    3. Remove numbers       → "£1000" is spam-signal via other words
    4. Remove stopwords     → "the cat" → "cat" (keep signal words)
    5. Strip extra spaces   → tidy output
    """
    # Step 1: Lowercase
    text = text.lower()
 
    # Step 2: Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
 
    # Step 3: Remove numbers
    text = re.sub(r'\d+', '', text)
 
    # Step 4: Remove stopwords (tokenise → filter → rejoin)
    tokens = text.split()
    tokens = [word for word in tokens if word not in STOPWORDS]
 
    # Step 5: Rejoin
    return ' '.join(tokens)
 
 
# Apply preprocessing to every message
df['clean_text'] = df['text'].apply(preprocess)
 
print("\n── Preprocessing example ──")
print("Original :", df['text'][0])
print("Cleaned  :", df['clean_text'][0])
 
 
# ── 4. ENCODE LABELS ─────────────────────────────────────────────────────────
# ML models need numbers, not strings.
# spam → 1  |  ham → 0
df['label_num'] = (df['label'] == 'spam').astype(int)
 
 
# ── 5. TRAIN / TEST SPLIT ─────────────────────────────────────────────────────
# We keep 20% of data for testing — the model NEVER sees these during training.
X = df['clean_text']
y = df['label_num']
 
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain size: {len(X_train)}  |  Test size: {len(X_test)}")
 
 
# ── 6. FEATURE EXTRACTION: TF-IDF ─────────────────────────────────────────────
# TF-IDF = Term Frequency × Inverse Document Frequency
#
# TF  : how often a word appears in THIS email (frequent = important here)
# IDF : log(total docs / docs containing word) — penalises common words
#
# Result: each email becomes a vector of numbers (one per unique word).
#   "FREE prize click now" → [0, 0.8, 0, 0.6, 0.7, ...]
#
# max_features=5000  → keep only the 5000 most common words (vocab size)
# ngram_range=(1,2)  → also capture word pairs e.g. "click here", "win prize"
 
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
X_train_tfidf = vectorizer.fit_transform(X_train)  # learn vocab + transform
X_test_tfidf  = vectorizer.transform(X_test)       # transform only (no leakage)
 
print(f"\nTF-IDF matrix shape: {X_train_tfidf.shape}")
print("Each email is now a vector of", X_train_tfidf.shape[1], "features")
 
 
# ── 7. MODEL A: NAIVE BAYES ──────────────────────────────────────────────────
# Why Naive Bayes for spam?
#   - Assumption: each word is INDEPENDENT of others (naive, but works!)
#   - P(spam | words) ∝ P(spam) × P(w1|spam) × P(w2|spam) × ...
#   - Fast, interpretable, great baseline for text classification
#
# MultinomialNB works well with word count / TF-IDF features.
 
nb_model = MultinomialNB(alpha=1.0)   # alpha = Laplace smoothing (avoids zero probs)
nb_model.fit(X_train_tfidf, y_train)
nb_preds = nb_model.predict(X_test_tfidf)
 
print("\n── Naive Bayes Results ──")
print(f"Accuracy: {accuracy_score(y_test, nb_preds):.4f}")
print(classification_report(y_test, nb_preds, target_names=['Ham', 'Spam']))
 
 
# ── 8. MODEL B: LOGISTIC REGRESSION ──────────────────────────────────────────
# An alternative: learns a weight for each word.
# "FREE" → high positive weight (spam signal)
# "meeting" → negative weight (ham signal)
#
# Generally slightly better accuracy than NB on text tasks.
 
lr_model = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
lr_model.fit(X_train_tfidf, y_train)
lr_preds = lr_model.predict(X_test_tfidf)
 
print("── Logistic Regression Results ──")
print(f"Accuracy: {accuracy_score(y_test, lr_preds):.4f}")
print(classification_report(y_test, lr_preds, target_names=['Ham', 'Spam']))
 
 
# ── 9. CONFUSION MATRIX ───────────────────────────────────────────────────────
# For spam, we care a LOT about false negatives (spam missed)
# and false positives (ham deleted) separately.
print("── Confusion Matrix (Naive Bayes) ──")
cm = confusion_matrix(y_test, nb_preds)
print(f"             Predicted Ham  Predicted Spam")
print(f"Actual Ham   {cm[0][0]:>13}  {cm[0][1]:>13}  ← False Positives (ham deleted!)")
print(f"Actual Spam  {cm[1][0]:>13}  {cm[1][1]:>13}  ← False Negatives (spam missed!)")
 
 
# ── 10. TOP SPAM KEYWORDS ─────────────────────────────────────────────────────
# Peek inside Naive Bayes: what words scream SPAM?
feature_names = vectorizer.get_feature_names_out()
log_probs = nb_model.feature_log_prob_[1]   # log P(word | spam)
top_spam_indices = log_probs.argsort()[-15:][::-1]
print("\n── Top 15 spam keywords (Naive Bayes) ──")
for i in top_spam_indices:
    print(f"  {feature_names[i]:<20}  log-prob: {log_probs[i]:.2f}")
 
 
# ── 11. TRY IT YOURSELF ───────────────────────────────────────────────────────
def predict_email(text: str, model=nb_model):
    """Classify a single email as Spam or Ham."""
    cleaned  = preprocess(text)
    features = vectorizer.transform([cleaned])
    pred     = model.predict(features)[0]
    prob     = model.predict_proba(features)[0]
    label    = "🚨 SPAM" if pred == 1 else "✅ HAM"
    print(f"\nInput   : {text[:60]}...")
    print(f"Result  : {label}")
    print(f"Confidence — Ham: {prob[0]:.2%}  Spam: {prob[1]:.2%}")
 
# Test with example emails
predict_email("Congratulations! You've won a FREE iPhone. Click NOW to claim!")
predict_email("Hey, are we still on for the meeting at 3pm tomorrow?")
predict_email("URGENT: Your account will be suspended. Verify now to avoid charges.")
 
 
# ── 12. SAVE MODEL FOR STEP 2 (DEPLOY) ────────────────────────────────────────
# We'll load these in the Flask/FastAPI app in Step 2.
with open('spam_model.pkl',     'wb') as f: pickle.dump(nb_model,   f)
with open('tfidf_vectorizer.pkl','wb') as f: pickle.dump(vectorizer, f)
print("\nModel saved → spam_model.pkl  |  vectorizer saved → tfidf_vectorizer.pkl")