
import re
import string
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
import pickle
import os

print("Starting model training...")

# ── DOWNLOAD DATASET ──────────────────────────────────────────────────────────
url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
df = pd.read_csv(url, sep='\t', header=None, names=['label', 'text'])
print(f"Dataset loaded: {len(df)} rows")

# ── PREPROCESSING ─────────────────────────────────────────────────────────────
STOPWORDS = {
    "the", "is", "in", "it", "of", "and", "a", "to", "was", "that",
    "for", "on", "are", "with", "as", "at", "be", "by", "this", "have",
    "from", "or", "an", "but", "not", "what", "all", "were", "we", "when",
    "your", "can", "said", "there", "use", "each", "which", "she", "do",
    "how", "their", "if", "will", "up", "other", "about", "out", "many"
}

def preprocess(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\d+', '', text)
    tokens = [w for w in text.split() if w not in STOPWORDS]
    return ' '.join(tokens)

df['clean_text'] = df['text'].apply(preprocess)
df['label_num']  = (df['label'] == 'spam').astype(int)

# ── TRAIN ─────────────────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    df['clean_text'], df['label_num'],
    test_size=0.2, random_state=42, stratify=df['label_num']
)

vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
X_train_tfidf = vectorizer.fit_transform(X_train)

model = MultinomialNB(alpha=1.0)
model.fit(X_train_tfidf, y_train)

# ── SAVE ──────────────────────────────────────────────────────────────────────
with open('spam_model.pkl',      'wb') as f: pickle.dump(model,      f)
with open('tfidf_vectorizer.pkl','wb') as f: pickle.dump(vectorizer, f)

print("Model trained and saved successfully!")
print("spam_model.pkl and tfidf_vectorizer.pkl are ready.")
