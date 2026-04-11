from flask import Flask, request, jsonify, send_from_directory
import pickle
import re
import string
import os

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(BASE_DIR, 'spam_model.pkl'), 'rb') as f:
    model = pickle.load(f)

with open(os.path.join(BASE_DIR, 'tfidf_vectorizer.pkl'), 'rb') as f:
    vectorizer = pickle.load(f)

print("Model loaded successfully!")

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
    tokens = [w for w in text.split() if w not in STOPWORDS]
    return ' '.join(tokens)


@app.route('/')
def home():
    # Use absolute path — fixes 404 on Render/Railway
    return send_from_directory(BASE_DIR, 'index.html')


@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    if not data or 'email' not in data:
        return jsonify({'error': 'No email text provided'}), 400
    email_text = data['email'].strip()
    if not email_text:
        return jsonify({'error': 'Email text is empty'}), 400

    cleaned    = preprocess(email_text)
    features   = vectorizer.transform([cleaned])
    prediction = model.predict(features)[0]
    proba      = model.predict_proba(features)[0]

    return jsonify({
        'prediction':   'spam' if prediction == 1 else 'ham',
        'label':        'SPAM' if prediction == 1 else 'HAM',
        'spam_prob':    round(float(proba[1]) * 100, 1),
        'ham_prob':     round(float(proba[0]) * 100, 1),
        'cleaned_text': cleaned
    })


@app.route('/health')
def health():
    return jsonify({'status': 'ok'})


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
    from flask import Flask, request, jsonify
import pickle
import re
import string
import os

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(BASE_DIR, 'spam_model.pkl'), 'rb') as f:
    model = pickle.load(f)

with open(os.path.join(BASE_DIR, 'tfidf_vectorizer.pkl'), 'rb') as f:
    vectorizer = pickle.load(f)

print("Model loaded successfully!")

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
    tokens = [w for w in text.split() if w not in STOPWORDS]
    return ' '.join(tokens)


@app.route('/')
def home():
    # Read index.html and return it directly — no send_from_directory
    html_path = os.path.join(BASE_DIR, 'index.html')
    with open(html_path, 'r', encoding='utf-8') as f:
        content = f.read()
    return content, 200, {'Content-Type': 'text/html'}


@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    if not data or 'email' not in data:
        return jsonify({'error': 'No email text provided'}), 400
    email_text = data['email'].strip()
    if not email_text:
        return jsonify({'error': 'Email text is empty'}), 400

    cleaned    = preprocess(email_text)
    features   = vectorizer.transform([cleaned])
    prediction = model.predict(features)[0]
    proba      = model.predict_proba(features)[0]

    return jsonify({
        'prediction':   'spam' if prediction == 1 else 'ham',
        'label':        'SPAM' if prediction == 1 else 'HAM',
        'spam_prob':    round(float(proba[1]) * 100, 1),
        'ham_prob':     round(float(proba[0]) * 100, 1),
        'cleaned_text': cleaned
    })


@app.route('/health')
def health():
    return jsonify({'status': 'ok'})


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
