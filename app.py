from flask import Flask, request, jsonify
import pickle
import re
import string
import os
import subprocess
import sys

app = Flask(__name__)

BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH      = os.path.join(BASE_DIR, 'spam_model.pkl')
VECTORIZER_PATH = os.path.join(BASE_DIR, 'tfidf_vectorizer.pkl')

# Train model if not present
if not os.path.exists(MODEL_PATH):
    print("Training model...")
    subprocess.run([sys.executable, os.path.join(BASE_DIR, 'train_and_save.py')], check=True)

with open(MODEL_PATH, 'rb') as f:
    model = pickle.load(f)
with open(VECTORIZER_PATH, 'rb') as f:
    vectorizer = pickle.load(f)

print("Model loaded!")

STOPWORDS = {
    "the","is","in","it","of","and","a","to","was","that","for","on",
    "are","with","as","at","be","by","this","have","from","or","an",
    "but","not","what","all","were","we","when","your","can","said",
    "there","use","each","which","she","do","how","their","if","will",
    "up","other","about","out","many"
}

def preprocess(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\d+', '', text)
    return ' '.join(w for w in text.split() if w not in STOPWORDS)

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>Spam Detector</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;background:#f4f4f0;min-height:100vh;display:flex;align-items:center;justify-content:center;padding:2rem}
.card{background:#fff;border-radius:16px;padding:2rem;width:100%;max-width:600px;border:1px solid #e5e5e0}
h1{font-size:22px;font-weight:600;margin-bottom:4px}
.sub{font-size:14px;color:#666;margin-bottom:1.5rem}
label{display:block;font-size:13px;font-weight:500;color:#444;margin-bottom:6px}
textarea{width:100%;min-height:140px;border:1px solid #ddd;border-radius:10px;padding:12px;font-size:14px;font-family:inherit;resize:vertical;outline:none;color:#1a1a1a}
textarea:focus{border-color:#888}
.examples{display:flex;gap:8px;flex-wrap:wrap;margin:10px 0 16px}
.ex{font-size:12px;padding:4px 10px;border:1px solid #ddd;border-radius:20px;background:#f9f9f6;cursor:pointer;color:#555}
.ex:hover{background:#efefea}
.btn{width:100%;padding:12px;background:#1a1a1a;color:#fff;border:none;border-radius:10px;font-size:15px;font-weight:500;cursor:pointer}
.btn:hover{background:#333}
.btn:disabled{background:#aaa;cursor:not-allowed}
.result{margin-top:1.5rem;border-radius:12px;padding:1.25rem;display:none}
.result.spam{background:#fff2f2;border:1px solid #fcc}
.result.ham{background:#f0fff4;border:1px solid #b2dfdb}
.rlabel{font-size:22px;font-weight:700;margin-bottom:6px}
.result.spam .rlabel{color:#c0392b}
.result.ham .rlabel{color:#1a7a4a}
.rdesc{font-size:14px;color:#555;margin-bottom:14px}
.bl{font-size:12px;color:#777;display:flex;justify-content:space-between;margin-bottom:4px}
.bt{height:8px;background:#eee;border-radius:99px;overflow:hidden;margin-bottom:10px}
.bf{height:100%;border-radius:99px;transition:width 0.5s ease}
.sf{background:#e74c3c}
.hf{background:#2ecc71}
.cleaned{margin-top:12px;font-size:12px;color:#888;background:#f9f9f6;border-radius:8px;padding:8px 12px}
.cleaned span{color:#333;font-style:italic}
.loading{text-align:center;color:#888;font-size:14px;padding:1rem;display:none}
.err{margin-top:1rem;color:#c0392b;font-size:13px;display:none}
</style>
</head>
<body>
<div class="card">
  <h1>Spam Detector</h1>
  <p class="sub">Naive Bayes classifier &middot; Paste any email to check</p>
  <label>Email text</label>
  <textarea id="txt" placeholder="Paste your email content here..."></textarea>
  <div class="examples">
    <span style="font-size:12px;color:#999;align-self:center">Try:</span>
    <button class="ex" onclick="load('Congratulations! You have won a FREE iPhone! Click NOW to claim your prize!!!')">Free prize</button>
    <button class="ex" onclick="load('URGENT: Your account is suspended. Verify immediately or lose access.')">Urgent alert</button>
    <button class="ex" onclick="load('Hi team, reminder about our standup meeting tomorrow at 10am. Please come prepared.')">Work meeting</button>
    <button class="ex" onclick="load('Hey, are you free this weekend? Want to catch a movie?')">Friend message</button>
  </div>
  <button class="btn" onclick="check()">Check email</button>
  <div class="loading" id="loading">Analysing...</div>
  <div class="err" id="err"></div>
  <div class="result" id="result">
    <div class="rlabel" id="rlabel"></div>
    <div class="rdesc" id="rdesc"></div>
    <div class="bl"><span>Spam probability</span><span id="sp"></span></div>
    <div class="bt"><div class="bf sf" id="sb" style="width:0%"></div></div>
    <div class="bl"><span>Ham probability</span><span id="hp"></span></div>
    <div class="bt"><div class="bf hf" id="hb" style="width:0%"></div></div>
    <div class="cleaned" id="ct"></div>
  </div>
</div>
<script>
function load(t){document.getElementById('txt').value=t;document.getElementById('result').style.display='none';}
async function check(){
  const text=document.getElementById('txt').value.trim();
  if(!text){showErr('Please paste some email text first.');return;}
  document.getElementById('loading').style.display='block';
  document.getElementById('result').style.display='none';
  document.getElementById('err').style.display='none';
  document.querySelector('.btn').disabled=true;
  try{
    const r=await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({email:text})});
    const d=await r.json();
    if(!r.ok){showErr(d.error||'Something went wrong.');return;}
    const box=document.getElementById('result');
    const isSpam=d.prediction==='spam';
    box.className='result '+d.prediction;
    document.getElementById('rlabel').textContent=isSpam?'SPAM detected':'Looks safe (Ham)';
    document.getElementById('rdesc').textContent=isSpam?'Model is '+d.spam_prob+'% confident this is spam.':'Model is '+d.ham_prob+'% confident this is a normal email.';
    document.getElementById('sp').textContent=d.spam_prob+'%';
    document.getElementById('hp').textContent=d.ham_prob+'%';
    document.getElementById('sb').style.width=d.spam_prob+'%';
    document.getElementById('hb').style.width=d.ham_prob+'%';
    document.getElementById('ct').innerHTML='What the model saw: <span>'+(d.cleaned_text||'—')+'</span>';
    box.style.display='block';
  }catch(e){showErr('Could not connect to the server.');}
  finally{document.getElementById('loading').style.display='none';document.querySelector('.btn').disabled=false;}
}
function showErr(m){const e=document.getElementById('err');e.textContent=m;e.style.display='block';document.getElementById('loading').style.display='none';document.querySelector('.btn').disabled=false;}
</script>
</body>
</html>"""

@app.route('/')
def home():
    return HTML, 200, {'Content-Type': 'text/html'}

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