# 🤖 AI-Based Text Classifier Chatbot

An AI-powered chatbot built with Python & scikit-learn. It classifies user input into one of **7 intent categories** using **TF-IDF vectorization** and a **Multinomial Naive Bayes** model, then returns a relevant response.

**Live Demo →** *(Deploy to Vercel using the steps below)*

---

## 🚀 Features

- **ML-Powered Classification** — TF-IDF + Multinomial Naive Bayes (no LLM required, fully offline)
- **Confidence Scoring** — Handles unknown/low-confidence inputs gracefully (threshold: 30%)
- **7 Intent Categories** — greeting, goodbye, programming, help, identity, humor, status
- **~169 Training Examples** — Diverse phrasing per category for robust classification
- **Probability Explorer** — Live confidence bars for all categories on every response
- **Semantic Mode (local only)** — ChromaDB + `all-MiniLM-L6-v2` embeddings for semantic search
- **Streamlit UI (local only)** — Rich dark-themed web UI via `app.py`
- **Vercel Deployment** — Serverless Python API + static HTML/JS frontend

---

## 📂 Project Structure

```
AI-Based-Text-Classifier-Chatbot/
│
├── api/
│   └── predict.py          # ☁️  Vercel Python serverless function (POST /api/predict)
│
├── public/
│   └── index.html          # 🌐 Static chat UI (HTML/CSS/JS) served by Vercel
│
├── app.py                  # 🖥️  Streamlit web UI (local use only)
├── main.py                 # 💻 CLI chatbot (TF-IDF + Naive Bayes)
├── train.py                # 🏋️  Model training script
├── dataset.csv             # 📊 Labeled training data (~169 examples, 7 categories)
├── model.pkl               # 🔒 Saved trained classifier
├── vectorizer.pkl          # 🔒 Saved TF-IDF vectorizer
│
├── vector_main.py          # 🔬 CLI chatbot using ChromaDB semantic search (local only)
├── ingest_vectors.py       # 📥 Embeds dataset into ChromaDB (local only)
├── chroma_db/              # 🗄️  Local vector database (git-ignored)
│
├── requirements.txt        # ☁️  Vercel deployment deps (scikit-learn, numpy, joblib)
├── requirements-dev.txt    # 🛠️  Full local dev deps (adds streamlit, chromadb, etc.)
├── vercel.json             # ⚙️  Vercel routing & build config
├── .gitignore
└── README.md
```

---

## ☁️ Deploy to Vercel (One-Click)

### Option A — Vercel Dashboard (Recommended)

1. Push this repo to GitHub (already done if you're reading this).
2. Go to [vercel.com/new](https://vercel.com/new) → **Import Git Repository**.
3. Select `AI-Based-Text-Classifier-Chatbot`.
4. Leave all settings as default — `vercel.json` handles everything.
5. Click **Deploy**. Done! ✅

### Option B — Vercel CLI

```bash
# Install Vercel CLI globally
npm install -g vercel

# From the project root
vercel

# For production
vercel --prod
```

### How the Deployment Works

| Layer | Technology | Path |
|-------|-----------|------|
| Frontend | Static HTML/CSS/JS | `public/index.html` |
| Backend | Python Serverless Function | `api/predict.py` |
| ML Model | Served from `model.pkl` + `vectorizer.pkl` | Root directory |

The API endpoint accepts:
```
POST /api/predict
Content-Type: application/json

{ "text": "tell me a joke" }
```

And returns:
```json
{
  "label": "humor",
  "raw_label": "humor",
  "confidence": 0.9123,
  "response": "Why did the programmer quit his job? Because he didn't get arrays (a raise)! 😄",
  "all_probs": {
    "greeting": 0.0121,
    "humor": 0.9123,
    ...
  }
}
```

---

## 🛠️ Run Locally

### 1. Install dependencies

```bash
# Vercel-only (minimal)
pip install -r requirements.txt

# Full local dev (Streamlit + ChromaDB + sentence-transformers)
pip install -r requirements-dev.txt
```

### 2. (Optional) Re-train the model

```bash
python train.py
```

### 3a. Streamlit Web UI

```bash
python -m streamlit run app.py
# Open http://localhost:8501
```

### 3b. CLI Chatbot (TF-IDF mode)

```bash
python main.py
```

### 3c. CLI Chatbot (Semantic / Vector DB mode)

```bash
# First, build the vector database
python ingest_vectors.py

# Then run the semantic chatbot
python vector_main.py
```

### 3d. Simulate Vercel locally

```bash
npm install -g vercel
vercel dev
# Open http://localhost:3000
```

---

## 🧠 How It Works

```
User Input
    │
    ▼
TF-IDF Vectorization   (sklearn TfidfVectorizer)
    │
    ▼
Multinomial Naive Bayes  (sklearn MultinomialNB)
    │
    ▼
Confidence Check  (threshold = 0.30)
    │
    ├── ≥ 0.30 → Return mapped response for predicted label
    └── < 0.30 → Return default fallback response
```

---

## 🗂️ Dataset Categories

| Category | Description | Example Inputs |
|---|---|---|
| `greeting` | Opening messages | hello, hi, good morning |
| `goodbye` | Closing messages | bye, farewell, see you later |
| `programming` | Tech / ML questions | what is python, explain ML |
| `help` | Assistance requests | can you help me, what can you do |
| `identity` | Questions about the bot | who are you, are you an AI |
| `humor` | Joke requests | tell me a joke, make me laugh |
| `status` | Bot wellbeing checks | how are you, how's it going |

---

## 🔬 Tech Stack

| Tool | Role |
|---|---|
| Python 3.9+ | Core language |
| scikit-learn | TF-IDF vectorization + Naive Bayes model |
| NumPy | Probability array operations |
| pandas | Dataset loading (`train.py`) |
| joblib | Model serialization/deserialization |
| Streamlit | Local web UI (`app.py`) |
| ChromaDB | Local vector database (semantic mode) |
| sentence-transformers | `all-MiniLM-L6-v2` embeddings (semantic mode) |
| Vercel | Serverless hosting (Python + static) |
