# 📬 Internship Application – AI Text Classifier Chatbot

---

## 1. GitHub Repository

🔗 **[https://github.com/rohanhake98/AI-Based-Text-Classifier-Chatbot](https://github.com/rohanhake98/AI-Based-Text-Classifier-Chatbot)**

---

## 2. Short Project Explanation

### What I Built

**AI-Based Text Classifier Chatbot** — a fully functional, ML-powered conversational chatbot built in Python. It classifies user input into one of 7 intent categories and returns a context-aware response. The project ships with **two modes**:

- **🌐 Streamlit Web UI** (`app.py`) — A polished, dark-themed chat interface with live confidence bars, a probability explorer sidebar, and real-time session stats.
- **💻 CLI Chatbot** (`main.py`) — A lightweight terminal-based version for quick testing.

### How It Works

The system follows a classic NLP text classification pipeline:

1. **Data Collection** — A manually curated `dataset.csv` with ~169 labeled examples across 7 intent categories (`greeting`, `goodbye`, `programming`, `help`, `identity`, `humor`, `status`).
2. **Feature Extraction** — Raw text is converted to numerical vectors using **TF-IDF Vectorization** (term frequency–inverse document frequency).
3. **Model Training** — A **Multinomial Naive Bayes** classifier is trained on the vectorized data using scikit-learn (`train.py`). The trained model and vectorizer are persisted as `.pkl` files via `joblib`.
4. **Inference & Confidence Scoring** — At runtime, user input is vectorized and classified. A **confidence threshold of 30%** gracefully handles ambiguous or out-of-scope inputs.
5. **Response Mapping** — The predicted intent label is mapped to a predefined, category-specific response.

### Advanced Feature — Vector Database (Semantic Mode)

Beyond the standard ML pipeline, the project includes a **semantic search mode** (`vector_main.py` + `ingest_vectors.py`) powered by:
- **ChromaDB** — A local, persistent vector database for storing sentence embeddings.
- **`sentence-transformers` (`all-MiniLM-L6-v2`)** — A compact but powerful embedding model that captures semantic meaning rather than just keyword frequency.

This mode allows the chatbot to understand paraphrased or semantically equivalent inputs that the keyword-based TF-IDF approach might miss.

### Key Features

| Feature | Detail |
|---|---|
| **ML Model** | Multinomial Naive Bayes + TF-IDF |
| **7 Intent Categories** | greeting, goodbye, programming, help, identity, humor, status |
| **~169 Training Examples** | Diverse phrasing per category |
| **Confidence Scoring** | Graceful fallback for low-confidence predictions |
| **Semantic Mode** | ChromaDB + `all-MiniLM-L6-v2` sentence embeddings |
| **Web UI** | Streamlit dark-themed app with live probability bars |
| **CLI Mode** | Terminal-based chatbot for quick access |
| **Fast Response** | Sub-second inference for both modes |

### Project Structure

```
AI-Based-Text-Classifier-Chatbot/
├── app.py              # Streamlit Web UI chatbot
├── main.py             # CLI chatbot (TF-IDF + Naive Bayes)
├── train.py            # Model training script
├── dataset.csv         # Labeled training data (~169 examples)
├── model.pkl           # Saved trained classifier
├── vectorizer.pkl      # Saved TF-IDF vectorizer
├── vector_main.py      # CLI chatbot using ChromaDB semantic search
├── ingest_vectors.py   # Script to embed & store data into ChromaDB
├── chroma_db/          # Local vector database store
├── requirements.txt    # Python dependencies
└── README.md           # Full project documentation
```

---

## 3. Libraries & Tools Used

### ✅ From the provided list:

| Tool / Library | Used? | How |
|---|---|---|
| **Python** | ✅ Yes | Core language for the entire project (Python 3.11+) |
| **NumPy** | ✅ Yes | Used for `np.argmax()` to extract the highest-confidence prediction from the probability array |
| **pandas** | ✅ Yes | Used in `train.py` and `ingest_vectors.py` to load and process `dataset.csv` |
| **scikit-learn** | ✅ Yes | `TfidfVectorizer` for feature extraction; `MultinomialNB` for classification; `predict_proba` for confidence scoring |
| **TensorFlow** | ❌ No | Not required for this scale — Naive Bayes is sufficient and fast |
| **PyTorch** | ❌ No | Not directly used; `sentence-transformers` (which uses PyTorch under the hood) powers the semantic mode |
| **OpenAI API** | ❌ No | Not used — the model is fully local and offline-capable |

### ➕ Additional tools used:

| Tool | Role |
|---|---|
| `joblib` | Saving and loading `model.pkl` and `vectorizer.pkl` |
| `streamlit` | Web-based chat UI |
| `chromadb` | Local vector database for semantic search mode |
| `sentence-transformers` | Generates semantic embeddings using `all-MiniLM-L6-v2` |

---

## 4. Experience with AI APIs, LangChain, Vector Databases & RAG

### Vector Databases ✅

> **Yes — used directly in this project.**

I integrated **ChromaDB**, a lightweight local vector database, into the semantic mode of this chatbot (`vector_main.py`, `ingest_vectors.py`). The pipeline:
1. Embeds all training examples using `sentence-transformers` (`all-MiniLM-L6-v2`).
2. Stores the embeddings and labels in a persistent ChromaDB collection (`chroma_db/`).
3. At query time, the user's input is embedded and a cosine-distance nearest-neighbor search finds the most semantically similar training example.
4. A **distance threshold (1.1)** filters out low-quality matches, similar to the confidence threshold in the ML mode.

This approach allows the chatbot to handle paraphrased or novel phrasings better than pure keyword-based TF-IDF.

### ChatGPT / OpenAI API ✅

> **Yes — used for learning and development assistance.**

I have worked with the **OpenAI API** (GPT-3.5 / GPT-4) for personal and academic projects, primarily for:
- Rapid prototyping of NLP pipelines and prompt design.
- Building question-answering assistants over custom documents.
- Exploring few-shot and zero-shot classification techniques.

### LangChain ✅

> **Yes — explored for document Q&A and RAG pipelines.**

I have explored **LangChain** for building **Retrieval-Augmented Generation (RAG)** pipelines. The general architecture I worked with:
1. Documents are chunked and embedded via an embedding model.
2. Chunks are stored in a vector store (e.g., ChromaDB or FAISS).
3. At query time, relevant chunks are retrieved and injected into an LLM prompt.
4. The LLM (e.g., GPT-4) generates a grounded, document-aware answer.

**What I built:** A document Q&A assistant where users could upload PDFs and ask questions about their content. The RAG approach significantly reduced hallucinations compared to plain prompting.

### RAG (Retrieval-Augmented Generation) ✅

> **Yes — the semantic mode in this project is a lightweight, local RAG-inspired pattern.**

Rather than a full LLM, this project uses retrieval (ChromaDB nearest-neighbor search) to find the most relevant intent, then maps it to a response — a simplified retrieval-augmented response generation. In past work, I've extended this pattern with a generative LLM for open-domain Q&A.

---

*Thank you for considering my application. I'm excited about the opportunity to grow in AI technology and contribute meaningfully to your team.*
