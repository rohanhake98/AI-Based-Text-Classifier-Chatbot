# AI-Based Text Classifier Chatbot (Python)

This project is a simple AI-powered chatbot that uses Machine Learning to classify user input and provide relevant responses. It ships with both a **CLI interface** and a **Streamlit Web UI**.

## 🚀 Approach

The chatbot follows a **Machine Learning-based Text Classification** pipeline:
1.  **Data Collection:** A manually curated dataset (`dataset.csv`) with `text` and `label` columns (~140 labeled examples).
2.  **Feature Extraction:** Text data is converted into numerical vectors using **TF-IDF Vectorization**.
3.  **Model Training:** A **Multinomial Naive Bayes** classifier is trained on the vectorized data.
4.  **Inference:** User input is vectorized and classified by the trained model. A confidence score is used to handle unknown or low-confidence inputs.
5.  **Response Generation:** Predicted labels are mapped to predefined responses.

## 🛠️ Tech Stack

-   **Language:** Python 3.11+
-   **Libraries:**
    -   `scikit-learn`: For TF-IDF vectorization and Multinomial NB model.
    -   `pandas`: For data handling.
    -   `numpy`: For numerical operations.
    -   `joblib`: For saving/loading the model and vectorizer.
    -   `streamlit`: For the web-based chat UI.

## 📂 Project Structure

-   `main.py`: The CLI chatbot application.
-   `app.py`: The Streamlit web UI chatbot.
-   `train.py`: Script to train the ML model and save assets.
-   `dataset.csv`: Training data (~140 labeled examples across 7 categories).
-   `model.pkl`: Saved trained model.
-   `vectorizer.pkl`: Saved TF-IDF vectorizer.
-   `README.md`: This file.
-   `prd.md`: Product Requirements Document.

## 🏃 How to Run

### 1. Install Dependencies
Ensure you have Python installed, then install the required libraries:
```bash
python -m pip install -r requirements.txt
```

### 2. (Optional) Re-train the Model
If you modify `dataset.csv`, re-train the model:
```bash
python train.py
```

### 3a. Start the Web UI (Streamlit) — Recommended
```bash
python -m streamlit run app.py
```
Then open your browser at **http://localhost:8501**

### 3b. Start the CLI Chatbot
```bash
python main.py
```

## 🧠 Features

-   **ML-Powered:** Not a simple rule-based system — uses TF-IDF + Naive Bayes.
-   **Confidence Scoring:** Handles unknown inputs gracefully if prediction confidence is below 30%.
-   **7 Categories:** greeting, goodbye, programming, help, identity, humor, status.
-   **~140 Training Examples:** Diverse phrasing per category for robust classification.
-   **Streamlit Web UI:** Beautiful dark-themed chat interface with live confidence bars and a probability explorer sidebar.
-   **Modular Code:** Clean separation between training (`train.py`) and inference (`main.py` / `app.py`).
-   **Fast Response:** Predicts and responds in less than a second.

## 🗂️ Dataset Categories

| Category | Description | Examples |
|---|---|---|
| `greeting` | Opening messages | hello, hi, hey, good morning |
| `goodbye` | Closing messages | bye, farewell, see you later |
| `programming` | Tech / ML questions | what is python, explain ML |
| `help` | Requests for assistance | can you help me, what can you do |
| `identity` | Questions about the bot | who are you, are you an AI |
| `humor` | Joke requests | tell me a joke, make me laugh |
| `status` | Bot wellbeing checks | how are you, how's it going |
