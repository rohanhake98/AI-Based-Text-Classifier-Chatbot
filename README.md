# AI-Based Text Classifier Chatbot (Python)

This project is a simple AI-powered chatbot that uses Machine Learning to classify user input and provide relevant responses.

## 🚀 Approach

The chatbot follows a **Machine Learning-based Text Classification** pipeline:
1.  **Data Collection:** A manually curated dataset (`dataset.csv`) with `text` and `label` columns.
2.  **Feature Extraction:** Text data is converted into numerical vectors using **TF-IDF Vectorization**.
3.  **Model Training:** A **Multinomial Naive Bayes** classifier is trained on the vectorized data.
4.  **Inference:** User input is vectorized and classified by the trained model. A confidence score is used to handle unknown or low-confidence inputs.
5.  **Response Generation:** Predicted labels are mapped to predefined responses.

## 🛠️ Tech Stack

-   **Language:** Python 3.11
-   **Libraries:**
    -   `scikit-learn`: For TF-IDF vectorization and Multinomial NB model.
    -   `pandas`: For data handling.
    -   `numpy`: For numerical operations.
    -   `joblib`: For saving/loading the model and vectorizer.

## 📂 Project Structure

-   `main.py`: The main chatbot application.
-   `train.py`: Script to train the ML model and save assets.
-   `dataset.csv`: Training data.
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
If you modify the `dataset.csv`, you can re-train the model by running:
```bash
python train.py
```

### 3. Start the Chatbot
To start the chatbot interaction, run:
```bash
python main.py
```


## 🧠 Features

-   **ML-Powered:** Not a simple rule-based system.
-   **Confidence Scoring:** Handles unknown inputs gracefully if the prediction confidence is below 30%.
-   **Modular Code:** Clean separation between training and inference.
-   **Fast Response:** Predicts and responds in less than a second.
