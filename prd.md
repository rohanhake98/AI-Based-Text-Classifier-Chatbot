# 📄 Product Requirements Document (PRD)

## 📌 Project Title

AI-Based Text Classifier Chatbot (Python)

---

## 🎯 Objective

Build a simple AI-powered chatbot using Python that:

* Accepts user input
* Classifies the input into predefined categories using Machine Learning
* Returns a meaningful and relevant response

This project is part of the internship selection process and must be completed within **24–48 hours**.

---

## 🧠 Approach Justification

The chosen approach for this project is a **Machine Learning-based Text Classification system using scikit-learn (Approach 2)**.

* A **pure rule-based system** would be too simplistic and would not demonstrate understanding of AI/ML concepts expected for a Data Science role.
* Using a **standard API wrapper (e.g., OpenAI APIs)** would hide the core logic and fail to showcase skills in data preprocessing, feature extraction, and model training.
* Therefore, **Approach 2 provides the ideal balance** by demonstrating the complete ML pipeline:

**Data → Vectorization → Training → Inference**

This approach ensures that the implementation clearly reflects practical knowledge of:

* Data handling
* Text vectorization (TF-IDF)
* Model training using scikit-learn
* Prediction and response generation

---

## ⚠️ Strict Rules (Must Follow)

1. The solution MUST use a **Machine Learning-based Text Classification approach**.
2. The implementation MUST use:

   * Python
   * scikit-learn (mandatory)
3. The chatbot MUST NOT be purely rule-based.
4. The chatbot MUST NOT rely solely on external APIs like OpenAI for response generation.
5. The system MUST include:

   * Training phase
   * Prediction phase
6. The dataset MUST be manually created or structured (CSV format preferred).
7. The project MUST be uploaded to GitHub.
8. A README file MUST clearly explain:

   * Approach
   * Tools used
   * How to run the project
9. The chatbot MUST handle unknown inputs with a fallback response.
10. Code MUST be clean, modular, and readable.

---

## 🧠 Functional Requirements

### 1. Input Handling

* Accept user input via command line interface (CLI)
* Input must be processed as plain text

---

### 2. Text Processing

* Convert text into numerical representation using:

  * TF-IDF Vectorization (mandatory)

---

### 3. Model Training

* Use a classification algorithm such as:

  * Naive Bayes OR Logistic Regression
* Train model on labeled dataset

---

### 4. Prediction

* Predict category of user input
* Map predicted category to predefined response

---

### 5. Response Generation

* Return relevant response based on predicted category

Example:

* Input: "Hello"
* Output: "Hi! How can I help you?"

---

### 6. Fallback Handling

* If confidence is low or input is unknown:

  * Return: "Sorry, I didn’t understand that."

---

## 🧩 Non-Functional Requirements

* Execution time must be fast (<1 second per response)
* Code must be easy to understand
* No unnecessary complexity (no deep learning required)
* Must run locally without internet dependency

---

## 🛠️ Tech Stack

* Language: Python
* Libraries:

  * scikit-learn (mandatory)
  * pandas (optional)
  * NumPy (optional)

---

## 📂 Project Structure

```
project/
│── main.py              # Chatbot execution
│── train.py             # Model training (optional)
│── dataset.csv          # Training dataset
│── model.pkl            # Saved model
│── vectorizer.pkl       # TF-IDF vectorizer
│── README.md            # Project explanation
│── prd.md               # This document
```

---

## 📊 Dataset Requirements

* Format: CSV
* Columns:

  * `text` → user input
  * `label` → category

Example:

```
text,label
hello,greeting
hi,greeting
bye,goodbye
what is python,programming
```

---

## 🚀 Workflow

1. Load dataset
2. Preprocess text
3. Convert text → TF-IDF vectors
4. Train classifier
5. Save model
6. Take user input
7. Predict label
8. Return mapped response

---

## ✅ Deliverables

1. GitHub Repository Link
2. Working Python Code
3. Dataset (CSV)
4. README.md
5. PRD.md (this file)

---

## 📌 Evaluation Criteria

* Correct use of Machine Learning
* Demonstration of understanding of the ML pipeline
* Code quality and structure
* Clarity of explanation (README)
* Functionality of chatbot
* Proper handling of unknown inputs

---

## ❌ Out of Scope

* Deep learning models (TensorFlow/PyTorch not required)
* Complex UI (CLI is sufficient)
* Full conversational AI systems
* RAG or vector database integration

---

## 💡 Optional Enhancements (Bonus)

* Add confidence score display
* Improve dataset size and quality
* Add simple UI (Streamlit)

---

## 🏁 Conclusion

This project demonstrates the ability to:

* Apply core Machine Learning concepts
* Implement a complete ML pipeline (Data → Vectorization → Training → Inference)
* Build a functional AI system
* Write clean and structured code
* Clearly explain technical decisions and implementation

---
