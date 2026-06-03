import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
import joblib
import os

def train_model():
    # Load dataset
    if not os.path.exists('dataset.csv'):
        print("Error: dataset.csv not found.")
        return

    df = pd.read_csv('dataset.csv')
    
    # Preprocessing (simple for this case)
    X = df['text']
    y = df['label']

    # Vectorization
    vectorizer = TfidfVectorizer()
    X_tfidf = vectorizer.fit_transform(X)

    # Training
    model = MultinomialNB()
    model.fit(X_tfidf, y)

    # Save model and vectorizer
    joblib.dump(model, 'model.pkl')
    joblib.dump(vectorizer, 'vectorizer.pkl')

    print("Model and vectorizer saved successfully.")

if __name__ == "__main__":
    train_model()
