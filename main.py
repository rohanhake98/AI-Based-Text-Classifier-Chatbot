import joblib
import numpy as np
import os

# Response mapping
RESPONSES = {
    "greeting": "Hi there! How can I help you today?",
    "goodbye": "Goodbye! Have a great day!",
    "programming": "Python is a versatile programming language. Scikit-learn is a great library for ML!",
    "help": "I can help you with basic questions. Try asking about Python or just say hello!",
    "identity": "I am an AI-powered chatbot built with Python and scikit-learn.",
    "humor": "Why did the programmer quit his job? Because he didn't get arrays (a raise)!",
    "status": "I'm doing great, thank you for asking! How about you?"
}

DEFAULT_RESPONSE = "Sorry, I didn’t understand that."
CONFIDENCE_THRESHOLD = 0.3

def load_assets():
    if not os.path.exists('model.pkl') or not os.path.exists('vectorizer.pkl'):
        print("Error: Model or vectorizer not found. Please run train.py first.")
        return None, None
    
    model = joblib.load('model.pkl')
    vectorizer = joblib.load('vectorizer.pkl')
    return model, vectorizer

def chatbot():
    model, vectorizer = load_assets()
    if model is None:
        return

    print("AI Chatbot is running! (Type 'quit' or 'exit' to stop)")
    
    while True:
        user_input = input("You: ").strip()
        
        if user_input.lower() in ['quit', 'exit']:
            print("Chatbot: Goodbye!")
            break
        
        if not user_input:
            continue

        # Transform and predict
        input_tfidf = vectorizer.transform([user_input])
        probabilities = model.predict_proba(input_tfidf)[0]
        max_prob_index = np.argmax(probabilities)
        confidence = probabilities[max_prob_index]
        label = model.classes_[max_prob_index]

        # Debug info (Optional enhancement from PRD)
        # print(f"[DEBUG] Label: {label}, Confidence: {confidence:.2f}")

        if confidence < CONFIDENCE_THRESHOLD:
            print(f"Chatbot: {DEFAULT_RESPONSE}")
        else:
            response = RESPONSES.get(label, DEFAULT_RESPONSE)
            print(f"Chatbot: {response} (Confidence: {confidence:.2f})")

if __name__ == "__main__":
    chatbot()
