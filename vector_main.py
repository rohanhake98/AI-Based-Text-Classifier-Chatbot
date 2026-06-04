import chromadb
from chromadb.utils import embedding_functions
import os

# Response mapping (same as main.py)
RESPONSES = {
    "greeting": "Hi there! I'm now powered by a Vector Database. How can I help you?",
    "goodbye": "Goodbye! Have a great day!",
    "programming": "Python is a versatile programming language. I'm currently using sentence-transformers for this chat!",
    "help": "I can help you with basic questions. I now use semantic search to understand you better!",
    "identity": "I am an advanced AI chatbot using ChromaDB for semantic understanding.",
    "humor": "Why did the vector database go to the doctor? It had too many dimensions!",
    "status": "I'm doing great! My embeddings are perfectly aligned. How about you?"
}

DEFAULT_RESPONSE = "I'm not quite sure I understand. Could you try rephrasing?"
# Higher distance means less similar. 1.0-1.2 is usually a good cutoff for this model.
DISTANCE_THRESHOLD = 1.1

def load_vector_db():
    db_path = "./chroma_db"
    if not os.path.exists(db_path):
        print("❌ Error: Vector database not found. Please run 'python ingest_vectors.py' first.")
        return None
    
    client = chromadb.PersistentClient(path=db_path)
    sentence_transformer_ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
    collection = client.get_collection(name="chatbot_knowledge", embedding_function=sentence_transformer_ef)
    return collection

def chatbot():
    collection = load_vector_db()
    if collection is None:
        return

    print("🤖 Advanced Semantic Chatbot is running! (ChromaDB)")
    print("(Type 'quit' or 'exit' to stop)")
    
    while True:
        user_input = input("You: ").strip()
        
        if user_input.lower() in ['quit', 'exit']:
            print("Chatbot: Goodbye!")
            break
        
        if not user_input:
            continue

        # Semantic Search Query
        results = collection.query(
            query_texts=[user_input],
            n_results=1
        )

        distance = results['distances'][0][0]
        metadata = results['metadatas'][0][0]
        label = metadata['label']

        # Debug: print(f"[DEBUG] Closest Match: {label}, Distance: {distance:.4f}")

        if distance > DISTANCE_THRESHOLD:
            print(f"Chatbot: {DEFAULT_RESPONSE}")
        else:
            response = RESPONSES.get(label, DEFAULT_RESPONSE)
            print(f"Chatbot: {response} (Semantic Match: {label})")

if __name__ == "__main__":
    chatbot()
