import pandas as pd
import chromadb
from chromadb.utils import embedding_functions
import os

def ingest():
    print("🚀 Starting Vector Ingestion...")
    
    # 1. Setup ChromaDB (Local Storage)
    db_path = "./chroma_db"
    client = chromadb.PersistentClient(path=db_path)

    # 2. Use a high-quality embedding model (runs locally)
    print("📦 Loading embedding model (all-MiniLM-L6-v2)...")
    sentence_transformer_ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")

    # 3. Create or get a collection
    collection = client.get_or_create_collection(
        name="chatbot_knowledge", 
        embedding_function=sentence_transformer_ef
    )

    # 4. Load your dataset
    if not os.path.exists("dataset.csv"):
        print("❌ Error: dataset.csv not found.")
        return
        
    df = pd.read_csv("dataset.csv")

    # 5. Add data to the collection
    print(f"📥 Adding {len(df)} documents to ChromaDB...")
    collection.add(
        documents=df["text"].tolist(),
        metadatas=[{"label": row["label"]} for _, row in df.iterrows()],
        ids=[str(i) for i in range(len(df))]
    )

    print(f"✅ Successfully indexed {len(df)} documents into ChromaDB at '{db_path}'.")

if __name__ == "__main__":
    ingest()
