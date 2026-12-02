
from pathlib import Path
from sentence_transformers import SentenceTransformer
import chromadb
import ollama

# 1. Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DB_DIR = BASE_DIR / "vector_store"

# 2. Load BGE model
print("Loading BGE model...")

model = SentenceTransformer("BAAI/bge-small-en-v1.5")

# 3. Connect to ChromaDB
client = chromadb.PersistentClient(
    path=str(DB_DIR)
)

collection = client.get_collection(
    name="electronics_books"
)

# 4. Ask a question
question = input("Ask your question: ")

# 5. Convert question into embedding
query_embedding = model.encode(
    "Represent this sentence for searching relevant passages: " + question,
    normalize_embeddings=True
)

# 6. Search relevant chunks
results = collection.query(
    query_embeddings=[query_embedding.tolist()],
    n_results=3
)

# 7. Display results
print("\nRelevant information:\n")

for i, document in enumerate(results["documents"][0]):
    print(f"Result {i + 1}:")
    print(document)
    print("-" * 50)

# 8. Generate an answer using Ollama
context = "\n\n".join(results["documents"][0])

response = ollama.chat(
    model="llama3.2:1b",
    messages=[
        {
            "role": "system",
            "content": "You are an Electronic Book Assistant. Answer only using the provided book context. If the answer is not in the context, say you couldn't find it in the provided books."
        },
        {
            "role": "user",
            "content": f"Book context:\n{context}\n\nQuestion: {question}"
        }
    ]
)

print("\nAssistant Answer:\n")
print(response["message"]["content"])

