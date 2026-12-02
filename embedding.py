
from pathlib import Path
from sentence_transformers import SentenceTransformer
import chromadb

# 1. Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

CHUNKS_DIR = BASE_DIR / "data" / "chunks"
DB_DIR = BASE_DIR / "vector_store"

# 2. Load BGE model
print("Loading BGE model...")

model = SentenceTransformer("BAAI/bge-small-en-v1.5")

# 3. Connect to ChromaDB
client = chromadb.PersistentClient(path=str(DB_DIR))

collection = client.get_or_create_collection(
    name="electronics_books"
)

# 4. Read individual chunk files
chunk_files = sorted(CHUNKS_DIR.glob("*.txt"))

print("Total chunks:", len(chunk_files))

# 5. Generate embeddings
for start in range(0, len(chunk_files), 100):

    batch_files = chunk_files[start:start + 100]

    texts = [
        file.read_text(encoding="utf-8")
        for file in batch_files
    ]

    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    ids = [file.stem for file in batch_files]

    metadatas = [
        {"source": file.name}
        for file in batch_files
    ]

    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=embeddings.tolist(),
        metadatas=metadatas
    )

    print(f"Processed {start + len(batch_files)} / {len(chunk_files)}")

print("All embeddings stored successfully!")
print("Total vectors:", collection.count())

