import json
from pathlib import Path
import chromadb
from chromadb.utils import embedding_functions

def build_vector_database():
    print("Setting up database paths...")
    BASE_DIR = Path(__file__).resolve().parent.parent
    INPUT_FILE = BASE_DIR / "data" / "processed_chunks.json"
    DB_DIR = BASE_DIR / "data" / "chroma_db"

    # Ensure the database directory exists
    DB_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading processed chunks...")
    try:
        with open(INPUT_FILE, "r", encoding="utf-8") as f:
            raw_documents = json.load(f)
    except FileNotFoundError:
        print(f"Error: Could not find {INPUT_FILE}. Did you run the Day 2 script?")
        return

    print(f"Loaded {len(raw_documents)} total chunks.")
    print("Deduplicating exact matches to protect database integrity...")
    unique_documents = {}

    for doc in raw_documents:
        chunk_hash = doc["chunk_id"]
        # If the hash isn't in our dictionary yet, add it.
        # If it is already there, it gets skipped.
        if chunk_hash not in unique_documents:
            unique_documents[chunk_hash] = doc

# Convert the cleaned dictionary back to a list
    documents = list(unique_documents.values())
    duplicates_removed = len(raw_documents) - len(documents)
    print(f" -> Removed {duplicates_removed} identical duplicate chunks!")
    print(f" -> Proceeding with {len(documents)} unique chunks.")
# ---------------------------------------------------------

    print("Initializing Embedding Model (BAAI/bge-small-en-v1.5)...")
    embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="BAAI/bge-small-en-v1.5"
    )

    print("Connecting to local ChromaDB...")
    client = chromadb.PersistentClient(path=str(DB_DIR))

    # Create or load the collection
    collection = client.get_or_create_collection(
        name="arxiv_papers",
        embedding_function=embed_fn
    )

    print("Preparing data for batch insertion...")
    ids = [doc["chunk_id"] for doc in documents]
    texts = [doc["text"] for doc in documents]
    metadatas = [{
        "source": doc["source_document"],
        "chunk_index": doc["chunk_index"],
        "human_readable_ref": doc.get("human_readable_ref", "unknown")
    } for doc in documents]

    # Batch Processing to prevent RAM overflow
    BATCH_SIZE = 100
    total_batches = (len(ids) // BATCH_SIZE) + 1

    print(f"Starting insertion in {total_batches} batches...")

    for i in range(0, len(ids), BATCH_SIZE):
        batch_ids = ids[i : i + BATCH_SIZE]
        batch_texts = texts[i : i + BATCH_SIZE]
        batch_metadatas = metadatas[i : i + BATCH_SIZE]
        
        current_batch = (i // BATCH_SIZE) + 1
        print(f" -> Processing batch {current_batch}/{total_batches}...")
        
        # Upsert inserts new records or updates existing ones if the ID matches
        collection.upsert(
            ids=batch_ids,
            documents=batch_texts,
            metadatas=batch_metadatas
        )

    print(f"\nSuccess! Database built and saved at: {DB_DIR}")

if __name__ == "__main__":
    build_vector_database()