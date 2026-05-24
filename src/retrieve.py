import os
import json
import re
from pathlib import Path
import chromadb
from chromadb.utils import embedding_functions
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
import google.generativeai as genai
from dotenv import load_dotenv
load_dotenv()

# =========================================================
# GLOBAL CONSTANTS & HELPERS
# =========================================================
BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE_DIR / "data" / "processed_chunks.json"
DB_DIR = BASE_DIR / "data" / "chroma_db"
STOP_WORDS = {"what", "are", "the", "of", "to", "in", "and", "is", "for", "a", "an", "this", "that", "it", "on", "with", "as", "by", "according", "main"}

def clean_text(text):
    """Strips punctuation and stop words for BM25 optimization."""
    clean = re.sub(r'[^\w\s]', '', text.lower())
    return [word for word in clean.split() if word not in STOP_WORDS]

# =========================================================
# MODULE 1: HYBRID RETRIEVAL
# =========================================================
def execute_hybrid_search(query, bm25, collection, documents, top_k=10):
    """Executes Keyword and Vector searches, then fuses them with RRF."""
    print(" -> Executing Hybrid Search...")
    
    # Sparse Search (BM25)
    bm25_scores = bm25.get_scores(clean_text(query))
    bm25_ranked = [(score, documents[i]["chunk_id"]) for i, score in enumerate(bm25_scores) if score > 0]
    bm25_ranked.sort(key=lambda x: x[0], reverse=True)
    bm25_top = [doc_id for score, doc_id in bm25_ranked[:20]]

    # Dense Search (ChromaDB)
    chroma_results = collection.query(query_texts=[query], n_results=20)
    chroma_top = chroma_results["ids"][0]

    # Reciprocal Rank Fusion (RRF)
    k = 60 
    rrf_scores = {}
    for rank, doc_id in enumerate(bm25_top):
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (1 / (k + rank + 1))
    for rank, doc_id in enumerate(chroma_top):
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (1 / (k + rank + 1))

    fused_ids = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)
    return fused_ids[:top_k]

# =========================================================
# MODULE 2: CROSS-ENCODER RE-RANKING
# =========================================================
def execute_reranking(query, candidate_ids, doc_lookup, reranker, top_k=3):
    """Uses a Cross-Encoder to deeply analyze the logical relationship of the chunks."""
    print(" -> Cross-Encoder is analyzing candidate chunks...")
    
    cross_input = [[query, doc_lookup[doc_id]["text"]] for doc_id in candidate_ids]
    rerank_scores = reranker.predict(cross_input)
    
    reranked_results = sorted(zip(rerank_scores, candidate_ids), key=lambda x: x[0], reverse=True)
    return [doc_id for score, doc_id in reranked_results[:top_k]]

# =========================================================
# MODULE 3: GENERATION
# =========================================================
def generate_answer(query, final_ids, doc_lookup, llm):
    """Compiles the context and queries the LLM for a hallucination-free answer."""
    print(" -> Compiling context and querying Gemini API...\n")
    
    context_blocks = []
    sources_used = set()
    
    for doc_id in final_ids:
        chunk = doc_lookup[doc_id]
        context_blocks.append(chunk["text"])
        sources_used.add(chunk["source_document"])
        
    compiled_context = "\n\n---\n\n".join(context_blocks)

    prompt = f"""
    You are an expert AI research assistant. Your task is to answer the user's question based strictly on the provided Context. 
    
    RULES:
    1. Do not use outside knowledge. If the answer is not in the context, say "I cannot answer this based on the provided documents."
    2. Be concise, direct, and professional.
    3. Synthesize the information intelligently.

    CONTEXT:
    {compiled_context}

    USER QUESTION: 
    {query}
    """

    response = llm.generate_content(prompt)
    return response.text, sources_used

# =========================================================
# THE ORCHESTRATOR
# =========================================================
def run_modular_pipeline(query: str):
    print("Initializing Database and Models (This happens once)...")
    
    # 1. Load Data
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        documents = json.load(f)
    doc_lookup = {doc["chunk_id"]: doc for doc in documents}

    # 2. Setup Gemini
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable not set!")
    genai.configure(api_key=api_key)
    llm = genai.GenerativeModel('gemini-2.5-flash')

    # 3. Setup Engines
    tokenized_corpus = [clean_text(doc["text"]) for doc in documents]
    bm25 = BM25Okapi(tokenized_corpus)

    embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="BAAI/bge-small-en-v1.5")
    client = chromadb.PersistentClient(path=str(DB_DIR))
    collection = client.get_collection(name="arxiv_papers", embedding_function=embed_fn)

    reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

    print(f"\n{'-'*50}\nUSER QUERY: '{query}'\n{'-'*50}")

    # The Pipeline Flow
    top_10_candidates = execute_hybrid_search(query, bm25, collection, documents, top_k=10)
    top_3_finalists = execute_reranking(query, top_10_candidates, doc_lookup, reranker, top_k=3)
    answer, sources = generate_answer(query, top_3_finalists, doc_lookup, llm)

    print("🤖 AI RESPONSE:")
    print(answer)
    print(f"\n📚 Sources Cited: {', '.join(sources)}")
    print("-" * 50)

if __name__ == "__main__":
    run_modular_pipeline("What is MOVA and explain its working in easy words?")