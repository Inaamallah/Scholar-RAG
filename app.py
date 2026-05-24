import json
from pathlib import Path

import chromadb
import google.generativeai as genai
import streamlit as st
from chromadb.utils import embedding_functions
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from src.retrieve import clean_text, execute_hybrid_search, execute_reranking, generate_answer


BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "data" / "processed_chunks.json"
DB_DIR = BASE_DIR / "data" / "chroma_db"
COLLECTION_NAME = "arxiv_papers"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
GENERATION_MODEL = "gemini-2.5-flash"


st.set_page_config(
    page_title="Research RAG Assistant",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading retrieval indexes and models...")
def load_retrieval_resources():
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        documents = json.load(f)

    doc_lookup = {doc["chunk_id"]: doc for doc in documents}
    tokenized_corpus = [clean_text(doc["text"]) for doc in documents]
    bm25 = BM25Okapi(tokenized_corpus)

    embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL
    )
    chroma_client = chromadb.PersistentClient(path=str(DB_DIR))
    collection = chroma_client.get_collection(
        name=COLLECTION_NAME,
        embedding_function=embed_fn,
    )

    reranker = CrossEncoder(RERANKER_MODEL)

    return {
        "documents": documents,
        "doc_lookup": doc_lookup,
        "bm25": bm25,
        "chroma_client": chroma_client,
        "collection": collection,
        "embed_fn": embed_fn,
        "reranker": reranker,
    }


def load_gemini_model(api_key: str):
    genai.configure(api_key=api_key)
    return genai.GenerativeModel(GENERATION_MODEL)


def render_sources(source_names, final_ids, doc_lookup):
    if not source_names:
        st.caption("No sources were returned.")
        return

    st.caption("Sources cited: " + ", ".join(sorted(source_names)))

    with st.expander("View retrieved source chunks"):
        for doc_id in final_ids:
            chunk = doc_lookup[doc_id]
            st.markdown(f"**{chunk['source_document']}**")
            st.caption(chunk.get("human_readable_ref", doc_id))
            st.write(chunk["text"])


st.title("Research RAG Assistant")
st.write("Ask a question across the indexed research papers.")

try:
    api_key = st.secrets.get("GEMINI_API_KEY")
except Exception:
    api_key = None

if not api_key:
    st.warning(
        "GEMINI_API_KEY is missing from Streamlit secrets. Add it before running generation."
    )

try:
    resources = load_retrieval_resources()
except FileNotFoundError:
    st.error("Could not find data/processed_chunks.json. Run ingestion before deploying.")
    st.stop()
except Exception as exc:
    st.error(f"Unable to load retrieval resources: {exc}")
    st.stop()

query = st.text_input(
    "Question",
    placeholder="What is MOVA and how does it work?",
)
search_clicked = st.button(
    "Search",
    type="primary",
    disabled=not bool(api_key),
)

if search_clicked:
    if not query.strip():
        st.warning("Enter a question first.")
        st.stop()

    try:
        with st.spinner("Retrieving candidate chunks with hybrid search..."):
            candidate_ids = execute_hybrid_search(
                query=query,
                bm25=resources["bm25"],
                collection=resources["collection"],
                documents=resources["documents"],
                top_k=10,
            )

        if not candidate_ids:
            st.info("No relevant chunks were found for this query.")
            st.stop()

        with st.spinner("Re-ranking candidate chunks with the cross-encoder..."):
            final_ids = execute_reranking(
                query=query,
                candidate_ids=candidate_ids,
                doc_lookup=resources["doc_lookup"],
                reranker=resources["reranker"],
                top_k=3,
            )

        with st.spinner("Generating a grounded answer with Gemini..."):
            llm = load_gemini_model(api_key)
            answer, sources = generate_answer(
                query=query,
                final_ids=final_ids,
                doc_lookup=resources["doc_lookup"],
                llm=llm,
            )

        st.subheader("Answer")
        st.markdown(answer)

        st.subheader("Citations")
        render_sources(sources, final_ids, resources["doc_lookup"])

    except Exception as exc:
        st.error(f"Search failed: {exc}")
