import json
from pathlib import Path

import chromadb
import google.generativeai as genai
import streamlit as st
from chromadb.utils import embedding_functions
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from src.retrieve import clean_text, execute_hybrid_search, execute_reranking, generate_answer

# --- CONSTANTS ---
BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "data" / "processed_chunks.json"
DB_DIR = BASE_DIR / "data" / "chroma_db"
COLLECTION_NAME = "arxiv_papers"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
GENERATION_MODEL = "gemini-2.5-flash"

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Scholar's RAG",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CUSTOM CSS FOR BEAUTIFICATION ---
st.markdown("""
<style>
    /* Gradient Title */
    .title-gradient {
        background: -webkit-linear-gradient(45deg, #ff6b6b, #4a90e2, #9b59b6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 4.5rem;
        font-weight: 800;
        text-align: center;
        padding-bottom: 10px;
        margin-top: -40px;
    }
    
    /* Subtitle styling */
    .subtitle {
        text-align: center;
        font-size: 1.2rem;
        color: #888888;
        margin-bottom: 40px;
        font-weight: 400;
    }
    
    /* Center the main search container */
    .stTextInput > div > div > input {
        border-radius: 20px;
        padding: 15px;
        font-size: 1.1rem;
    }
</style>
""", unsafe_allow_html=True)


# --- CACHED RESOURCES ---
@st.cache_resource(show_spinner=False)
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

    st.caption("📚 **Sources cited:** " + ", ".join(sorted(source_names)))

    with st.expander("🔍 View exact source context chunks"):
        for doc_id in final_ids:
            chunk = doc_lookup[doc_id]
            st.markdown(f"**{chunk['source_document']}**")
            st.caption(chunk.get("human_readable_ref", doc_id))
            st.info(chunk["text"])


# --- SIDEBAR CONFIGURATION ---
with st.sidebar:
    st.header("⚙️ Configuration")
    st.markdown("To use this application, you must provide your own Gemini API key.")
    
    user_api_key = st.text_input(
        "Gemini API Key", 
        type="password", 
        placeholder="AIzaSy...",
        help="Your key is not stored and clears when you refresh the page."
    )
    
    st.markdown("[Get a free API key here](https://aistudio.google.com/app/apikey)")
    
    st.divider()
    st.caption("Built with ChromaDB, BM25, and Streamlit.")


# --- MAIN UI ---
st.markdown('<div class="title-gradient">Scholar\'s RAG</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">An enterprise-grade, hallucination-free research engine.</div>', unsafe_allow_html=True)

# 1. Create a temporary placeholder on the screen
loading_placeholder = st.empty()

# 2. Inject a prominent, friendly waiting message into that placeholder
with loading_placeholder.container():
    st.info("""
    👋 **Welcome to Scholar RAG!** Because this is hosted on a free cloud tier, the server goes to sleep when not in use. 
    It is currently **downloading the AI models** into memory. 
    
    *This usually takes about 60 to 90 seconds. Hang tight!* ☕
    """)

# 3. Load heavy resources (The app will pause here while it downloads)
try:
    resources = load_retrieval_resources()
except FileNotFoundError:
    st.error("🚨 Critical Error: Could not find `data/processed_chunks.json`. Make sure you have run the ingestion pipeline before deploying.")
    st.stop()
except Exception as exc:
    st.error(f"🚨 Unable to load retrieval resources: {exc}")
    st.stop()

# 4. The millisecond the loading finishes, completely delete the warning message
loading_placeholder.empty()


# Search Interface
col1, col2, col3 = st.columns([1, 6, 1]) # Use columns to center the search bar visually

with col2:
    query = st.text_input(
        "Research Question",
        placeholder="e.g., What is MOVA and how does it differ from traditional methods?",
        label_visibility="collapsed"
    )
    
    # Center the button
    c1, c2, c3 = st.columns([2, 1, 2])
    with c2:
        search_clicked = st.button("🔍 Search Papers", type="primary", use_container_width=True)

# --- EXECUTION LOGIC ---
if search_clicked:
    if not user_api_key:
        st.warning("⚠️ Please enter your Gemini API Key in the sidebar to run a query.")
        st.stop()
        
    if not query.strip():
        st.warning("⚠️ Please enter a question to search.")
        st.stop()

    st.divider()
    
    try:
        # Phase 1: Hybrid Search
        with st.spinner("🕵️‍♂️ **Phase 1:** Retrieving candidate chunks with Hybrid Search (BM25 + Chroma)..."):
            candidate_ids = execute_hybrid_search(
                query=query,
                bm25=resources["bm25"],
                collection=resources["collection"],
                documents=resources["documents"],
                top_k=10,
            )

        if not candidate_ids:
            st.info("No relevant chunks were found for this query in the database.")
            st.stop()

        # Phase 2: Cross-Encoder Re-ranking
        with st.spinner("⚖️ **Phase 2:** Re-ranking top candidates using MS-MARCO Cross-Encoder..."):
            final_ids = execute_reranking(
                query=query,
                candidate_ids=candidate_ids,
                doc_lookup=resources["doc_lookup"],
                reranker=resources["reranker"],
                top_k=3,
            )

        # Phase 3: Generation
        with st.spinner("🧠 **Phase 3:** Synthesizing grounded answer with Gemini 1.5 Flash..."):
            llm = load_gemini_model(user_api_key)
            answer, sources = generate_answer(
                query=query,
                final_ids=final_ids,
                doc_lookup=resources["doc_lookup"],
                llm=llm,
            )

        # Output Results
        st.markdown("### 🤖 Answer")
        st.write(answer)

        st.markdown("---")
        render_sources(sources, final_ids, resources["doc_lookup"])

    except Exception as exc:
        st.error(f"❌ Search pipeline failed: {exc}")