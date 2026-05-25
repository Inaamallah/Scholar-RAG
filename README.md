# 🎓 Scholar RAG

An enterprise-grade, hallucination-free Retrieval-Augmented Generation (RAG) engine designed to search, synthesize, and cite complex academic research papers. 

Unlike naive RAG implementations, Scholar RAG utilizes a multi-stage intelligence pipeline to eliminate "vocabulary mismatch" and "lost-in-the-middle" hallucinations, guaranteeing that the AI strictly grounds its answers in the provided documents.

---

## 🏗️ System Architecture

This project abandons the standard tutorial approach in favor of a robust, 5-stage production architecture:

1. **Native Byte-Code Ingestion:** Bypasses heavy Vision ML models to instantly extract clean markdown from ArXiv PDFs using `pymupdf4llm`, chunking data with cryptographic MD5 hashing for flawless deduplication.
2. **Hybrid Search Retrieval (The Wide Net):** Routes queries through two independent search engines simultaneously:
   * **Dense Search (ChromaDB + bge-small-en-v1.5):** Captures semantic meaning and conceptual intent.
   * **Sparse Search (BM25):** Executes exact-keyword matching (stripping stop-words) to capture specific nouns and acronyms.
3. **Reciprocal Rank Fusion (The Judge):** Mathematically merges the disparate scoring systems of BM25 and ChromaDB based on leaderboard rank consensus to extract the Top 10 unified candidates.
4. **Cross-Encoder Re-ranking (The Scalpel):** Passes the top candidates through a heavy MS-MARCO neural network to deeply analyze the logical relationship between the prompt and the text, isolating the absolute, flawless Top 3 chunks.
5. **Strict Generation (The Brain):** Injects the pristine context chunks into a rigorously prompted Gemini 1.5 Flash LLM, forcing the AI to either cite the text exactly or gracefully refuse to answer.

---

## 📂 Project Structure

```text
Scholar-RAG/
├── data/
│   ├── chroma_db/            # Persistent local SQLite vector database
│   ├── processed_chunks.json # Serialized chunk data for exact-match retrieval
│   └── raw/                  # Source PDFs (ArXiv papers)
├── src/
│   ├── __init__.py
│   ├── ingest.py             # PDF extraction and MD5 hashing logic
│   ├── embed.py              # ChromaDB vectorization pipeline
│   └── retrieve.py           # Hybrid search and generative logic
├── app.py                    # Streamlit web application frontend
├── requirements.txt          # Production dependencies
└── .gitignore                

```

---

## 🚀 Local Installation & Setup

**Prerequisites:** * Python 3.11 or 3.12 (Highly recommended to avoid C++ build tool errors).

* A free [Gemini API Key](https://aistudio.google.com/app/apikey).

**1. Clone the repository**

```bash
git clone [https://github.com/Inaamallah/Scholar-RAG.git](https://github.com/Inaamallah/Scholar-RAG.git)
cd Scholar-RAG

```

**2. Create and activate a virtual environment**

```bash
# Windows
python -m venv env
.\env\Scripts\activate

# macOS/Linux
python3 -m venv env
source env/bin/activate

```

**3. Install dependencies**

```bash
pip install -r requirements.txt

```

**4. Run the Web Application**

```bash
streamlit run app.py

```

*Note: You will be prompted to enter your Gemini API key directly into the application's secure sidebar.*

---

## ☁️ Deployment Notes (Streamlit Community Cloud)

This application is configured for deployment on Streamlit Community Cloud.

* **The Cold Start:** Because this is hosted on a free cloud tier, the server spins down during inactivity. Upon initial wake-up, the server must download the `bge-small-en-v1.5` and `ms-marco` models directly from HuggingFace into memory. This initial boot process takes roughly 60-90 seconds.
* **Caching:** The heavy machine learning models and database connections are wrapped in `@st.cache_resource`, ensuring that all subsequent user queries execute in under 3 seconds.
* **NumPy Shield:** The application utilizes a strictly pinned `requirements.txt` to ensure compatibility between ChromaDB `0.5.x` and the NumPy 2.0 release architecture.

---

## 🛠️ Technology Stack

* **Frontend:** Streamlit
* **Vector Database:** ChromaDB
* **Dense Embeddings:** `BAAI/bge-small-en-v1.5` (via Sentence-Transformers)
* **Sparse Indexing:** `rank-bm25` (Okapi)
* **Cross-Encoder:** `cross-encoder/ms-marco-MiniLM-L-6-v2`
* **LLM Generation:** Google Gemini 1.5 Flash API
* **PDF Extraction:** `pymupdf4llm`

---

*Built by Inaamallah Sarfraz.*

```

```
