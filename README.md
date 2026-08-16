# Enterprise Multimodal RAG Pipeline

An enterprise-grade, low-latency **Multimodal RAG (Retrieval-Augmented Generation) Pipeline** designed using **FastAPI**, **PostgreSQL (pgvector)**, and **Groq (Llama 3.3)** to ingest, process, and query complex PDF structures (including tabular matrices and visual assets) without context fragmentation.

## 🏗️ Core Architecture Pattern: Multi-Vector Retrieval
Standard chunking strategies fail on dense document elements like Markdown tables or diagram summaries because vector coordinates get diluted across hundreds of tokens. This application solves that limitation by implementing a **Parent-Child multi-vector storage schema**:

1. **Child Vector Index Space (`child_vector_summaries`)**: Generates lightweight, high-density 384-dimensional embeddings (via `sentence-transformers`) over element summaries. This space is built exclusively for fast, accurate semantic searches.
2. **Parent Document Vault Space (`parent_documents`)**: Houses the raw, high-fidelity source content (complete text strings, layout blocks, and raw table configurations) mapped back directly to child entries using a foreign key.

When a query is run, the engine computes similarity scores over the summary vectors, resolves the reference back to the original high-fidelity parent payload, and injects that pristine table context straight into **Groq's Llama-3.3-70b inference model** for an accurate calculation output.

## 🚀 Technology Stack
* **Backend API Framework**: FastAPI
* **Vector Database Engine**: PostgreSQL + pgvector Extension
* **Semantic Vectorizer**: SentenceTransformers (`all-MiniLM-L6-v2`)
* **LLM Engine Inference Router**: Groq API (`openai/gpt-oss-120b` compatible layer)
* **Frontend UI Dashboard**: Streamlit (Pure Python)

## 🛠️ Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd multimodel-rag
   ```

2. **Set up a Virtual Environment and install requirements:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

3. **Launch the Application Services:**
   Open two separate terminal windows inside your environment:
   ```bash
   # Terminal 1: Start Backend Nodes
   uvicorn main:app --reload

   # Terminal 2: Start Streamlit Frontend
   streamlit run frontend.py
   ```
