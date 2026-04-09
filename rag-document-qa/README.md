# 📚 RAG Document QA Chatbot

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://python.org)
[![LangChain](https://img.shields.io/badge/LangChain-0.3-green?logo=chainlink)](https://langchain.com)
[![FAISS](https://img.shields.io/badge/Vector%20Store-FAISS-orange)](https://github.com/facebookresearch/faiss)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-red?logo=streamlit)](https://streamlit.io)
[![License](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE)

A production-style **Retrieval-Augmented Generation (RAG)** chatbot that lets you upload documents and have intelligent multi-turn conversations with their content — powered by LangChain, FAISS, HuggingFace embeddings, and your choice of OpenAI or Google Gemini.

---

## ✨ Features

| Feature | Details |
|---|---|
| **Multi-format ingestion** | PDF, TXT, DOCX, Markdown |
| **Free embeddings** | `all-MiniLM-L6-v2` — no API key required |
| **Vector search** | FAISS with MMR for diverse retrieval |
| **Multi-turn memory** | Conversation history across follow-up questions |
| **Dual LLM support** | OpenAI GPT-4o-mini or Google Gemini 1.5 Flash |
| **Source citations** | Every answer shows the exact source chunk |
| **Duplicate detection** | SHA-256 hashing prevents re-indexing same files |
| **Persistent index** | FAISS index saved to disk across sessions |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        User (Streamlit UI)                  │
└───────────────────────────────┬─────────────────────────────┘
                                │  Question + Chat History
                                ▼
                   ┌────────────────────────┐
                   │  Condense Question LLM │  ← Rephrases follow-ups into
                   │  (standalone question) │    standalone questions
                   └────────────┬───────────┘
                                │
                                ▼
                   ┌────────────────────────┐
                   │    FAISS Retriever     │  ← MMR search (top-k chunks)
                   │   (vector similarity)  │
                   └────────────┬───────────┘
                                │  Retrieved context chunks
                                ▼
                   ┌────────────────────────┐
                   │   LLM (GPT / Gemini)   │  ← Grounded QA prompt
                   │   + System Prompt      │
                   └────────────┬───────────┘
                                │
                                ▼
                   ┌────────────────────────┐
                   │  Answer + Source Docs  │
                   └────────────────────────┘

Indexing Pipeline:
  Documents → Loader → Text Splitter → Embeddings → FAISS Index → Disk
```

---

## 📁 Project Structure

```
rag-document-qa/
├── app.py                    # Streamlit application (entry point)
├── requirements.txt          # All dependencies
├── env.example               # Environment variable template
├── .gitignore
│
├── src/                      # Core library
│   ├── config.py             # Centralised settings (reads .env)
│   ├── document_loader.py    # PDF / TXT / DOCX loading + chunking
│   ├── vector_store.py       # FAISS build / save / load / retrieve
│   ├── llm_factory.py        # LLM provider factory (OpenAI / Gemini)
│   ├── rag_pipeline.py       # ConversationalRetrievalChain + prompts
│   └── utils.py              # Hash, stats, formatting helpers
│
├── tests/                    # Unit tests (pytest)
│   └── test_document_loader.py
│
└── data/
    ├── sample_docs/          # Sample documents for testing
    │   └── sample.txt
    ├── uploads/              # Runtime upload cache (gitignored)
    └── vectorstore/          # Persisted FAISS index (gitignored)
```

---

## 🚀 Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/mirthiya/rag-document-qa.git
cd rag-document-qa
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

```bash
cp env.example .env
```

Edit `.env` and add your API key:

```env
# Choose your LLM provider
LLM_PROVIDER=openai             # or "gemini"
OPENAI_API_KEY=sk-...           # if using OpenAI
GOOGLE_API_KEY=AIza...          # if using Gemini
```

> 💡 **The embedding model (`all-MiniLM-L6-v2`) is free and runs locally.
> You only need an API key for the LLM (answer generation step).**

### 5. Run the app

```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser.

---

## 🖥️ Usage

1. **Upload documents** in the sidebar (PDF, TXT, or DOCX).
2. Click **Index Documents** — this embeds your files into FAISS.
3. **Type a question** in the chat input at the bottom.
4. The chatbot retrieves relevant chunks and generates a grounded answer.
5. Click **View Sources** to see exactly which document passages were used.
6. Ask follow-up questions — the chatbot remembers your conversation.

---

## 🧪 Running Tests

```bash
pytest tests/ -v
```

---

## ⚙️ Configuration Reference

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `openai` | `openai` or `gemini` |
| `OPENAI_MODEL` | `gpt-4o-mini` | Any OpenAI chat model |
| `GEMINI_MODEL` | `gemini-1.5-flash` | Any Gemini model |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Any sentence-transformers model |
| `CHUNK_SIZE` | `1000` | Characters per chunk |
| `CHUNK_OVERLAP` | `200` | Overlap between consecutive chunks |
| `RETRIEVER_TOP_K` | `4` | Chunks retrieved per query |

---

## 🔧 Tech Stack

| Layer | Technology |
|---|---|
| **Framework** | LangChain 0.3 |
| **Vector Store** | FAISS (Facebook AI Similarity Search) |
| **Embeddings** | HuggingFace `all-MiniLM-L6-v2` |
| **LLM** | OpenAI GPT-4o-mini / Google Gemini 1.5 Flash |
| **UI** | Streamlit |
| **Memory** | `ConversationBufferWindowMemory` |
| **Retrieval** | Maximal Marginal Relevance (MMR) |

---

## 🗺️ Roadmap

- [ ] LangGraph agent with multi-hop reasoning
- [ ] Pinecone / Chroma cloud vector store support
- [ ] Web URL ingestion (BeautifulSoup loader)
- [ ] Streaming token output in UI
- [ ] Docker deployment

---

## 👤 Author

**Mirthiya Vijayaraghavan**
Pre-final year M.Sc. Data Science — Amrita Vishwa Vidyapeetham

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue?logo=linkedin)](https://linkedin.com/in/mirthiya)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-black?logo=github)](https://github.com/mirthiya)

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
