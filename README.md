# RepoChatter Pro 💬

> **RAG-based code Q&A tool** — Clone any public GitHub repository, index it with function-aware chunking, and chat with the code using natural language.

![Python](https://img.shields.io/badge/Python-3.11+-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.109-green)
![Streamlit](https://img.shields.io/badge/Streamlit-1.31-red)
![License](https://img.shields.io/badge/License-MIT-yellow)

## ✨ Features

- 🔍 **Semantic Code Search** — Find relevant code using natural language queries
- 🧠 **AST-Aware Chunking** — Intelligent Python parsing for function/class-level retrieval
- 📝 **Precise Citations** — Every answer includes file paths, line numbers, and symbols
- 🚀 **Zero Cost** — Uses free-tier LLM APIs (Groq, HuggingFace, Together)
- 🐳 **Docker Ready** — One command deployment with docker-compose
- ✅ **CI/CD** — GitHub Actions for linting and testing

## 🏗️ Architecture

```
┌─────────────┐     ┌─────────────┐     ┌─────────────────┐
│  Streamlit  │────▶│   FastAPI   │────▶│    Services     │
│     UI      │◀────│     API     │◀────│  Ingest / Chat  │
└─────────────┘     └─────────────┘     └─────────────────┘
                                               │
                    ┌──────────────────────────┼──────────────────────────┐
                    │                          │                          │
              ┌─────▼─────┐            ┌───────▼───────┐          ┌───────▼───────┐
              │ Ingestion │            │   Retriever   │          │  LLM Client   │
              │ Pipeline  │            │  (FAISS+MMR)  │          │ (Groq/HF/etc) │
              └───────────┘            └───────────────┘          └───────────────┘
```

## 🚀 Quick Start

### Prerequisites

- Docker & Docker Compose
- A free API key from [Groq](https://console.groq.com/), [HuggingFace](https://huggingface.co/), or [Together AI](https://www.together.ai/)

### Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/HoussemSouari/repochatter.git
   cd repochatter
   ```

2. **Configure environment**
   ```bash
   cp .env.example .env
   # Edit .env and add your API key
   ```

3. **Run with Docker**
   ```bash
   docker-compose up --build
   ```

4. **Access the app**
   - 🖥️ **UI**: http://localhost:8501
   - 📚 **API Docs**: http://localhost:8000/docs

### Without Docker

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # or `venv\Scripts\activate` on Windows

# Install dependencies
pip install -r requirements.txt

# Start API server
uvicorn src.api.main:app --reload --port 8000

# In another terminal, start UI
streamlit run frontend/streamlit_app.py
```

## 📖 Usage

### 1. Ingest a Repository

Navigate to **Home** and enter a GitHub repository URL:

```
https://github.com/psf/requests
```

The system will:
- Clone the repository
- Filter and extract relevant files
- Chunk code using AST parsing (Python) or text splitting
- Generate embeddings with `e5-small-v2`
- Build a FAISS vector index

### 2. Chat with Code

Go to **Chat**, select your repository, and ask questions:

- "How does the authentication flow work?"
- "What is the purpose of the Session class?"
- "Show me how to make a POST request"

### 3. Browse Files

Use the **Files** page to explore the indexed repository and view source code.

## 🔧 Configuration

| Variable | Description | Default |
|----------|-------------|---------|
| `LLM_PROVIDER` | LLM provider (`groq`, `hf`, `together`) | `groq` |
| `GROQ_API_KEY` | Groq API key | - |
| `HF_API_TOKEN` | HuggingFace token | - |
| `TOGETHER_API_KEY` | Together AI key | - |
| `EMBEDDING_MODEL` | Embedding model | `intfloat/e5-small-v2` |
| `MAX_FILES` | Max files per repo | `300` |
| `MAX_MB` | Max repo size (MB) | `50` |
| `DEFAULT_TOP_K` | Default retrieval results | `8` |

## 🧪 Testing

```bash
# Run all tests
pytest tests -v

# Run with coverage
pytest tests --cov=src --cov-report=html

# Run linting
flake8 src tests
mypy src
```

## 📁 Project Structure

```
repochatter/
├── src/
│   ├── api/          # FastAPI endpoints
│   ├── core/         # Config & logging
│   ├── embeddings/   # Embedding generation
│   ├── ingestion/    # Repo download & chunking
│   ├── llm/          # LLM client & prompts
│   ├── retrieval/    # Vector search & MMR
│   ├── services/     # Business logic
│   └── storage/      # Data persistence
├── frontend/         # Streamlit UI
├── tests/            # Test suite
├── docker-compose.yml
├── Dockerfile
└── requirements.txt
```

## 🔌 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Health check |
| `GET` | `/repos` | List repositories |
| `POST` | `/repos/ingest` | Ingest new repo |
| `DELETE` | `/repos/{id}` | Delete repo |
| `POST` | `/chat` | Chat with repo |
| `GET` | `/repos/{id}/files` | Browse files |

See full API docs at `/docs` or `/redoc`.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing`)
5. Open a Pull Request

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

## 🙏 Acknowledgments

- [Sentence Transformers](https://www.sbert.net/) for embeddings
- [FAISS](https://faiss.ai/) for vector search
- [Groq](https://groq.com/) for fast inference
- [FastAPI](https://fastapi.tiangolo.com/) & [Streamlit](https://streamlit.io/) for the stack

---

**Built with ❤️ for the developer community**
