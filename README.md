# 🍕 Local RAG Agent: Intelligent Restaurant Review Q&A System

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-0.3-green.svg)](https://python.langchain.com/)
[![Ollama](https://img.shields.io/badge/Ollama-LLaMA%203.2-orange.svg)](https://ollama.com/)
[![ChromaDB](https://img.shields.io/badge/VectorDB-ChromaDB-purple.svg)](https://www.trychroma.com/)
[![Gradio](https://img.shields.io/badge/UI-Gradio-red.svg)](https://gradio.app/)

A high-performance, **100% offline Retrieval-Augmented Generation (RAG) system** engineered to parse, index, and query dataset reviews locally. Powered by **Ollama**, **LLaMA 3.2**, **ChromaDB**, and **LangChain**, with both an interactive **Gradio UI** and a **CLI terminal interface**.

---

## 🌟 Key Features

- 🔒 **100% Local & Offline**: All embedding generation and LLM inferences happen locally—zero API keys, privacy-first, zero internet dependency.
- ⚡ **Optimized Retrieval (MMR)**: Uses Maximum Marginal Relevance (MMR) in ChromaDB to retrieve diverse, highly relevant review chunks.
- 🧠 **Multi-Model Support**: Easily switch between `LLaMA 3.2 (1B/3B)`, `Gemma`, `DeepSeek-R1`, and `Mistral`.
- 🎨 **Interactive Gradio Web UI**: Modern, accessible chat dashboard complete with metric timers, response time trackers, and conversation history.
- 💻 **CLI Mode**: Fast, lightweight command-line interface for rapid experimentation.
- 📊 **Performance Diagnostics**: Built-in benchmark utilities to profile retrieval latency, context assembly time, and generation speeds.

---

## 🏗️ Architecture Overview

The system processes restaurant review datasets and answers user queries via a RAG pipeline:

```mermaid
flowchart TD
    A[📄 CSV Dataset] --> B[⚙️ Document Processing & Metadata Extraction]
    B --> C[🔤 Ollama Embeddings]
    C --> D[(💾 ChromaDB Vector Database)]
    E[👤 User Query] --> F[🔍 MMR Vector Retriever]
    D --> F
    F --> G[📝 Context Assembler]
    G --> H[🤖 LLaMA 3.2 via Ollama]
    E --> H
    H --> I[✨ Context-Aware Response]
```

---

## 📂 Project Directory Structure

```text
localRAGagent/
├── data/
│   └── realistic_restaurant_reviews.csv   # Dataset file
├── src/
│   ├── config.py                          # Global configuration settings & templates
│   ├── debug_chroma.py                    # ChromaDB vector store inspector
│   ├── gradio_app.py                      # Interactive Gradio Web UI
│   ├── main.py                            # CLI terminal execution entrypoint
│   ├── perf_diagnostics.py                # Performance benchmarking & profiler
│   ├── rag_agent.py                       # Core RAG Agent class & chain builder
│   └── vector_config.py                   # Vector store initialization & embedding pipeline
├── debug_file_structure.py                # File structure health checker
├── main.py                                # Root entrypoint script
├── pyproject.toml                         # Project metadata and dependencies
├── requirements.txt                       # Standard Pip dependencies file
└── README.md                              # Detailed project documentation
```

---

## 🛠️ Prerequisites

Before getting started, ensure you have the following installed:

1. **Python 3.11+**
2. **Ollama**: Download and install from [ollama.com](https://ollama.com/)
3. **LLaMA 3.2 Model & Embeddings**:
   ```bash
   # Pull the lightweight LLaMA 3.2 model
   ollama pull llama3.2:1b

   # Pull the default embedding model
   ollama pull mxbai-embed-large
   ```

---

## 🚀 Installation & Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/aman3579/localRAGagent.git
cd localRAGagent
```

### 2. Set Up Virtual Environment

#### Option A: Using `uv` (Recommended)
```bash
uv venv .venv
source .venv/bin/activate    # On Linux/macOS
# or: .venv\Scripts\activate # On Windows

uv pip install -r requirements.txt
```

#### Option B: Standard `venv`
```bash
python -m venv .venv
source .venv/bin/activate    # On Linux/macOS
# or: .venv\Scripts\activate # On Windows

pip install -r requirements.txt
```

---

## 💻 Running the Application

Make sure the Ollama service is active on your system before running the scripts.

### 🌐 1. Launch Gradio Web Interface
```bash
python src/gradio_app.py
```
Open your browser at `http://localhost:7860` to access the interactive web app.

### 🖥️ 2. Run CLI Terminal Interface
```bash
python main.py
```
Or directly:
```bash
python src/main.py
```

### 📊 3. Run Performance Diagnostics
```bash
python src/perf_diagnostics.py
```

---

## ⚙️ Configuration

Project settings are centralized in `src/config.py`:

| Parameter | Default Value | Description |
|---|---|---|
| `EMBEDDING_MODEL` | `mxbai-embed-large` | Ollama embedding model |
| `models['llama1b']` | `llama3.2:1b` | Primary LLM model tag |
| `retrieval_settings['k']` | `3` | Top-K documents returned by retriever |
| `retrieval_settings['lambda_mult']` | `0.7` | MMR diversity factor |
| `vector_store_settings['collection_name']` | `restaurant_reviews` | Chroma collection name |

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for details.
