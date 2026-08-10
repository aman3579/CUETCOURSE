# 🍕 Local RAG Agent: Intelligent Restaurant Review Q&A System

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-0.3-green.svg)](https://python.langchain.com/)
[![ChromaDB](https://img.shields.io/badge/VectorDB-ChromaDB-purple.svg)](https://www.trychroma.com/)
[![Gradio](https://img.shields.io/badge/UI-Gradio-red.svg)](https://gradio.app/)
[![Anti--Freeze](https://img.shields.io/badge/Performance-Anti--Freeze%20Protected-brightgreen.svg)]()

A high-performance, **100% offline Retrieval-Augmented Generation (RAG) system** engineered to parse, index, and query restaurant review datasets locally. Engineered with **Anti-Freeze Hardware Safeguards** so that your laptop runs cool, smooth, and fast without high-RAM lockups or CPU freezes.

---

## 🌟 Key Features

- 🔒 **100% Local & Offline**: All embedding generation, vector search, and inferences happen locally with zero internet dependency and zero API keys.
- 🛡️ **Anti-Freeze Hardware Protection**:
  - **Dynamic CPU Thread Capping**: Limits thread consumption to 50% CPU cores, reserving headroom for Windows OS, DWM, and your browser.
  - **Memory-Safe Quantization**: Configured for lightweight models (`llama3.2:1b`, `qwen2.5:0.5b`) with compact context windows (`num_ctx: 2048`) to eliminate RAM thrashing.
  - **OpenMP Collision Guard**: Automatic `KMP_DUPLICATE_LIB_OK=TRUE` handler to prevent fatal runtime aborts.
  - **Batch Ingestion & Garbage Collection**: Embeds documents in small batches of 20 with explicit garbage collection.
- ⚡ **Real-Time Token Streaming**: Real-time token delivery in both Gradio Web UI and CLI terminal.
- 🔍 **Optimized MMR Retrieval**: Uses Maximum Marginal Relevance (MMR) in ChromaDB to retrieve diverse, top-rated review chunks.
- 📁 **Multi-Format Ingestion**: Query restaurant reviews (`CSV`) or upload custom documents (`PDF`, `CSV`, `TXT`) directly in the Web UI.
- 📊 **Live Hardware Telemetry**: Real-time monitoring of RAM usage %, CPU %, vector store counts, and latency breakdown.

---

## 🏗️ Architecture Overview

```mermaid
flowchart TD
    A[📄 Review Dataset / CSV / PDF] --> B[⚙️ Anti-Freeze Batch Ingestion]
    B --> C[🔤 Embeddings Engine]
    C --> D[(💾 Persistent ChromaDB Store)]
    E[👤 User Culinary Query] --> F[🔍 MMR Vector Retriever]
    D --> F
    F --> G[📝 Bounded Context Assembler]
    G --> H[🤖 RAG Streaming Agent]
    E --> H
    H --> I[✨ Live Real-Time Response Stream]
```

---

## 📂 Project Directory Structure

```text
local-rag-agent/
├── data/
│   ├── realistic_restaurant_reviews.csv   # 50+ Restaurant & Pizza reviews dataset
│   └── chroma_db/                         # Persistent Chroma vector store
├── src/
│   ├── config.py                          # Anti-freeze hardware settings & model catalog
│   ├── debug_chroma.py                    # ChromaDB vector store inspector
│   ├── gradio_app.py                      # Interactive Gradio Web UI with telemetry
│   ├── main.py                            # CLI terminal execution entrypoint
│   ├── perf_diagnostics.py                # Hardware profiler & latency benchmark suite
│   ├── rag_agent.py                       # Streaming RAG Agent & LCEL chain
│   └── vector_config.py                   # Vector store initialization & PDF/CSV loader
├── debug_file_structure.py                # File structure health checker
├── main.py                                # Root entrypoint script
├── pyproject.toml                         # Project metadata
├── requirements.txt                       # Python dependencies
└── README.md                              # Project documentation
```

---

## 🛠️ Quick Start & Running the Project

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Verify System Health & Dataset

```bash
python debug_file_structure.py
python src/debug_chroma.py
```

### 3. Launch Interactive Gradio Web UI

```bash
python src/gradio_app.py
```
Open your browser at **`http://127.0.0.1:7860`** to access the dashboard.

### 4. Run CLI Terminal Interface

```bash
python main.py
```

### 5. Run Performance & Anti-Freeze Diagnostics

```bash
python src/perf_diagnostics.py
```

---

## ⚙️ Hardware Settings & Model Customization

Edit `src/config.py` to customize models and resource limits:

| Parameter | Default Value | Description |
|---|---|---|
| `DEFAULT_MODEL` | `llama3.2:1b` | Default lightweight LLM (~1.2GB RAM) |
| `SAFE_CPU_THREADS` | `4` (50% cores) | CPU thread limit to prevent freeze |
| `num_ctx` | `2048` | Context window size |
| `retrieval_settings['k']` | `3` | Top-K documents returned by retriever |
| `retrieval_settings['lambda_mult']` | `0.7` | MMR diversity factor |

---

## 📄 License

Distributed under the MIT License.
