# config.py - Centralized configuration with hardware anti-freeze safeguards
import os
import sys
import multiprocessing

# Ensure UTF-8 console output on Windows
if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass
if sys.stderr and hasattr(sys.stderr, 'reconfigure'):
    try:
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

# ==============================================================================
# 🛡️ HARDWARE SAFEGUARDS & ANTI-FREEZE ENVIRONMENT
# ==============================================================================
# Prevent OpenMP runtime collision crashes on Windows
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Dynamically calculate safe CPU thread limit (reserving 50% CPU for OS/Browser)
TOTAL_CPU_CORES = multiprocessing.cpu_count() or 4
SAFE_CPU_THREADS = max(1, min(4, TOTAL_CPU_CORES // 2))

os.environ["OMP_NUM_THREADS"] = str(SAFE_CPU_THREADS)
os.environ["MKL_NUM_THREADS"] = str(SAFE_CPU_THREADS)
os.environ["OPENBLAS_NUM_THREADS"] = str(SAFE_CPU_THREADS)
os.environ["VECLIB_MAXIMUM_THREADS"] = str(SAFE_CPU_THREADS)
os.environ["NUMEXPR_NUM_THREADS"] = str(SAFE_CPU_THREADS)

# ==============================================================================
# 📂 PATH RESOLUTION (Absolute Paths)
# ==============================================================================
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SRC_DIR, ".."))
DATA_PATH = os.path.join(PROJECT_ROOT, "data")
CSV_FILE = os.path.join(DATA_PATH, "realistic_restaurant_reviews.csv")

# Ensure data directory exists
os.makedirs(DATA_PATH, exist_ok=True)

# ==============================================================================
# 🤖 MODEL CATALOG (With RAM footprint recommendations)
# ==============================================================================
models = {
    "llama1b": "llama3.2:1b",       # ~1.2 GB RAM (Recommended for 8GB systems)
    "qwen0.5b": "qwen2.5:0.5b",     # ~400 MB RAM (Ultra-lightweight / Lowest RAM)
    "qwen1.5b": "qwen2.5:1.5b",     # ~1.1 GB RAM (Fast reasoning)
    "llama3b": "llama3.2:3b",       # ~2.5 GB RAM
    "gemma": "gemma:2b",            # ~1.8 GB RAM
    "deepseek": "deepseek-r1:1.5b", # ~1.5 GB RAM (Reasoning)
    "mistral": "mistral:7b"         # ~5.0 GB RAM (Requires 16GB+ RAM)
}

DEFAULT_MODEL_KEY = "llama1b"
DEFAULT_MODEL = models[DEFAULT_MODEL_KEY]

# ==============================================================================
# 🔤 EMBEDDING MODELS
# ==============================================================================
EMBEDDING_MODELS = {
    "fast": "all-minilm:33m",       # ~50 MB RAM (Ultra-fast)
    "base": "nomic-embed-text",     # ~270 MB RAM (Balanced quality)
    "large": "mxbai-embed-large"    # ~670 MB RAM
}

EMBEDDING_MODEL = EMBEDDING_MODELS["base"]

# ==============================================================================
# ⚙️ MODEL EXECUTION PARAMETERS (Anti-Freeze Optimized)
# ==============================================================================
model_settings = {
    "temperature": 0.1,
    "max_tokens": 300,
    "top_p": 0.9,
    "repeat_penalty": 1.1,
    "num_ctx": 2048,               # Compact context window to prevent memory thrashing
    "num_predict": 256,            # Limit output tokens for snappy responses
    "num_thread": SAFE_CPU_THREADS # Cap worker threads to prevent UI lockup
}

# ==============================================================================
# 🔍 VECTOR STORE & RETRIEVAL SETTINGS
# ==============================================================================
vector_store_settings = {
    "collection_name": "restaurant_reviews",
    "chunk_size": 500,
    "chunk_overlap": 50,
    "batch_size": 20               # Ingest in small batches with GC to avoid RAM spikes
}

retrieval_settings = {
    "k": 3,
    "fetch_k": 8,
    "lambda_mult": 0.7,
    "score_threshold": 0.1
}

# Alias for backward compatibility
retrival_settings = retrieval_settings

# ==============================================================================
# 📜 PROMPT TEMPLATES
# ==============================================================================
genie_template = """Your name is Pizza Genie, an enthusiastic, knowledgeable culinary genie specializing in pizza and restaurant reviews.
Answer the user's question clearly, concisely, and accurately based strictly on the provided reviews.

Review Context:
{reviews}

User Question:
{question}

Guidelines:
- If the answer is in the reviews, cite restaurant names, ratings, or specific dishes.
- If the reviews don't have enough information, politely say so in character.
- Keep response under 150 words for optimal speed.
"""

genie_template_fast = """Based on these reviews:
{reviews}

Question: {question}

Answer concisely:"""