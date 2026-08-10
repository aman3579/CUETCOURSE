# vector_config.py - Optimized Vector Database & Document Processing
import os
import sys
import gc
import time
import json
import logging
from typing import List, Tuple, Optional, Set
import pandas as pd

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

from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

from config import (
    CSV_FILE,
    DATA_PATH,
    EMBEDDING_MODEL,
    retrieval_settings,
    vector_store_settings,
    SAFE_CPU_THREADS
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("VectorConfig")

_embeddings_instance = None
_vector_store_instance = None
_retriever_instance = None


class SafeFallbackEmbeddings:
    """
    Lightweight, deterministic CPU fallback embeddings (dimension: 384) in case Ollama is not active.
    Ensures 100% offline functionality with zero freezes and zero crashes.
    """
    def __init__(self, dim: int = 384):
        self.dim = dim
        self._cache = {}

    def _hash_text_to_vector(self, text: str) -> List[float]:
        import hashlib
        import math
        
        words = text.lower().split()
        vector = [0.0] * self.dim
        if not words:
            return vector
            
        for i, word in enumerate(words):
            h = int(hashlib.md5(word.encode('utf-8')).hexdigest(), 16)
            idx = h % self.dim
            sign = 1.0 if ((h >> 4) % 2 == 0) else -1.0
            weight = 1.0 / math.sqrt(i + 1)
            vector[idx] += sign * weight
            
        norm = math.sqrt(sum(v * v for v in vector))
        if norm > 1e-8:
            vector = [v / norm for v in vector]
        return vector

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._hash_text_to_vector(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._hash_text_to_vector(text)


def is_ollama_alive(host: str = "http://127.0.0.1:11434") -> bool:
    """Check if Ollama service is reachable with fast timeout."""
    import urllib.request
    try:
        req = urllib.request.Request(f"{host}/api/tags", headers={"User-Agent": "LocalRAG"})
        with urllib.request.urlopen(req, timeout=0.3) as resp:
            return resp.status == 200
    except Exception:
        return False


def get_ollama_embeddings():
    """Retrieve or initialize the singleton embeddings instance with graceful fallback."""
    global _embeddings_instance
    if _embeddings_instance is None:
        if is_ollama_alive():
            logger.info(f"⚡ Connecting to Ollama Embeddings model: {EMBEDDING_MODEL}")
            try:
                emb = OllamaEmbeddings(
                    model=EMBEDDING_MODEL,
                    base_url="http://127.0.0.1:11434"
                )
                # Test query
                _ = emb.embed_query("test")
                _embeddings_instance = emb
            except Exception as e:
                logger.warning(f"⚠️ Ollama model '{EMBEDDING_MODEL}' test failed: {e}. Using Safe CPU Fallback.")
                _embeddings_instance = SafeFallbackEmbeddings()
        else:
            logger.info("ℹ️ Using Safe CPU Fallback Embeddings (Zero-Dependency & Fast).")
            _embeddings_instance = SafeFallbackEmbeddings()
            
    return _embeddings_instance

# Alias for backward compatibility
get_embeddings = get_ollama_embeddings


def load_documents_from_csv(csv_path: str) -> Tuple[List[Document], List[str]]:
    """Load restaurant review CSV data and convert to LangChain Documents."""
    logger.info(f"📂 Loading review dataset from: {csv_path}")
    start_time = time.time()
    
    if not os.path.exists(csv_path):
        logger.error(f"❌ CSV file not found at: {csv_path}")
        return [], []

    try:
        df = pd.read_csv(csv_path)
        logger.info(f"📊 Read {len(df)} rows from CSV dataset")
        
        documents = []
        ids = []

        for i, row in df.iterrows():
            title = str(row.get('Title', 'Unknown Restaurant')).strip()
            review = str(row.get('Review', '')).strip()
            rating = str(row.get('Rating', 'N/A')).strip()
            date = str(row.get('Date', 'N/A')).strip()
            cuisine = str(row.get('Cuisine', 'General')).strip()
            price = str(row.get('Price', '$$')).strip()
            
            if not review or review.lower() in ['nan', 'none', 'null', '']:
                continue
            
            content = f"Restaurant: {title}\nCuisine: {cuisine} | Price: {price} | Rating: {rating}/5 | Date: {date}\nReview: {review}"
            
            doc = Document(
                page_content=content,
                metadata={
                    'title': title,
                    'rating': rating, 
                    'date': date,
                    'cuisine': cuisine,
                    'price': price,
                    'source': 'csv_dataset',
                    'doc_id': f"csv_{i}"
                }
            )
            documents.append(doc)
            ids.append(f"csv_{i}")
        
        load_time = time.time() - start_time
        logger.info(f"⏱️ Document preparation completed in {load_time:.2f}s | {len(documents)} documents ready")
        return documents, ids
        
    except Exception as e:
        logger.error(f"❌ Error loading CSV ({csv_path}): {e}")
        return [], []

# Alias for backward compatibility
load_data_from_csv = load_documents_from_csv


def load_documents_from_pdf(pdf_path: str) -> Tuple[List[Document], List[str]]:
    """Extract and chunk documents from a PDF file using pypdf."""
    logger.info(f"📄 Extracting text from PDF: {pdf_path}")
    documents = []
    ids = []
    
    try:
        from pypdf import PdfReader
        reader = PdfReader(pdf_path)
        base_name = os.path.basename(pdf_path)
        
        for page_num, page in enumerate(reader.pages):
            text = page.extract_text()
            if text and text.strip():
                paragraphs = [p.strip() for p in text.split("\n\n") if len(p.strip()) > 30]
                if not paragraphs:
                    paragraphs = [text.strip()]
                    
                for p_idx, para in enumerate(paragraphs):
                    doc_id = f"pdf_{base_name}_p{page_num+1}_chunk{p_idx+1}"
                    doc = Document(
                        page_content=f"Document: {base_name} (Page {page_num+1})\n{para}",
                        metadata={
                            'title': base_name,
                            'page': page_num + 1,
                            'source': 'pdf',
                            'doc_id': doc_id
                        }
                    )
                    documents.append(doc)
                    ids.append(doc_id)
                    
        logger.info(f"✅ Extracted {len(documents)} chunks from PDF: {base_name}")
    except Exception as e:
        logger.error(f"❌ Error reading PDF ({pdf_path}): {e}")
        
    return documents, ids


def initialize_vector_store(force_reload: bool = False):
    """
    Initialize Chroma vector store with anti-freeze batching and return an MMR retriever.
    """
    global _vector_store_instance, _retriever_instance
    
    if _retriever_instance is not None and not force_reload:
        return _retriever_instance

    logger.info("🚀 Setting up Chroma vector database...")
    start_time = time.time()
    
    embeddings = get_ollama_embeddings()
    chroma_dir = os.path.join(DATA_PATH, "chroma_db")
    os.makedirs(chroma_dir, exist_ok=True)
    
    collection_name = vector_store_settings['collection_name']
    
    try:
        vector_store = Chroma(
            collection_name=collection_name,
            persist_directory=chroma_dir,
            embedding_function=embeddings
        )
    except Exception as e:
        logger.warning(f"⚠️ Chroma collection dimension/schema reset required: {e}")
        import shutil
        shutil.rmtree(chroma_dir, ignore_errors=True)
        os.makedirs(chroma_dir, exist_ok=True)
        vector_store = Chroma(
            collection_name=collection_name,
            persist_directory=chroma_dir,
            embedding_function=embeddings
        )
    
    current_count = 0
    try:
        current_count = vector_store._collection.count()
    except Exception:
        current_count = 0

    if current_count == 0 or force_reload:
        logger.info("📦 Vector store empty or reload requested. Indexing reviews dataset...")
        
        csv_path = CSV_FILE if os.path.exists(CSV_FILE) else os.path.join(DATA_PATH, 'realistic_restaurant_reviews.csv')
        documents, ids = load_documents_from_csv(csv_path)
        
        if documents:
            batch_size = vector_store_settings.get('batch_size', 20)
            total_batches = (len(documents) + batch_size - 1) // batch_size
            
            for i in range(0, len(documents), batch_size):
                batch_docs = documents[i:i + batch_size]
                batch_ids = ids[i:i + batch_size]
                vector_store.add_documents(documents=batch_docs, ids=batch_ids)
                gc.collect()
                logger.info(f"📝 Indexed batch {i//batch_size + 1}/{total_batches}")
            
            logger.info(f"✅ All {len(documents)} documents indexed into ChromaDB")
        else:
            logger.warning("⚠️ No documents found to index!")
    else:
        logger.info(f"✅ Using existing ChromaDB with {current_count} documents")

    retriever = vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={
            'k': retrieval_settings['k'],
            'fetch_k': retrieval_settings['fetch_k'],
            'lambda_mult': retrieval_settings['lambda_mult']
        }
    )
    
    _vector_store_instance = vector_store
    _retriever_instance = retriever
    
    elapsed = time.time() - start_time
    logger.info(f"⏱️ Vector store ready in {elapsed:.2f}s")
    return retriever


def ingest_custom_file(file_path: str) -> Tuple[bool, str]:
    """Ingest a user-uploaded file (CSV, PDF, TXT) into the active vector store."""
    global _retriever_instance, _vector_store_instance
    if _vector_store_instance is None:
        initialize_vector_store()
        
    try:
        ext = os.path.splitext(file_path)[1].lower()
        if ext == ".csv":
            docs, ids = load_documents_from_csv(file_path)
        elif ext == ".pdf":
            docs, ids = load_documents_from_pdf(file_path)
        elif ext in [".txt", ".md"]:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                raw_text = f.read()
            chunks = [p.strip() for p in raw_text.split("\n\n") if len(p.strip()) > 20]
            docs = [Document(page_content=c, metadata={"source": os.path.basename(file_path)}) for c in chunks]
            ids = [f"custom_{i}" for i in range(len(docs))]
        else:
            return False, f"Unsupported file type: {ext}"

        if not docs:
            return False, "No valid content extracted from file."

        batch_size = 20
        for i in range(0, len(docs), batch_size):
            _vector_store_instance.add_documents(documents=docs[i:i+batch_size], ids=ids[i:i+batch_size])
            gc.collect()

        return True, f"Successfully indexed {len(docs)} chunks from {os.path.basename(file_path)}!"
    except Exception as e:
        logger.error(f"❌ Failed to ingest file: {e}")
        return False, str(e)


def get_vector_store_stats() -> dict:
    """Return current vector store statistics."""
    global _vector_store_instance
    if _vector_store_instance is None:
        try:
            initialize_vector_store()
        except Exception:
            return {"doc_count": 0, "status": "Not initialized"}
            
    try:
        count = _vector_store_instance._collection.count()
        return {
            "doc_count": count,
            "status": "Active",
            "collection": vector_store_settings['collection_name'],
            "storage_path": os.path.join(DATA_PATH, "chroma_db")
        }
    except Exception as e:
        return {"doc_count": 0, "status": f"Error: {e}"}

# Alias for backward compatibility
create_vectorstore = initialize_vector_store
