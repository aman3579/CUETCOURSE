# vector_config.py
import os
import time
import logging
import pandas as pd
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from config import CSV_FILE, DATA_PATH, EMBEDDING_MODEL, retrieval_settings, vector_store_settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

_embeddings_instance = None

def get_ollama_embeddings():
    """Retrieve or initialize the singleton Ollama embeddings instance."""
    global _embeddings_instance
    if _embeddings_instance is None:
        logger.info(f"Initializing Ollama embeddings model: {EMBEDDING_MODEL}")
        _embeddings_instance = OllamaEmbeddings(model=EMBEDDING_MODEL)
    return _embeddings_instance

# Backward-compatibility alias
get_embeddings = get_ollama_embeddings


def load_documents_from_csv(csv_path: str):
    """Load restaurant review CSV data and format into LangChain Documents."""
    logger.info(f"📂 Loading data from: {csv_path}")
    start_time = time.time()
    
    try:
        df = pd.read_csv(csv_path)
        logger.info(f"📊 Loaded {len(df)} rows from CSV")
        
        documents = []
        ids = []

        for i, row in df.iterrows():
            title = str(row.get('Title', '')).strip()
            review = str(row.get('Review', '')).strip()
            rating = row.get('Rating', 'N/A')
            date = row.get('Date', 'N/A')
            
            # Skip empty reviews
            if not review or review.lower() in ['nan', 'none', '']:
                continue
            
            content = f"Restaurant: {title}\nReview: {review}"
            
            doc = Document(
                page_content=content,
                metadata={
                    'title': title,
                    'rating': rating, 
                    'date': date,
                    'source': 'csv',
                    'doc_id': str(i)
                }
            )
            documents.append(doc)
            ids.append(str(i))
        
        load_time = time.time() - start_time
        logger.info(f"⏱️ Document preparation completed in {load_time:.2f}s | Created {len(documents)} documents")
        return documents, ids
        
    except Exception as e:
        logger.error(f"❌ Error loading CSV ({csv_path}): {e}")
        return [], []

# Backward-compatibility alias
load_data_from_csv = load_documents_from_csv


def initialize_vector_store():
    """Initialize Chroma vector store and return an MMR retriever."""
    logger.info("🚀 Setting up vector store...")
    start_time = time.time()
    
    embeddings = get_ollama_embeddings()
    csv_file_path = CSV_FILE if os.path.exists(CSV_FILE) else os.path.join(DATA_PATH, 'realistic_restaurant_reviews.csv')
    
    if not os.path.exists(csv_file_path):
        logger.error(f"❌ CSV file not found: {csv_file_path}")
        logger.info(f"🔍 Current working directory: {os.getcwd()}")
        raise FileNotFoundError(f"CSV file not found: {csv_file_path}")
    
    chroma_file_path = os.path.join(DATA_PATH, 'chroma-collections.parquet')
    
    vector_store = Chroma(
        collection_name=vector_store_settings['collection_name'],
        persist_directory=DATA_PATH,
        embedding_function=embeddings
    )
    
    # Populate vector store if collection is empty
    if not os.path.exists(chroma_file_path) or vector_store._collection.count() == 0:
        logger.info("📦 Vector store empty, processing documents...")
        add_start = time.time()
        
        documents, ids = load_documents_from_csv(csv_file_path)
        
        if documents:
            batch_size = 50
            for i in range(0, len(documents), batch_size):
                batch_docs = documents[i:i + batch_size]
                batch_ids = ids[i:i + batch_size]
                vector_store.add_documents(documents=batch_docs, ids=batch_ids)
                logger.info(f"📝 Indexed batch {i//batch_size + 1}/{(len(documents)-1)//batch_size + 1}")
            
            add_time = time.time() - add_start
            logger.info(f"✅ Documents indexed successfully in {add_time:.2f}s")
        else:
            logger.warning("⚠️ No documents to add!")
    else:
        logger.info("✅ Using existing persisted vector store")
    
    retriever = vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={
            'k': retrieval_settings['k'],
            'fetch_k': retrieval_settings['fetch_k'],
            'lambda_mult': retrieval_settings['lambda_mult']
        }
    )
    
    setup_time = time.time() - start_time
    logger.info(f"⏱️ Vector store setup finished in {setup_time:.2f}s")
    return retriever

# Backward-compatibility alias
create_vectorstore = initialize_vector_store
