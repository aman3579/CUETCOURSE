import os
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from config import DATA_PATH, EMBEDDING_MODEL, vector_store_settings

try:
    print("🔍 Diagnostic test for Chroma vector database...")
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)

    vector_store = Chroma(
        collection_name=vector_store_settings['collection_name'],
        persist_directory=DATA_PATH,
        embedding_function=embeddings
    )

    docs_count = len(vector_store.get()['documents'])
    print(f"📊 Number of documents in vector store: {docs_count}")

    retriever = vector_store.as_retriever(search_kwargs={'k': 3})
    question = "What do people say about the crust of the pizza?"

    docs = retriever.invoke(question)

    print("\n🔍 Retrieved Documents:")
    for i, doc in enumerate(docs):
        print(f"\n--- Document {i+1} ---")
        print(f"Content  : {doc.page_content}")
        print(f"Metadata : {doc.metadata}")
except Exception as e:
    print(f"❌ Error occurred during Chroma diagnostics: {e}")
