# main.py
import sys
import os

# Add src to sys.path if needed
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from vector_config import initialize_vector_store
from rag_agent import build_rag_chain, query_rag_agent
from config import models, genie_template

def main():
    print("=" * 60)
    print("🧞‍♂️ Welcome to the Local RAG Agent CLI Terminal Interface!")
    print("=" * 60)
    
    retriever = initialize_vector_store()
    chain = build_rag_chain(models['llama1b'], genie_template)

    try:
        while True:
            print()
            question = input("Ask your question (or type 'quit' to exit): ")
            print()
            if question.lower().strip() in ['bye', 'quit', 'exit', 'kill']:
                print("👋 Thank you for using Local RAG Agent! Goodbye.")
                break

            if not question.strip():
                continue

            print('🧞‍♂️✨ Genie is brewing your solution... 🧪\n')
            result = query_rag_agent(chain, retriever, question)
            print(result)
            print('\n' + '-' * 50)

    except Exception as e:
        print(f'Error occurred: {e}')

if __name__ == "__main__":
    main()
