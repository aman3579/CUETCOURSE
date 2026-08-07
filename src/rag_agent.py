# rag_agent.py
import time
import logging
from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from config import model_settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class OptimizedRagAgent:
    """
    Optimized RAG Agent with cached LLM models and chains.
    """

    def __init__(self):
        self._model_cache = {}
        self._chain_cache = {}

    def get_model(self, model_name: str):
        """Lazy load and cache Ollama LLM instances."""
        if model_name not in self._model_cache:
            logger.info(f"Initializing model: {model_name}")
            self._model_cache[model_name] = OllamaLLM(
                model=model_name,
                temperature=model_settings['temperature'],
                top_p=model_settings['top_p'],
                repeat_penalty=model_settings['repeat_penalty']
            )
        return self._model_cache[model_name]
    
    def build_rag_chain(self, model_name: str, prompt_template: str):
        """Construct or retrieve cached LCEL RAG execution chain."""
        cache_key = f"{model_name}_{hash(prompt_template)}"

        if cache_key not in self._chain_cache:
            logger.info(f"Creating new chain for model: {model_name}")
            model = self.get_model(model_name)
            prompt = ChatPromptTemplate.from_template(prompt_template)
            self._chain_cache[cache_key] = prompt | model

        return self._chain_cache[cache_key]
    
    # Backward compatibility method alias
    create_chain = build_rag_chain
    
    def process_query(self, chain, retriever, question: str):
        """Execute RAG pipeline: document retrieval, context formatting, and LLM inference."""
        try:
            start_time = time.time()

            retrieval_start = time.time()
            relevant_docs = retriever.invoke(question)
            retrieval_time = time.time() - retrieval_start

            context_start = time.time()
            if relevant_docs:
                context = self._format_context(relevant_docs, max_length=1500)
            else:
                context = "No relevant reviews found."
            context_time = time.time() - context_start

            generation_start = time.time()
            result = chain.invoke({
                'reviews': context,
                'question': question
            })
            generation_time = time.time() - generation_start

            logger.info(f"Retrieval: {retrieval_time:.2f}s | Context: {context_time:.2f}s | Generation: {generation_time:.2f}s | Total: {time.time() - start_time:.2f}s")
            return result
        except Exception as e:
            logger.error(f"Error handling question: {e}")
            return f"Sorry, I encountered an error: {str(e)}"
        
    # Backward compatibility method alias
    handle_question = process_query
        
    def _format_context(self, docs, max_length: int = 1500):
        """Format retrieved documents into structured context text with length limit."""
        context_parts = []
        current_length = 0

        for doc in docs:
            content = doc.page_content

            if hasattr(doc, 'metadata') and doc.metadata:
                rating = doc.metadata.get('rating', 'N/A')
                content = f"[Rating: {rating}] {content}"
            
            if current_length + len(content) <= max_length:
                context_parts.append(content)
                current_length += len(content)
            else:
                remaining_space = max_length - current_length
                if remaining_space > 100:
                    context_parts.append(content[:remaining_space] + "...")
                break
        
        return '\n\n'.join(context_parts)
    
    # Backward compatibility alias
    _prepare_context = _format_context
    

_rag_agent_instance = None

def get_rag_agent():
    """Retrieve singleton instance of OptimizedRagAgent."""
    global _rag_agent_instance
    if _rag_agent_instance is None:
        _rag_agent_instance = OptimizedRagAgent()
    return _rag_agent_instance

def build_rag_chain(model_name: str, prompt_template: str):
    """Build or fetch LCEL prompt|model chain."""
    agent = get_rag_agent()
    return agent.build_rag_chain(model_name, prompt_template)

# Backward-compatibility alias
create_chain = build_rag_chain

def query_rag_agent(chain, retriever, question: str):
    """Execute question answering over RAG chain and retriever."""
    agent = get_rag_agent()
    return agent.process_query(chain, retriever, question)

# Backward-compatibility alias
handle_question = query_rag_agent
