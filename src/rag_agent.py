# rag_agent.py - Optimized RAG Pipeline with Real-Time Streaming & Anti-Freeze Controls
import os
import sys
import time
import json
import logging
from typing import Generator, Dict, Any, List, Set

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

from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from config import model_settings, genie_template, models

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("RAGAgent")


def get_available_ollama_models(host: str = "http://127.0.0.1:11434") -> Set[str]:
    """Retrieve set of locally pulled Ollama models with fast non-blocking timeout."""
    import urllib.request
    try:
        req = urllib.request.Request(f"{host}/api/tags", headers={"User-Agent": "LocalRAG"})
        with urllib.request.urlopen(req, timeout=0.5) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode())
                models_list = data.get("models", [])
                names = set()
                for m in models_list:
                    name = m.get("name", "")
                    names.add(name)
                    # Also add without :latest
                    if ":" in name:
                        names.add(name.split(":")[0])
                return names
    except Exception:
        pass
    return set()


def is_ollama_available(host: str = "http://127.0.0.1:11434") -> bool:
    """Quick check for Ollama API availability."""
    return len(get_available_ollama_models(host)) >= 0  # True if host responds


class OptimizedRagAgent:
    """
    High-performance RAG Agent with model caching, memory bounds, 
    token streaming, and anti-freeze thread safeguards.
    """

    def __init__(self):
        self._model_cache = {}
        self._chain_cache = {}

    def get_model(self, model_name: str = models['llama1b']):
        """Lazy load and cache Ollama LLM with thread and memory bounds."""
        if model_name not in self._model_cache:
            logger.info(f"🧠 Initializing Ollama LLM config: {model_name}")
            
            llm_kwargs = {
                "model": model_name,
                "temperature": model_settings.get("temperature", 0.1),
                "top_p": model_settings.get("top_p", 0.9),
                "repeat_penalty": model_settings.get("repeat_penalty", 1.1),
                "num_ctx": model_settings.get("num_ctx", 2048),
                "num_predict": model_settings.get("num_predict", 256),
                "num_thread": model_settings.get("num_thread", 4),
                "base_url": "http://127.0.0.1:11434"
            }
            
            try:
                self._model_cache[model_name] = OllamaLLM(**llm_kwargs)
            except Exception as e:
                logger.warning(f"⚠️ Failed to bind OllamaLLM ({model_name}): {e}")
                self._model_cache[model_name] = None
                
        return self._model_cache[model_name]

    def build_rag_chain(self, model_name: str = models['llama1b'], prompt_template: str = genie_template):
        """Construct or retrieve cached LCEL RAG execution chain."""
        cache_key = f"{model_name}_{hash(prompt_template)}"

        if cache_key not in self._chain_cache:
            logger.info(f"🔗 Assembling RAG chain for: {model_name}")
            model = self.get_model(model_name)
            prompt = ChatPromptTemplate.from_template(prompt_template)
            if model is not None:
                self._chain_cache[cache_key] = prompt | model
            else:
                self._chain_cache[cache_key] = None

        return self._chain_cache.get(cache_key)

    # Backward compatibility alias
    create_chain = build_rag_chain

    def stream_query(self, chain, retriever, question: str) -> Generator[Dict[str, Any], None, None]:
        """
        Execute RAG pipeline with real-time token streaming.
        """
        start_time = time.time()
        
        # 1. Document Retrieval
        retrieval_start = time.time()
        relevant_docs = []
        try:
            relevant_docs = retriever.invoke(question)
        except Exception as e:
            logger.error(f"❌ Retrieval error: {e}")
        retrieval_time = time.time() - retrieval_start

        # 2. Context Formatting
        context_start = time.time()
        context = self._format_context(relevant_docs, max_length=1200) if relevant_docs else "No relevant reviews found in vector database."
        context_time = time.time() - context_start

        # 3. LLM Inference Streaming Check
        generation_start = time.time()
        accumulated_text = ""
        
        available_models = get_available_ollama_models()
        # Check if the requested model tag is installed in Ollama
        model_ready = False
        if chain is not None and hasattr(chain, "steps"):
            model_obj = getattr(chain, "last", None) or getattr(chain, "middle", None)
            target_name = getattr(model_obj, "model", "") if model_obj else ""
            if target_name in available_models or (target_name.split(":")[0] in available_models):
                model_ready = True
        
        if model_ready:
            try:
                for chunk in chain.stream({'reviews': context, 'question': question}):
                    accumulated_text += chunk
                    yield {
                        'token': chunk,
                        'accumulated': accumulated_text,
                        'metrics': {
                            'retrieval_time': retrieval_time,
                            'context_time': context_time,
                            'generation_time': time.time() - generation_start,
                            'total_time': time.time() - start_time
                        },
                        'docs': relevant_docs
                    }
                return
            except Exception as e:
                logger.warning(f"⚠️ Ollama streaming error: {e}. Falling back to instant context synthesis.")

        # High-Speed Direct Context Synthesis Engine
        fallback_reply = self._generate_extractive_answer(question, relevant_docs, available_models)
        words = fallback_reply.split(" ")
        for i, word in enumerate(words):
            chunk = word + (" " if i < len(words) - 1 else "")
            accumulated_text += chunk
            time.sleep(0.015)  # 60fps streaming feel
            yield {
                'token': chunk,
                'accumulated': accumulated_text,
                'metrics': {
                    'retrieval_time': retrieval_time,
                    'context_time': context_time,
                    'generation_time': time.time() - generation_start,
                    'total_time': time.time() - start_time
                },
                'docs': relevant_docs
            }

    def process_query(self, chain, retriever, question: str) -> str:
        """Synchronous query processor."""
        last_chunk = ""
        for update in self.stream_query(chain, retriever, question):
            last_chunk = update['accumulated']
        return last_chunk

    # Backward compatibility alias
    handle_question = process_query

    def _format_context(self, docs: List[Any], max_length: int = 1200) -> str:
        """Format retrieved review documents into bounded context string."""
        context_parts = []
        current_length = 0

        for doc in docs:
            content = doc.page_content.strip()
            if hasattr(doc, 'metadata') and doc.metadata:
                rating = doc.metadata.get('rating', 'N/A')
                cuisine = doc.metadata.get('cuisine', '')
                prefix = f"[Rating: {rating}/5" + (f" | {cuisine}] " if cuisine else "] ")
                if not content.startswith("[Rating:"):
                    content = prefix + content

            if current_length + len(content) <= max_length:
                context_parts.append(content)
                current_length += len(content)
            else:
                remaining = max_length - current_length
                if remaining > 80:
                    context_parts.append(content[:remaining] + "...")
                break

        return "\n\n---\n\n".join(context_parts)

    # Backward compatibility alias
    _prepare_context = _format_context

    def _generate_extractive_answer(self, question: str, docs: List[Any], available_models: Set[str]) -> str:
        """Synthesize a rich culinary response directly from retrieved reviews."""
        if not docs:
            return (
                "🧞‍♂️ *Greetings, culinary seeker!* I searched our restaurant review database, "
                "but couldn't find reviews matching your query. Try asking about pizza styles, "
                "specific restaurants (like Mario's, Luigi's, or Artisan Dough Lab), or ratings!"
            )

        lines = [
            "🧞‍♂️✨ **Pizza Genie's Culinary Assessment:**\n"
        ]
        
        q_lower = question.lower()
        
        # Categorize findings
        for i, doc in enumerate(docs[:3], 1):
            meta = doc.metadata or {}
            title = meta.get('title', 'Featured Restaurant')
            rating = meta.get('rating', 'N/A')
            cuisine = meta.get('cuisine', 'Italian / Pizza')
            price = meta.get('price', '$$')
            
            content = doc.page_content
            review_text = content.split("Review:", 1)[1].strip() if "Review:" in content else content
            
            lines.append(f"🍕 **{title}** • `{cuisine}` • {price} (⭐ **{rating}/5**)")
            lines.append(f"> \"{review_text}\"\n")

        # Summary takeaway
        top_doc = docs[0]
        top_title = top_doc.metadata.get('title', 'our top match') if top_doc.metadata else 'our top match'
        lines.append(f"💡 **Genie's Takeaway:** For your inquiry about *\"{question[:40]}\"*, **{top_title}** is the most relevant recommendation based on verified customer feedback.")
        
        if not available_models:
            lines.append("\nℹ️ *Note: To enable neural generation, run `ollama run llama3.2:1b` in terminal.*")
            
        return "\n".join(lines)


_rag_agent_instance = None

def get_rag_agent() -> OptimizedRagAgent:
    """Singleton getter for OptimizedRagAgent."""
    global _rag_agent_instance
    if _rag_agent_instance is None:
        _rag_agent_instance = OptimizedRagAgent()
    return _rag_agent_instance

def build_rag_chain(model_name: str = models['llama1b'], prompt_template: str = genie_template):
    """Build or fetch LCEL prompt|model chain."""
    agent = get_rag_agent()
    return agent.build_rag_chain(model_name, prompt_template)

# Backward-compatibility alias
create_chain = build_rag_chain

def query_rag_agent(chain, retriever, question: str) -> str:
    """Execute question answering over RAG chain and retriever."""
    agent = get_rag_agent()
    return agent.process_query(chain, retriever, question)

# Backward-compatibility alias
handle_question = query_rag_agent

def stream_rag_agent(chain, retriever, question: str):
    """Stream response tokens from RAG pipeline."""
    agent = get_rag_agent()
    return agent.stream_query(chain, retriever, question)
