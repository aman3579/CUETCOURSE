# gradio_app.py - Modern, Responsive Local RAG Dashboard with Real-Time Streaming & Anti-Freeze Monitor
import os
import sys
import time
import socket
import logging
import psutil
import gradio as gr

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

# Ensure src path is added
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    models,
    genie_template,
    genie_template_fast,
    SAFE_CPU_THREADS,
    DEFAULT_MODEL
)
from vector_config import (
    initialize_vector_store,
    ingest_custom_file,
    get_vector_store_stats,
    is_ollama_alive
)
from rag_agent import get_rag_agent, stream_rag_agent, get_available_ollama_models

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("GradioApp")

# ==============================================================================
# 🚀 INITIALIZATION
# ==============================================================================
logger.info("Initializing Local RAG components...")
startup_start = time.time()

retriever = initialize_vector_store()
rag_agent = get_rag_agent()
active_chain = rag_agent.build_rag_chain(DEFAULT_MODEL, genie_template)

startup_time = time.time() - startup_start
logger.info(f"✅ Startup completed in {startup_time:.2f}s")

# Session Chat History
chat_history = []


# ==============================================================================
# 📊 HARDWARE TELEMETRY & METRICS
# ==============================================================================
def get_system_metrics():
    """Retrieve live CPU, RAM, and Vector Store telemetry."""
    try:
        mem = psutil.virtual_memory()
        cpu_percent = psutil.cpu_percent(interval=None)
        total_ram_gb = round(mem.total / (1024 ** 3), 2)
        avail_ram_gb = round(mem.available / (1024 ** 3), 2)
        used_ram_pct = mem.percent

        stats = get_vector_store_stats()
        avail_models = get_available_ollama_models()
        
        if avail_models:
            ollama_status = f"🟢 Online (Models: {', '.join(avail_models)})"
        elif is_ollama_alive():
            ollama_status = "🟡 Online (No models pulled yet)"
        else:
            ollama_status = "⚪ Standby / CPU Fallback Mode"

        return (
            f"🧠 **RAM Used**: {used_ram_pct}% ({avail_ram_gb} GB free of {total_ram_gb} GB)\n"
            f"⚡ **CPU Usage**: {cpu_percent}% (Safe Cap: {SAFE_CPU_THREADS} threads)\n"
            f"📦 **Vector Store**: {stats.get('doc_count', 0)} review chunks indexed\n"
            f"🤖 **Ollama Engine**: {ollama_status}"
        )
    except Exception as e:
        return f"Metrics unavailable: {e}"


# ==============================================================================
# 💬 STREAMING CHAT HANDLER
# ==============================================================================
def chat_stream_handler(question: str, model_choice: str, template_choice: str):
    """Process user query with live token streaming and latency profiling."""
    if not question or not question.strip():
        yield "🧞‍♂️ Kindly enter a question about restaurants, pizza, or menus!", "Ready", ""
        return

    question = question.strip()

    if question.lower() in ['bye', 'exit', 'quit', 'goodbye']:
        yield "👋 *Farewell, noble traveler! May your culinary journeys be filled with sublime flavors and crispy crusts.* 🍕✨", "0.00s", ""
        return

    template = genie_template if template_choice == "🍕 Pizza Genie (Enthusiastic)" else genie_template_fast
    model_name = models.get(model_choice, DEFAULT_MODEL)
    chain = rag_agent.build_rag_chain(model_name, template)

    start_time = time.time()
    source_docs_text = ""
    perf_metrics = "Processing query..."

    try:
        for update in stream_rag_agent(chain, retriever, question):
            accumulated = update.get('accumulated', '')
            metrics = update.get('metrics', {})
            docs = update.get('docs', [])

            retrieval_t = metrics.get('retrieval_time', 0.0)
            gen_t = metrics.get('generation_time', 0.0)
            total_t = metrics.get('total_time', 0.0)

            perf_metrics = (
                f"⏱️ **Total Latency**: {total_t:.2f}s (🔍 Retrieval: {retrieval_t:.2f}s | ⚡ Generation: {gen_t:.2f}s)\n"
                f"🏷️ **Active Model**: `{model_name}` | 🛡️ **Safe Cap**: `{SAFE_CPU_THREADS} Threads`"
            )

            if docs and not source_docs_text:
                parts = []
                for i, doc in enumerate(docs, 1):
                    meta = doc.metadata or {}
                    title = meta.get('title', 'Unknown')
                    rating = meta.get('rating', 'N/A')
                    cuisine = meta.get('cuisine', '')
                    content = doc.page_content.replace('\n', ' ')
                    parts.append(f"**{i}. {title}** ({cuisine} • Rating: ⭐ {rating}/5)\n> {content[:200]}...")
                source_docs_text = "\n\n".join(parts)

            yield accumulated, perf_metrics, source_docs_text

        duration = time.time() - start_time
        chat_history.append({
            'question': question,
            'answer': accumulated,
            'timestamp': time.strftime('%H:%M:%S'),
            'duration': f"{duration:.2f}s"
        })
        if len(chat_history) > 15:
            chat_history.pop(0)

    except Exception as e:
        logger.error(f"Error in chat stream: {e}")
        yield f"❌ An error occurred: {str(e)}", "Error", ""


def get_formatted_history():
    """Format recent conversations."""
    if not chat_history:
        return "ℹ️ *No conversation history in this session yet.*"
    
    out = "### 📜 Recent Queries\n\n"
    for i, item in enumerate(reversed(chat_history[-6:]), 1):
        out += f"**{i}. [{item['timestamp']}] ({item['duration']})**\n"
        out += f"**Q:** {item['question']}\n"
        out += f"**A:** {item['answer'][:180]}...\n\n---\n"
    return out


def clear_session_history():
    """Clear chat session history."""
    global chat_history
    chat_history = []
    return "ℹ️ *Chat history cleared!*"


def handle_file_upload(file_obj):
    """Ingest uploaded document into Chroma vector store."""
    if file_obj is None:
        return "⚠️ Please upload a file (CSV, PDF, or TXT)."
    
    file_path = file_obj.name
    success, message = ingest_custom_file(file_path)
    
    status_icon = "✅" if success else "❌"
    stats = get_vector_store_stats()
    return f"{status_icon} {message}\n\n📦 **Total Vector Store Count**: {stats.get('doc_count', 0)} documents"


def find_available_port(starting_port: int = 7860, max_attempts: int = 10) -> int:
    """Find an open TCP port starting from starting_port."""
    for port in range(starting_port, starting_port + max_attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(('127.0.0.1', port)) != 0:
                return port
    return starting_port


# ==============================================================================
# 🎨 GRADIO WEB INTERFACE
# ==============================================================================
custom_css = """
.gradio-container {
    max-width: 1050px !important;
    margin: auto !important;
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif !important;
}
.header-box {
    background: linear-gradient(135deg, #1e1b4b 0%, #312e81 50%, #4338ca 100%);
    color: white;
    padding: 24px;
    border-radius: 14px;
    text-align: center;
    margin-bottom: 20px;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.15);
}
.metric-box {
    background: #0f172a;
    color: #e2e8f0;
    padding: 14px;
    border-radius: 10px;
    border: 1px solid #334155;
    font-family: monospace;
    font-size: 13px;
    line-height: 1.6;
}
"""

with gr.Blocks(title="Restaurant Genie - Anti-Freeze Local RAG") as demo:
    
    with gr.Column(elem_classes=["header-box"]):
        gr.Markdown("""
        # 🧞‍♂️ Restaurant Genie • Local RAG System
        ### 🍕 Intelligent Restaurant & Pizza Review Q&A Agent (100% Offline & Anti-Freeze Optimized)
        """)
    
    with gr.Tabs():
        # TAB 1: Live Chat & RAG
        with gr.TabItem("💬 Ask the Genie"):
            with gr.Row():
                with gr.Column(scale=3):
                    question_input = gr.Textbox(
                        label="Your Culinary Question",
                        placeholder="e.g. Which restaurant has the best wood-fired pizza crust and highest ratings?",
                        lines=2,
                        autofocus=True
                    )
                    
                    with gr.Row():
                        submit_btn = gr.Button("Ask Genie ✨", variant="primary", scale=2)
                        clear_btn = gr.Button("Clear 🗑️", scale=1)

                    answer_output = gr.Markdown(
                        label="Genie's Response",
                        value="*Genie is waiting for your culinary inquiry...*"
                    )

                    with gr.Accordion("🔍 Retrieved Review Sources from ChromaDB", open=False):
                        sources_output = gr.Markdown(value="*Sources will appear here after query execution.*")

                with gr.Column(scale=1):
                    gr.Markdown("### ⚙️ Engine Settings")
                    
                    model_selector = gr.Dropdown(
                        choices=[
                            ("⚡ LLaMA 3.2 1B (Active - Low RAM)", "llama1b"),
                            ("⚡ Qwen 2.5 0.5B (Ultra-Light 400MB)", "qwen0.5b"),
                            ("⚡ Qwen 2.5 1.5B (Fast Reasoning)", "qwen1.5b"),
                            ("🧠 DeepSeek-R1 1.5B (Reasoning)", "deepseek"),
                            ("⭐ Gemma 2B", "gemma"),
                            ("🚀 LLaMA 3.2 3B", "llama3b")
                        ],
                        value="llama1b",
                        label="LLM Model"
                    )

                    template_selector = gr.Radio(
                        choices=["🍕 Pizza Genie (Enthusiastic)", "⚡ Fast & Direct"],
                        value="🍕 Pizza Genie (Enthusiastic)",
                        label="Prompt Persona"
                    )

                    gr.Markdown("### 📊 Performance & Telemetry")
                    perf_output = gr.Markdown(
                        value="⏱️ Ready for query",
                        elem_classes=["metric-box"]
                    )
                    
                    refresh_metrics_btn = gr.Button("🔄 Refresh Hardware Telemetry", size="sm")
                    telemetry_output = gr.Markdown(
                        value=get_system_metrics(),
                        elem_classes=["metric-box"]
                    )

            gr.Markdown("""
            ### 💡 Quick Prompt Suggestions:
            - *"What are the highest rated pizza restaurants and what do reviews praise?"*
            - *"Which places have the crispiest wood-fired sourdough crust?"*
            - *"Show me restaurants that have bad service or long wait times."*
            - *"Are there any good 100% vegan or gluten-free pizza options?"*
            - *"Tell me about Chicago deep-dish vs New York style slices in the dataset."*
            """)

        # TAB 2: Document Ingestion (PDF / CSV / TXT)
        with gr.TabItem("📁 Add Custom Documents"):
            gr.Markdown("""
            ### 📄 Custom Knowledge Base Ingestion
            Upload any **CSV**, **PDF**, or **TXT** document to expand the RAG knowledge base.
            The documents will be chunked, embedded in small anti-freeze batches, and indexed into ChromaDB.
            """)
            
            with gr.Row():
                with gr.Column(scale=2):
                    file_input = gr.File(
                        label="Upload Document (CSV, PDF, TXT)",
                        file_types=[".csv", ".pdf", ".txt", ".md"]
                    )
                    upload_btn = gr.Button("📥 Index Document into Vector Store", variant="primary")
                    upload_status = gr.Markdown(value="*Upload a document to index it.*")
                
                with gr.Column(scale=1):
                    gr.Markdown("### 📊 Current Vector Store")
                    store_info = gr.Markdown(
                        value=f"**Indexed Documents**: {get_vector_store_stats().get('doc_count', 0)}\n\n**Storage**: `data/chroma_db`"
                    )

        # TAB 3: History & Session
        with gr.TabItem("📜 Query History"):
            with gr.Row():
                history_btn = gr.Button("📚 Refresh History", variant="secondary")
                clear_history_btn = gr.Button("🗑️ Clear History", variant="stop")
            
            history_display = gr.Markdown(value=get_formatted_history())

    # ==========================================================================
    # 🔗 EVENT BINDINGS
    # ==========================================================================
    submit_btn.click(
        fn=chat_stream_handler,
        inputs=[question_input, model_selector, template_selector],
        outputs=[answer_output, perf_output, sources_output]
    )
    
    question_input.submit(
        fn=chat_stream_handler,
        inputs=[question_input, model_selector, template_selector],
        outputs=[answer_output, perf_output, sources_output]
    )
    
    clear_btn.click(
        fn=lambda: ("", "*Genie is ready for your query.*", "", "Ready"),
        inputs=None,
        outputs=[question_input, answer_output, sources_output, perf_output]
    )

    refresh_metrics_btn.click(
        fn=get_system_metrics,
        inputs=None,
        outputs=[telemetry_output]
    )

    upload_btn.click(
        fn=handle_file_upload,
        inputs=[file_input],
        outputs=[upload_status]
    )

    history_btn.click(
        fn=get_formatted_history,
        inputs=None,
        outputs=[history_display]
    )

    clear_history_btn.click(
        fn=clear_session_history,
        inputs=None,
        outputs=[history_display]
    )


if __name__ == "__main__":
    target_port = find_available_port(7860)
    logger.info(f"🚀 Launching Gradio Interface on http://127.0.0.1:{target_port} ...")
    demo.launch(
        server_name="127.0.0.1",
        server_port=target_port,
        theme=gr.themes.Soft(primary_hue="indigo", secondary_hue="emerald"),
        css=custom_css,
        show_error=True,
        share=False
    )
