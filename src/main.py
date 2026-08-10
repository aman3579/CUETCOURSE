# main.py - CLI Terminal Interface with Rich Styling & Real-Time Streaming
import os
import sys
import time

# Ensure src path is added
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    models,
    genie_template,
    DEFAULT_MODEL,
    SAFE_CPU_THREADS
)
from vector_config import (
    initialize_vector_store,
    get_vector_store_stats,
    is_ollama_alive
)
from rag_agent import get_rag_agent, stream_rag_agent

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.markdown import Markdown
    from rich.table import Table
    console = Console()
    HAS_RICH = True
except ImportError:
    HAS_RICH = False
    console = None


def print_banner():
    """Print stylish terminal header."""
    stats = get_vector_store_stats()
    ollama_status = "[green]Online[/green]" if is_ollama_alive() else "[yellow]Standby / CPU Fallback[/yellow]"
    
    if HAS_RICH:
        banner = (
            f"[bold cyan]🧞‍♂️ Restaurant Genie • Local RAG Terminal Agent[/bold cyan]\n"
            f"[dim]100% Local & Offline • Anti-Freeze Safe ({SAFE_CPU_THREADS} CPU Threads)[/dim]\n\n"
            f"📦 [bold]Indexed Reviews[/bold]: {stats.get('doc_count', 0)} documents\n"
            f"🤖 [bold]Default LLM[/bold]: {DEFAULT_MODEL}  |  Ollama Status: {ollama_status}\n"
            f"💡 Commands: [yellow]'help'[/yellow], [yellow]'stats'[/yellow], [yellow]'exit'[/yellow]"
        )
        console.print(Panel(banner, border_style="cyan", title="[bold]Local RAG System[/bold]"))
    else:
        print("=" * 65)
        print("🧞‍♂️ Restaurant Genie • Local RAG Terminal Agent")
        print(f"📦 Indexed: {stats.get('doc_count', 0)} docs | Threads: {SAFE_CPU_THREADS}")
        print("=" * 65)


def show_stats():
    """Display vector store and system metrics in CLI."""
    import psutil
    mem = psutil.virtual_memory()
    stats = get_vector_store_stats()
    
    if HAS_RICH:
        table = Table(title="System & Vector Store Diagnostics")
        table.add_column("Metric", style="cyan", no_wrap=True)
        table.add_column("Value", style="green")
        
        table.add_row("Total RAM", f"{round(mem.total / (1024**3), 2)} GB")
        table.add_row("Available RAM", f"{round(mem.available / (1024**3), 2)} GB ({mem.percent}% used)")
        table.add_row("CPU Safe Thread Limit", f"{SAFE_CPU_THREADS} threads")
        table.add_row("Chroma Collection", stats.get("collection", "N/A"))
        table.add_row("Total Documents", str(stats.get("doc_count", 0)))
        table.add_row("Ollama Service", "Connected" if is_ollama_alive() else "Offline / Standby")
        
        console.print(table)
    else:
        print(f"RAM: {mem.percent}% used | Docs: {stats.get('doc_count', 0)} | Threads: {SAFE_CPU_THREADS}")


def main():
    """Main CLI execution loop."""
    print_banner()
    
    if HAS_RICH:
        console.print("[dim]Initializing vector retriever and RAG chain...[/dim]")
    else:
        print("Initializing vector retriever and RAG chain...")

    retriever = initialize_vector_store()
    rag_agent = get_rag_agent()
    chain = rag_agent.build_rag_chain(DEFAULT_MODEL, genie_template)

    if HAS_RICH:
        console.print("[bold green]✅ System ready! Ask your questions below.[/bold green]\n")
    else:
        print("System ready!\n")

    history = []

    while True:
        try:
            if HAS_RICH:
                question = console.input("[bold cyan]Ask Genie 💬 > [/bold cyan]").strip()
            else:
                question = input("Ask Genie > ").strip()

            if not question:
                continue

            if question.lower() in ["exit", "quit", "bye", "kill", "q"]:
                if HAS_RICH:
                    console.print("\n[bold yellow]👋 Farewell, mortal! May you feast on glorious pizza.[/bold yellow]\n")
                else:
                    print("\nGoodbye!\n")
                break

            if question.lower() == "stats":
                show_stats()
                continue

            if question.lower() == "help":
                print("\nTry asking:")
                print(" - 'Which place has the best Margherita pizza?'")
                print(" - 'What restaurants have poor service ratings?'")
                print(" - 'Are there vegan or gluten-free pizza options?'")
                print(" - 'Tell me about Chicago deep-dish pizza.'\n")
                continue

            if HAS_RICH:
                console.print("\n[bold magenta]🧞‍♂️✨ Brewing culinary wisdom...[/bold magenta]\n")
            else:
                print("\nBrewing response...\n")

            full_answer = ""
            metrics = {}
            for update in stream_rag_agent(chain, retriever, question):
                token = update.get('token', '')
                full_answer = update.get('accumulated', '')
                metrics = update.get('metrics', {})
                sys.stdout.write(token)
                sys.stdout.flush()

            sys.stdout.write("\n\n")
            sys.stdout.flush()

            tot_t = metrics.get('total_time', 0.0)
            ret_t = metrics.get('retrieval_time', 0.0)
            gen_t = metrics.get('generation_time', 0.0)
            
            if HAS_RICH:
                console.print(f"[dim]⏱️ Latency: {tot_t:.2f}s (Retrieval: {ret_t:.2f}s | Generation: {gen_t:.2f}s)[/dim]\n" + "─" * 60)
            else:
                print(f"[Latency: {tot_t:.2f}s (Retrieval: {ret_t:.2f}s | Gen: {gen_t:.2f}s)]\n" + "-" * 60)

            history.append((question, full_answer))

        except KeyboardInterrupt:
            print("\nSession ended.")
            break
        except Exception as e:
            if HAS_RICH:
                console.print(f"[bold red]❌ Error:[/bold red] {e}")
            else:
                print(f"Error: {e}")


if __name__ == "__main__":
    main()
