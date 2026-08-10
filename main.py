# main.py - Root Entrypoint for Local RAG Agent
import os
import sys

# Ensure src directory is in Python path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from main import main as run_cli

if __name__ == "__main__":
    run_cli()
