# main.py - Root Entrypoint
import sys
import os

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from main import main as run_cli

if __name__ == "__main__":
    run_cli()
