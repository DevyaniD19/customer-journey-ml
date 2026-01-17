"""
Main entry point — run the full Customer Journey Analytics pipeline.

Usage:
    python run.py
"""

import sys
import os

# Ensure project root is on the path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.pipeline import run_pipeline

if __name__ == "__main__":
    run_pipeline(n_respondents=400)
