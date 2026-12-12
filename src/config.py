"""
config.py - All settings in one place.

Reused from your notebook: the model name, MAX_CONTEXT_TOKENS and
MAX_RESPONSE_TOKENS. New: RAG settings (chunk size, embeddings, top-k).
"""

import os

# --- Windows-friendly settings (must be set BEFORE torch / faiss are imported) ---
# FAISS and PyTorch can each load an OpenMP library, which crashes on some
# Windows PCs with "OMP: Error #15". This flag prevents that crash.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
# Hides a harmless HuggingFace warning about symlinks on Windows.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from dotenv import load_dotenv  # noqa: E402  (import after the settings above)

# Reads the .env file in the project folder and adds its values to os.environ.
load_dotenv()

# --- Groq / LLM (from your notebook) ---
GROQ_MODEL = "openai/gpt-oss-120b"
MAX_CONTEXT_TOKENS = 6000   # token budget for everything we send to the model
# gpt-oss-120b is a "reasoning" model: its hidden thinking also counts toward
# this limit, so it is higher than the 1024 used in the notebook.
MAX_RESPONSE_TOKENS = 2048
REASONING_EFFORT = "low"    # "low" | "medium" | "high" - low is fastest for RAG
TEMPERATURE = 0.2           # low = more factual answers

# --- RAG settings ---
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # small, fast, ~90 MB
CHUNK_SIZE = 1000           # characters per chunk
CHUNK_OVERLAP = 200         # characters shared between neighbouring chunks
TOP_K = 4                   # how many chunks to retrieve per question

# Placeholder text from .env.example that means "no real key yet".
PLACEHOLDER_KEY = "your_groq_api_key_here"


def get_api_key():
    """Return the Groq API key from the environment, or None if missing."""
    key = os.getenv("GROQ_API_KEY", "").strip().strip('"').strip("'")
    if not key or key == PLACEHOLDER_KEY:
        return None
    return key
