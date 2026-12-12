"""
llm_utils.py - Token counting, context-window management and error messages.

Adapted from your notebook (count_tokens + the "keep the newest messages that
fit the token budget" loop), now returning LangChain message objects.
"""

import tiktoken
from groq import (
    APIConnectionError,
    APIStatusError,
    AuthenticationError,
    BadRequestError,
    PermissionDeniedError,
    RateLimitError,
)
from langchain_core.messages import AIMessage, HumanMessage

# --- Token counting (from your notebook) ---
try:
    _encoding = tiktoken.get_encoding("cl100k_base")
except Exception:
    # tiktoken downloads its vocabulary on first use. If that fails (e.g. no
    # internet), fall back to a rough estimate so the app still works.
    _encoding = None


def count_tokens(text):
    """Count the tokens in a piece of text."""
    if not text:
        return 0
    if _encoding is None:
        return len(text) // 4 + 1  # rough estimate: ~4 characters per token
    # disallowed_special=() stops a crash if the text contains "<|endoftext|>"
    return len(_encoding.encode(text, disallowed_special=()))


def trim_history(history, token_budget):
    """
    Keep the NEWEST messages that fit inside `token_budget` tokens.

    `history` is a list of {"role": "user"|"assistant", "content": "..."}.
    Returns a list of LangChain HumanMessage / AIMessage objects, oldest first.
    """
    kept = []
    used = 0

    for item in reversed(history):                  # newest message first
        role = item.get("role")
        content = item.get("content", "")
        if role not in ("user", "assistant") or not isinstance(content, str):
            continue

        cost = count_tokens(content) + 4            # +4 = per-message overhead
        if used + cost > token_budget:
            break                                   # older messages are dropped
        kept.append(HumanMessage(content) if role == "user" else AIMessage(content))
        used += cost

    kept.reverse()                                  # back to oldest -> newest
    return kept


def friendly_error(error):
    """Turn an exception from the Groq API into a clear message for the user."""
    if isinstance(error, AuthenticationError):
        return (
            "Your Groq API key was rejected. Check GROQ_API_KEY in your .env "
            "file (create a key at https://console.groq.com/keys), then restart the app."
        )
    if isinstance(error, PermissionDeniedError):
        return "Your Groq API key does not have permission to use this model."
    if isinstance(error, RateLimitError):
        return "Groq rate limit reached. Please wait a minute and try again."
    if isinstance(error, APIConnectionError):
        return "Could not reach Groq. Check your internet connection and try again."
    if isinstance(error, BadRequestError):
        return f"Groq rejected the request: {error}"
    if isinstance(error, APIStatusError):
        return f"Groq returned an error (status {error.status_code}). Please try again."
    return f"Something went wrong: {error}"
