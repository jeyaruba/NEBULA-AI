"""
rag_chain.py - The RAG pipeline: retrieve -> build prompt -> ask Groq.
"""

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq

from src import config
from src.llm_utils import count_tokens, trim_history

SYSTEM_PROMPT = """You are a helpful assistant that answers questions about the \
user's uploaded PDF documents.

Rules:
- Answer using ONLY the context below. Do not use outside knowledge for facts.
- If the context does not contain the answer, say: "I couldn't find that in the \
uploaded documents." Do not guess.
- Use the earlier conversation only to understand follow-up questions.
- Be clear and concise. Use bullet points when they help.
- Mention where information came from, like (report.pdf, p. 3).
- If the user just greets you or thanks you, reply briefly and politely.

Context:
{context}"""

# The prompt: system rules + past conversation + the new question.
PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder("history"),
        ("human", "{question}"),
    ]
)


def get_llm(api_key):
    """Create the Groq chat model (your model from the notebook)."""
    return ChatGroq(
        model=config.GROQ_MODEL,
        api_key=api_key,
        temperature=config.TEMPERATURE,
        max_tokens=config.MAX_RESPONSE_TOKENS,
        reasoning_effort=config.REASONING_EFFORT,
        max_retries=2,
        timeout=60,
    )


def retrieve(vector_store, question, k=None):
    """Find the chunks most similar to the question using FAISS."""
    return vector_store.similarity_search(question, k=k or config.TOP_K)


def format_context(docs):
    """Join retrieved chunks into one text block, labelled with file + page."""
    parts = []
    for doc in docs:
        label = f"[Source: {doc.metadata.get('source', '?')}, page {doc.metadata.get('page', '?')}]"
        parts.append(f"{label}\n{doc.page_content}")
    return "\n\n---\n\n".join(parts)


def build_inputs(question, docs, history):
    """
    Prepare everything the prompt needs and apply the token budget.

    The context and question are always included; older chat messages are
    trimmed to fit whatever budget is left (same idea as your notebook).
    Returns (inputs_dict, input_token_count).
    """
    context = format_context(docs)
    fixed_tokens = (
        count_tokens(SYSTEM_PROMPT)
        + count_tokens(context)
        + count_tokens(question)
        + 16
    )
    history_budget = max(0, config.MAX_CONTEXT_TOKENS - fixed_tokens)
    history_messages = trim_history(history, history_budget)

    history_tokens = sum(count_tokens(m.content) + 4 for m in history_messages)
    inputs = {"context": context, "history": history_messages, "question": question}
    return inputs, fixed_tokens + history_tokens


def stream_answer(llm, inputs):
    """Run the chain and yield the answer piece by piece."""
    chain = PROMPT | llm | StrOutputParser()
    for piece in chain.stream(inputs):
        yield piece


def source_list(docs):
    """Turn retrieved chunks into a simple list for display."""
    return [
        {
            "source": d.metadata.get("source", "unknown"),
            "page": d.metadata.get("page", "?"),
            "text": d.page_content,
        }
        for d in docs
    ]
