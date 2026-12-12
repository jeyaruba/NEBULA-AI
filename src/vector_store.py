import re
import math
from collections import Counter

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src import config


def split_documents(documents):
    """Split documents into smaller overlapping chunks."""

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
    )

    chunks = splitter.split_documents(documents)

    return [
        chunk for chunk in chunks
        if chunk.page_content.strip()
    ]


def get_embeddings():
    """Keyword retrieval does not require embedding models."""
    return None


class KeywordVectorStore:
    """Lightweight keyword-based document retrieval."""

    def __init__(self, documents):
        self.documents = documents

        self.tokens = [
            self.tokenize(doc.page_content)
            for doc in documents
        ]

        self.document_count = len(documents)

    @staticmethod
    def tokenize(text):
        return re.findall(r"\b[a-zA-Z0-9_]+\b", text.lower())

    def similarity_search(self, question, k=4):
        query_tokens = set(self.tokenize(question))

        if not query_tokens:
            return []

        document_frequency = Counter()

        for tokens in self.tokens:
            document_frequency.update(set(tokens))

        results = []

        for index, tokens in enumerate(self.tokens):
            word_counts = Counter(tokens)
            score = 0.0

            for word in query_tokens:
                if word in word_counts:
                    idf = math.log(
                        (self.document_count + 1) /
                        (document_frequency[word] + 1)
                    ) + 1

                    score += idf * word_counts[word]

            results.append((score, index))

        results.sort(key=lambda item: (-item[0], item[1]))

        return [
            self.documents[index]
            for score, index in results[:k]
        ]


def build_vector_store(chunks, embeddings=None):
    """Build a keyword-based document store."""

    if not chunks:
        raise ValueError("There is no text to index.")

    return KeywordVectorStore(chunks)