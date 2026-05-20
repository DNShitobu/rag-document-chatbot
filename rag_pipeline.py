"""
RAG Document Chatbot — Core Pipeline
======================================
Retrieval-Augmented Generation pipeline using:
  - sentence-transformers/all-MiniLM-L6-v2 for dense embeddings
  - FAISS IndexFlatIP (cosine similarity via normalized vectors)
  - google/flan-t5-base for answer generation
"""

from __future__ import annotations
import re
from typing import List, Tuple


class RAGPipeline:
    """End-to-end RAG pipeline: index -> retrieve -> generate."""

    def __init__(self, chunk_size: int = 300, chunk_overlap: int = 50, top_k: int = 3):
        self.chunk_size    = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k         = top_k
        self.chunks: List[str] = []
        self._index  = None
        self._embedder  = None
        self._generator = None

    # ── Lazy model loading ─────────────────────────────────────────────────────

    @property
    def embedder(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer
            self._embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        return self._embedder

    @property
    def generator(self):
        if self._generator is None:
            from transformers import pipeline
            self._generator = pipeline(
                "text2text-generation",
                model="google/flan-t5-base",
                max_new_tokens=256,
            )
        return self._generator

    # ── Text chunking ──────────────────────────────────────────────────────────

    def chunk_text(self, text: str) -> List[str]:
        """Split text into overlapping chunks on sentence boundaries."""
        sentences = re.split(r"(?<=[.!?])\s+", text.strip())
        chunks, current, current_len = [], [], 0

        for sent in sentences:
            sent_len = len(sent.split())
            if current_len + sent_len > self.chunk_size and current:
                chunks.append(" ".join(current))
                # Keep last overlap words for context continuity
                overlap_words = " ".join(current).split()[-self.chunk_overlap:]
                current = [" ".join(overlap_words)]
                current_len = len(overlap_words)
            current.append(sent)
            current_len += sent_len

        if current:
            chunks.append(" ".join(current))
        return [c for c in chunks if c.strip()]

    # ── Indexing ───────────────────────────────────────────────────────────────

    def index_document(self, text: str) -> int:
        """Chunk text, embed it, and add to FAISS index. Returns chunk count."""
        import numpy as np
        import faiss

        new_chunks = self.chunk_text(text)
        if not new_chunks:
            return 0

        embeddings = self.embedder.encode(new_chunks, normalize_embeddings=True)
        embeddings = np.array(embeddings, dtype="float32")

        if self._index is None:
            self._index = faiss.IndexFlatIP(embeddings.shape[1])

        self._index.add(embeddings)
        self.chunks.extend(new_chunks)
        return len(new_chunks)

    def clear(self):
        """Reset the index and chunk store."""
        self._index = None
        self.chunks = []

    # ── Retrieval ──────────────────────────────────────────────────────────────

    def retrieve(self, query: str) -> List[Tuple[str, float]]:
        """Return top-k (chunk, score) pairs for the query."""
        import numpy as np

        if self._index is None or not self.chunks:
            return []

        q_emb = self.embedder.encode([query], normalize_embeddings=True)
        q_emb = np.array(q_emb, dtype="float32")

        k = min(self.top_k, len(self.chunks))
        scores, indices = self._index.search(q_emb, k)
        return [(self.chunks[i], float(scores[0][j])) for j, i in enumerate(indices[0])]

    # ── Generation ─────────────────────────────────────────────────────────────

    def generate(self, query: str, context_chunks: List[Tuple[str, float]]) -> str:
        """Generate an answer from retrieved context using Flan-T5."""
        if not context_chunks:
            return "I don't have enough context to answer that question."

        context = "\n\n".join(chunk for chunk, _ in context_chunks)
        prompt = (
            "Answer the question based only on the context below. "
            "If the answer is not in the context, say 'I don't know.'\n\n"
            f"Context:\n{context}\n\nQuestion: {query}\n\nAnswer:"
        )
        result = self.generator(prompt)
        return result[0]["generated_text"].strip()

    # ── End-to-end ─────────────────────────────────────────────────────────────

    def query(self, question: str) -> Tuple[str, List[Tuple[str, float]]]:
        """Full RAG pipeline: retrieve + generate. Returns (answer, sources)."""
        sources = self.retrieve(question)
        answer  = self.generate(question, sources)
        return answer, sources
