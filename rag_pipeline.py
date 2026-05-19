"""
rag_pipeline.py
================
Core RAG pipeline: document chunking, embedding, FAISS indexing, retrieval,
and answer generation with Flan-T5.

Usage:
    from rag_pipeline import RAGPipeline
    rag = RAGPipeline()
    rag.index_document(text)
    answer = rag.query("What is this document about?")
"""

import re
import numpy as np
from typing import List, Tuple

# Lazy imports so the module loads fast
_embedder = None
_generator = None
_faiss     = None

def get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return _embedder

def get_generator():
    global _generator
    if _generator is None:
        from transformers import pipeline as hf_pipeline
        _generator = hf_pipeline(
            "text2text-generation",
            model="google/flan-t5-base",
            max_new_tokens=256,
        )
    return _generator

def get_faiss():
    global _faiss
    if _faiss is None:
        import faiss as _f
        _faiss = _f
    return _faiss


class RAGPipeline:
    """
    Simple RAG pipeline.

    1. chunk_text()   - split document into overlapping chunks
    2. index()        - embed chunks + build FAISS index
    3. retrieve()     - embed query, find top-k similar chunks
    4. generate()     - feed context + question to Flan-T5
    5. query()        - end-to-end: retrieve + generate
    """

    def __init__(self, chunk_size: int = 300, chunk_overlap: int = 50, top_k: int = 3):
        self.chunk_size    = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k         = top_k
        self.chunks: List[str] = []
        self.index = None

    # ── 1. Chunking ────────────────────────────────────────────────────────────

    def chunk_text(self, text: str) -> List[str]:
        """Split text into overlapping chunks on sentence boundaries."""
        # Split on sentence endings
        sentences = re.split(r"(?<=[.!?])\s+", text.strip())
        chunks, current, current_len = [], [], 0

        for sent in sentences:
            sent_len = len(sent.split())
            if current_len + sent_len > self.chunk_size and current:
                chunks.append(" ".join(current))
                # Overlap: keep last sentences whose total words < chunk_overlap
                overlap, overlap_len = [], 0
                for s in reversed(current):
                    w = len(s.split())
                    if overlap_len + w > self.chunk_overlap:
                        break
                    overlap.insert(0, s)
                    overlap_len += w
                current, current_len = overlap, overlap_len
            current.append(sent)
            current_len += sent_len

        if current:
            chunks.append(" ".join(current))
        return [c for c in chunks if len(c.strip()) > 20]

    # ── 2. Indexing ────────────────────────────────────────────────────────────

    def index_document(self, text: str) -> int:
        """Chunk, embed, and build FAISS index. Returns number of chunks."""
        self.chunks = self.chunk_text(text)
        if not self.chunks:
            raise ValueError("Document produced no chunks.")

        embedder = get_embedder()
        embeddings = embedder.encode(self.chunks, show_progress_bar=False, convert_to_numpy=True)
        embeddings = embeddings.astype(np.float32)

        # Normalise for cosine similarity via inner product
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / (norms + 1e-8)

        faiss = get_faiss()
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)
        return len(self.chunks)

    # ── 3. Retrieval ───────────────────────────────────────────────────────────

    def retrieve(self, query: str) -> List[Tuple[str, float]]:
        """Return top-k (chunk, score) pairs for a query."""
        if self.index is None or not self.chunks:
            return []
        embedder = get_embedder()
        q_emb = embedder.encode([query], show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
        q_emb = q_emb / (np.linalg.norm(q_emb) + 1e-8)
        scores, indices = self.index.search(q_emb, min(self.top_k, len(self.chunks)))
        return [(self.chunks[i], float(scores[0][j])) for j, i in enumerate(indices[0]) if i >= 0]

    # ── 4. Generation ──────────────────────────────────────────────────────────

    def generate(self, query: str, context_chunks: List[str]) -> str:
        """Build prompt and generate answer with Flan-T5."""
        context = "\n\n".join(f"[{i+1}] {c}" for i, c in enumerate(context_chunks))
        prompt = (
            f"Answer the question based on the context below. "
            f"If the answer is not in the context, say \"I don't know based on the provided document.\"\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {query}\n\n"
            f"Answer:"
        )
        generator = get_generator()
        result = generator(prompt, max_new_tokens=200, do_sample=False)[0]["generated_text"]
        return result.strip()

    # ── 5. End-to-end query ────────────────────────────────────────────────────

    def query(self, question: str) -> Tuple[str, List[Tuple[str, float]]]:
        """Retrieve relevant chunks and generate an answer. Returns (answer, retrieved)."""
        retrieved = self.retrieve(question)
        if not retrieved:
            return "Please index a document first.", []
        chunks_only = [c for c, _ in retrieved]
        answer = self.generate(question, chunks_only)
        return answer, retrieved
