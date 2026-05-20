# RAG Document Chatbot

An end-to-end **Retrieval-Augmented Generation (RAG)** chatbot that answers questions about any document you provide.

## How It Works

1. **Paste** any text document into the input box
2. Click **Load Document** — the text is chunked and indexed into a FAISS vector store
3. **Ask questions** — the system retrieves the most relevant chunks and uses Flan-T5 to generate an answer

## Tech Stack

| Component | Model / Library |
|-----------|----------------|
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector Store | FAISS IndexFlatIP (cosine similarity) |
| Generator | `google/flan-t5-base` |
| Interface | Gradio 5 |

## Architecture

```
Document
  └─> Chunker (300 tokens, 50 overlap)
        └─> Embedder (MiniLM-L6-v2)
              └─> FAISS Index
                    └─> Top-3 Retrieval
                          └─> Flan-T5 Generator
                                └─> Answer
```

## Live Demo

[Try it on Hugging Face Spaces](https://huggingface.co/spaces/Dnshitobu/rag-document-chatbot)

## Run Locally

```bash
pip install -r requirements.txt
python app.py
```

## Project Structure

```
rag-document-chatbot/
├── rag_pipeline.py   # RAG core: chunking, FAISS indexing, retrieval, generation
├── app.py            # Gradio web interface
└── requirements.txt
```

---
Built by [Dnshitobu](https://github.com/Dnshitobu)
