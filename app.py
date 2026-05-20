"""
RAG Document Chatbot — Gradio App
===================================
Upload or paste any document, then ask questions about it.
Powered by sentence-transformers + FAISS + Flan-T5.
"""

import gradio as gr
from rag_pipeline import RAGPipeline

# ── Global pipeline instance ───────────────────────────────────────────────────

rag = RAGPipeline(chunk_size=300, chunk_overlap=50, top_k=3)

SAMPLE_DOC = """
The Apollo 11 mission was the first crewed lunar landing mission in history.
Launched on July 16, 1969, by NASA, it carried astronauts Neil Armstrong,
Buzz Aldrin, and Michael Collins. Armstrong and Aldrin became the first humans
to walk on the Moon on July 20, 1969, while Collins orbited above in the
Command Module. Armstrong's first words upon stepping onto the lunar surface were:
"That's one small step for man, one giant leap for mankind."

The mission returned safely to Earth on July 24, 1969, splashing down in the
Pacific Ocean. The total mission duration was 8 days, 3 hours, 18 minutes, and
35 seconds. The crew collected 47.5 pounds of lunar material for study back on Earth.

NASA's Apollo program ran from 1961 to 1972, conducting six successful crewed
lunar landings. Apollo 13 in 1970 suffered an oxygen tank explosion en route
to the Moon and had to abort its landing, but the crew returned safely.
The program employed around 400,000 engineers, scientists, and technicians.
""".strip()

# ── Handlers ───────────────────────────────────────────────────────────────────

def load_document(text: str):
    rag.clear()
    if not text.strip():
        return "No document provided.", gr.update(interactive=False)
    n = rag.index_document(text)
    return f"Document indexed — {n} chunks ready.", gr.update(interactive=True)

def answer_question(question: str, history):
    if not question.strip():
        return history, "", ""
    if rag._index is None:
        history = history + [(question, "Please load a document first.")]
        return history, "", ""

    answer, sources = rag.query(question)
    history = history + [(question, answer)]

    sources_md = ""
    for i, (chunk, score) in enumerate(sources, 1):
        sources_md += f"**[{i}] Score: {score:.3f}**\n{chunk}\n\n"

    return history, sources_md, ""

# ── UI ────────────────────────────────────────────────────────────────────────

with gr.Blocks(title="RAG Document Chatbot") as demo:
    gr.Markdown("# RAG Document Chatbot")
    gr.Markdown(
        "Paste any document below, click **Load Document**, "
        "then ask questions about it. Powered by FAISS + Flan-T5."
    )

    with gr.Row():
        with gr.Column(scale=1):
            doc_input = gr.Textbox(
                label="Document",
                placeholder="Paste your document text here…",
                lines=12,
                value=SAMPLE_DOC,
            )
            load_btn    = gr.Button("Load Document", variant="primary")
            status_box  = gr.Textbox(label="Status", interactive=False, lines=1)

        with gr.Column(scale=1):
            chatbot = gr.Chatbot(label="Chat", height=350)
            question_input = gr.Textbox(
                label="Your question",
                placeholder="Ask anything about the document…",
                lines=2,
                interactive=False,
            )
            ask_btn = gr.Button("Ask", variant="primary")
            sources_box = gr.Markdown(label="Retrieved Chunks")

    # Wire up events
    load_btn.click(
        fn=load_document,
        inputs=[doc_input],
        outputs=[status_box, question_input],
    )
    ask_btn.click(
        fn=answer_question,
        inputs=[question_input, chatbot],
        outputs=[chatbot, sources_box, question_input],
    )
    question_input.submit(
        fn=answer_question,
        inputs=[question_input, chatbot],
        outputs=[chatbot, sources_box, question_input],
    )

    gr.Examples(
        examples=[
            ["Who were the astronauts on Apollo 11?"],
            ["When did Apollo 11 land on the Moon?"],
            ["What were Armstrong's first words on the Moon?"],
            ["How long did the mission last?"],
            ["What happened on Apollo 13?"],
        ],
        inputs=[question_input],
        label="Example questions (load document first)",
    )

if __name__ == "__main__":
    demo.launch()
