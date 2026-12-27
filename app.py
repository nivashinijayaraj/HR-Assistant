"""Web UI for the simple HR assistant.  Run: python app.py
Page 1 (Ask HR): chat + retrieved chunks.  Page 2 (Manage documents): upload files."""
import shutil

import gradio as gr

import rag

rag.build_index()   # index the documents when the app starts


def respond(question, history):
    """Called when the user asks a question."""
    if not question.strip():
        return "", history, ""
    answer, chunks = rag.ask(question)
    sources = "\n\n".join(f"**{c['source']}** · match {c['score']:.0%}\n\n> {c['text'][:200]}..."
                          for c in chunks)
    history = history + [{"role": "user", "content": question},
                         {"role": "assistant", "content": answer}]
    return "", history, sources


def upload(files):
    """Copy uploaded files into data/policies and rebuild the index."""
    for f in files or []:
        shutil.copy(f, rag.DOCS_FOLDER)
    return f"Index ready: {rag.build_index()} chunks."


def list_documents():
    """Show the files currently in data/policies."""
    names = sorted(p.name for p in rag.DOCS_FOLDER.glob("*")
                   if p.suffix.lower() in (".txt", ".md", ".pdf"))
    return "\n".join(f"- {n}" for n in names) or "No documents yet."


with gr.Blocks(title="HR Assistant (simple)") as demo:
    gr.Markdown("## HR Policy Assistant (simple RAG demo)")

    # ---------- Page 1: chat ----------
    with gr.Tab("Ask HR"):
        with gr.Row():
            with gr.Column(scale=3):
                chat = gr.Chatbot(type="messages", height=420)
                question = gr.Textbox(placeholder="e.g. How many casual leaves do I get?",
                                      show_label=False)
                ask_btn = gr.Button("Ask", variant="primary")
            with gr.Column(scale=2):
                gr.Markdown("### Retrieved chunks")
                sources = gr.Markdown()

    # ---------- Page 2: documents ----------
    with gr.Tab("Manage documents"):
        gr.Markdown("Add HR documents here. After re-indexing, the chatbot can answer from them.")
        files = gr.File(label="Add documents (.txt, .md, .pdf)", file_count="multiple",
                        file_types=[".txt", ".md", ".pdf"])
        upload_btn = gr.Button("Upload and re-index", variant="primary")
        status = gr.Markdown()
        gr.Markdown("### Documents in the index")
        doc_list = gr.Markdown(list_documents())

    ask_btn.click(respond, [question, chat], [question, chat, sources])
    question.submit(respond, [question, chat], [question, chat, sources])
    upload_btn.click(upload, files, status).then(list_documents, None, doc_list)

if __name__ == "__main__":
    demo.launch()
