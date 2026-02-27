import os
import shutil

import gradio as gr

from ingest import ingest_file
from rag import answer

os.makedirs("data", exist_ok=True)


def upload_fn(file):
    if not file:
        return "No file selected."
    try:
        dest = os.path.join("data", os.path.basename(file.name))
        shutil.copy(file.name, dest)
        ingest_file(dest)
        return (
            f"Success! Ingested: {os.path.basename(file.name)}\n"
            "Now ask questions below."
        )
    except Exception as e:
        return f"Error: {str(e)}"


def chat_fn(message, history):
    """
    Gradio Chatbot (newer versions) expects `messages` format:
    a list of dicts: {"role": "user"|"assistant", "content": "..."}.
    """
    history = history or []
    if not message or not message.strip():
        # Keep history unchanged and clear textbox
        return history, history, ""

    user_text = message.strip()
    history = history + [{"role": "user", "content": user_text}]

    reply = answer(user_text)
    history = history + [{"role": "assistant", "content": reply}]

    # Return updated history, persist state, and clear textbox
    return history, history, ""


# UI
with gr.Blocks(title="Local RAG") as demo:
    gr.Markdown("# Local RAG Chatbot")
    gr.Markdown("Upload documents and ask questions")

    with gr.Row():
        file = gr.File(label="Upload PDF or DOCX", file_types=[".pdf", ".docx"])
        upload_btn = gr.Button("Upload", variant="primary")

    status = gr.Textbox(label="Status", interactive=False)
    upload_btn.click(upload_fn, inputs=file, outputs=status)

    gr.Markdown("---")

    chatbot = gr.Chatbot(label="Chat History")
    history_state = gr.State([])

    question = gr.Textbox(label="Question", placeholder="Ask about your document...")

    question.submit(
        chat_fn,
        inputs=[question, history_state],
        outputs=[chatbot, history_state, question],
    )

    gr.Button("Ask").click(
        chat_fn,
        inputs=[question, history_state],
        outputs=[chatbot, history_state, question],
    )

    gr.Markdown("**Requires:** Ollama running (`ollama serve`)")

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1")
