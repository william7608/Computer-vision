"""Web demo: upload a tomato leaf, see the diagnosis and where the network looked.

    python app.py            then open http://127.0.0.1:7860

The same file runs on Hugging Face Spaces (SDK: Gradio) without changes.
"""
from pathlib import Path

import gradio as gr

from leaf import diagnose, load

NET = load("models/field.pt")


def run(rgb):
    if rgb is None:
        return None, None, "Upload a photo first."
    scores, _, heat, text = diagnose(NET, rgb[..., ::-1])
    return scores, heat, text


with gr.Blocks(title="Tomato leaf doctor") as demo:
    gr.Markdown("# Tomato leaf doctor\nOne leaf, close up, in even light works best. A student project, not agronomic advice.")
    with gr.Row():
        photo = gr.Image(label="Leaf photo", type="numpy", height=340)
        heat = gr.Image(label="Where the network looked", height=340, interactive=False)
    text = gr.Textbox(label="Diagnosis", interactive=False)
    scores = gr.Label(label="Probabilities", num_top_classes=4)
    gr.Examples([str(p) for p in sorted(Path("samples").glob("*.jpg"))], photo)
    photo.change(run, photo, [scores, heat, text])

if __name__ == "__main__":
    demo.launch()
