"""Interactive ISP: step through the stages of a camera pipeline in the browser.

    python app.py        then open http://127.0.0.1:7860
"""
from functools import lru_cache
from pathlib import Path

import gradio as gr

from isp import STAGES, Settings, load, run
from isp.demosaic import METHODS

SAMPLES = {"Building at dusk (iPhone XS)": "samples/iphonexs.json",
           "Old netbook (iPhone SE)": "samples/iphonese.json",
           "Mushrooms (Pixel 4a)": "samples/pixel4a.json"}


@lru_cache(maxsize=8)
def read(path):
    return load(path)


@lru_cache(maxsize=32)
def develop(path, demosaic, wb, gamma, exposure, denoise, sharpen, brighten):
    """Cached, so moving the stage slider is instant."""
    return run(read(path), Settings(demosaic, wb, gamma, exposure, denoise, sharpen, brighten))


def update(sample, upload, stage, demosaic, wb, gamma, exposure, denoise, sharpen, brighten):
    path = upload or SAMPLES[sample]
    try:
        raw = read(path)
    except Exception as e:
        raise gr.Error(f"Could not read this file: {e}")
    images, info = develop(path, demosaic, wb, gamma, exposure, denoise, sharpen, brighten)
    stage = int(stage)
    name, text = STAGES[stage]
    g = info["gains"]
    note = f"### {stage}. {name}\n{text}"
    if stage >= 3:
        note += f"\n\nGains: R {g[0]:.2f}, G 1.00, B {g[2]:.2f}."
    if stage >= 5:
        note += f" Exposure: x{info['exposure']:.2f}."
    phone = None if raw.phone_jpeg is None else raw.phone_jpeg[..., ::-1]
    return images[stage], phone, note


with gr.Blocks(title="Build Your Own ISP") as demo:
    gr.Markdown("# Build your own ISP\nEvery phone photo goes through these steps before you see it. "
                "Move the slider to apply them one at a time.")
    with gr.Row():
        with gr.Column(scale=1):
            sample = gr.Dropdown(list(SAMPLES), value=list(SAMPLES)[0], label="Sample RAW")
            upload = gr.File(label="Or upload a .dng or any photo (its Bayer mosaic is simulated)", type="filepath",
                             file_types=[".dng", ".jpg", ".jpeg", ".png"])
            demosaic = gr.Radio(list(METHODS), value="malvar", label="Demosaicing")
            wb = gr.Radio(["as shot", "gray world", "white patch", "shades of gray", "none"], value="as shot",
                          label="White balance")
            brighten = gr.Checkbox(True, label="Brighten stages 0-4 for viewing (linear data looks dark)")
            with gr.Accordion("Tone and detail", open=False):
                gamma = gr.Slider(1.0, 3.0, 2.2, step=0.1, label="Gamma")
                exposure = gr.Slider(-2, 2, 0, step=0.25, label="Exposure (stops)")
                denoise = gr.Slider(0, 1, 0.5, step=0.1, label="Denoise")
                sharpen = gr.Slider(0, 1, 0.5, step=0.1, label="Sharpen")
        with gr.Column(scale=3):
            stage = gr.Slider(0, len(STAGES) - 1, len(STAGES) - 1, step=1, label="Stage")
            with gr.Row():
                mine = gr.Image(label="This pipeline", format="jpeg")
                phone = gr.Image(label="The phone's own JPEG (or your original photo)", format="jpeg")
            note = gr.Markdown()
    inputs = [sample, upload, stage, demosaic, wb, gamma, exposure, denoise, sharpen, brighten]
    for c in inputs:
        c.change(update, inputs, [mine, phone, note], show_progress="hidden")
    demo.load(update, inputs, [mine, phone, note])

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft())
