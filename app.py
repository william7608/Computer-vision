"""Gradio demo: upload a video or a photo -> real/fake verdict + Grad-CAM.

Local:            python app.py --checkpoint runs/effnet/best.pt
Hugging Face:     put this repo in a Gradio Space with the checkpoint at
                  checkpoints/best.pt (or set DFD_CHECKPOINT).
"""

from __future__ import annotations

import argparse
import os
from functools import lru_cache
from pathlib import Path

import cv2
import gradio as gr
import pandas as pd

from deepfake_detector.explain import explanation_panel
from deepfake_detector.faces import FaceDetector, faces_from_image, faces_from_video
from deepfake_detector.inference import verdict_from_faces
from deepfake_detector.model import load_checkpoint
from deepfake_detector.utils import get_device

CHECKPOINT = os.environ.get("DFD_CHECKPOINT", "checkpoints/best.pt")
N_FRAMES = 24

ABOUT = """
**How it works:** frames are sampled from the video, the face in each frame is
found with OpenCV's YuNet detector and cropped, and a transfer-learned CNN gives
each face a probability of being manipulated. The video verdict is a majority
vote over frames. The heat-map (Grad-CAM, then occlusion) shows which part of
the most suspicious face drove the decision.

*Coursework demo (CSE381 Computer Vision, MSA University). Not a forensic tool:
detectors trained on one dataset often miss fakes made with newer methods.*
"""


@lru_cache(maxsize=1)
def _load():
    if not Path(CHECKPOINT).exists():
        raise gr.Error(f"No model checkpoint at '{CHECKPOINT}'. Train one first (see README).")
    model, meta = load_checkpoint(CHECKPOINT, get_device())
    return model, meta.get("config", {}).get("size", 224), FaceDetector("auto"), meta.get("threshold", 0.5)


def analyse(video_path, image_rgb):
    model, size, detector, threshold = _load()
    if video_path:
        faces = faces_from_video(video_path, detector, n_frames=N_FRAMES, size=size)
    elif image_rgb is not None:
        faces = faces_from_image(cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR), detector, size=size)
    else:
        raise gr.Error("Upload a video or an image first.")
    res = verdict_from_faces(model, faces, size, threshold)
    if res["n_frames"] == 0:
        raise gr.Error("No face found. Try a clip where one face is clearly visible.")

    crops = res.pop("_crops")
    probs = [f["fake_prob"] for f in res["frames"]]
    worst = max(range(len(probs)), key=probs.__getitem__)
    panel = cv2.cvtColor(explanation_panel(model, crops[worst], size), cv2.COLOR_BGR2RGB)

    fake_score = res["fake_vote_fraction"]
    label = {"FAKE": fake_score, "REAL": 1 - fake_score}
    summary = (f"**Verdict: {res['verdict']}** - {round(100 * fake_score)}% of {res['n_frames']} "
               f"face frames look manipulated (mean P(fake) = {res['mean_fake_prob']:.2f}).")
    per_frame = pd.DataFrame(res["frames"])
    return label, summary, panel, per_frame


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Deepfake Frame Detector") as demo:
        gr.Markdown("# Deepfake / Face-Swap Detector")
        with gr.Row():
            with gr.Column():
                video = gr.Video(label="Video (preferred)")
                image = gr.Image(label="...or a single photo", type="numpy")
                btn = gr.Button("Analyse", variant="primary")
            with gr.Column():
                label = gr.Label(label="Video-level verdict", num_top_classes=2)
                summary = gr.Markdown()
                panel = gr.Image(label="Most suspicious face | Grad-CAM | occlusion map")
                frames = gr.Dataframe(label="Per-frame P(fake)")
        gr.Markdown(ABOUT)
        btn.click(analyse, inputs=[video, image], outputs=[label, summary, panel, frames])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=CHECKPOINT)
    ap.add_argument("--share", action="store_true", help="public gradio.live link")
    a = ap.parse_args()
    CHECKPOINT = a.checkpoint
    build_ui().launch(share=a.share)
