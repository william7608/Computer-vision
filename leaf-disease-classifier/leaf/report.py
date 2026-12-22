"""Prediction in words, with a warning when the network is unsure."""
from .data import TITLES
from .model import grad_cam, heat_overlay, predict, resize

# one line per class, from general extension-service advice
ADVICE = {
    "Bacterial spot": "Avoid overhead watering and work on dry plants only. Use clean seed next season.",
    "Early blight": "Remove the lower infected leaves and mulch the soil so that rain does not splash it up.",
    "Late blight": "Spreads within days in cool, wet weather. Remove infected plants and check the neighbours today.",
    "Leaf mold": "A humidity problem, mostly in greenhouses. Ventilate and space the plants out.",
    "Septoria leaf spot": "Remove infected leaves and plant debris. Keep the leaves dry.",
    "Spider mites": "Look for fine webs under the leaf. A strong water spray removes many of them.",
    "Target spot": "Improve the airflow and remove old infected leaves.",
    "Yellow leaf curl virus": "Carried by whiteflies. Remove infected plants and control the whitefly.",
    "Mosaic virus": "Spreads by touch. Wash hands and tools and remove infected plants.",
    "Healthy": "No disease found.",
}
UNSURE = 0.7        # below this, 4 of 10 field photos were misread


def diagnose(net, bgr):
    """Returns ({title: probability} best first, RGB crop, heat-map overlay, message)."""
    rgb = resize(bgr)
    p = predict(net, rgb)
    cam, k = grad_cam(net, rgb)
    scores = {TITLES[i]: float(p[i]) for i in p.argsort()[::-1]}
    if p[k] < UNSURE:
        text = f"Not sure. Best guess: {TITLES[k]} ({p[k]:.0%}). Take a closer photo of one leaf in even light."
    else:
        text = f"{TITLES[k]} ({p[k]:.0%}). {ADVICE[TITLES[k]]}"
    return scores, rgb, heat_overlay(rgb, cam), text
