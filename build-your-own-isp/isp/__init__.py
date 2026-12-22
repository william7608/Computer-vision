"""A small image signal processor: RAW mosaic in, viewable photo out."""
from .pipeline import STAGES, Settings, run
from .raw import Raw, load, simulate_bayer
