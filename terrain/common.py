"""Shared helpers: project paths, parameters, the fixed random seed."""

import json
import random
from pathlib import Path

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUTPUT = ROOT / "output"
RENDERS = ROOT / "renders"


def load_params():
    """Read params.json and fix the random seed so every run is repeatable."""
    with open(ROOT / "params.json", encoding="utf-8") as f:
        params = json.load(f)
    random.seed(params["random_seed"])
    np.random.seed(params["random_seed"])
    for folder in (DATA, OUTPUT, RENDERS):
        folder.mkdir(exist_ok=True)
    return params


def noise(shape, scale, rng):
    """Smooth random field, about -2 to 2, with bumps roughly scale metres wide."""
    step = max(1, int(scale / 4))
    small = rng.standard_normal((shape[0] // step + 9, shape[1] // step + 9)).astype(np.float32)
    small = ndimage.gaussian_filter(small, scale / step / 2)
    small /= small.std()
    yy, xx = np.mgrid[:shape[0], :shape[1]].astype(np.float32)
    return ndimage.map_coordinates(small, [yy / step + 4, xx / step + 4], order=1)
