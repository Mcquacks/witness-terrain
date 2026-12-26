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
FIRST_WIDTH = 2269          # how wide the map was before it was extended east (D90)
FIRST_Z = 22, 4517.734375   # and that heightmap's Z scale and Z location in cm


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
    """Smooth random field, about -2 to 2, with bumps roughly scale metres wide.

    The land west of FIRST_WIDTH draws its numbers first, exactly as it did
    when the map ended there, so widening the map eastward leaves it alone.
    """
    step = max(1, int(scale / 4))
    rows, first = shape[0] // step + 9, min(shape[1], FIRST_WIDTH) // step + 9
    small = rng.standard_normal((rows, first)).astype(np.float32)
    wide = shape[1] // step + 9
    if wide > first:
        more = np.random.default_rng([rows, wide, step]).standard_normal((rows, wide - first))
        small = np.concatenate([small, more.astype(np.float32)], axis=1)
    spread = ndimage.gaussian_filter(small[:, :first], scale / step / 2).std()
    small = ndimage.gaussian_filter(small, scale / step / 2) / spread
    yy, xx = np.mgrid[:shape[0], :shape[1]].astype(np.float32)
    return ndimage.map_coordinates(small, [yy / step + 4, xx / step + 4], order=1)
