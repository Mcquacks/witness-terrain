"""Shared helpers: project paths, parameters, the fixed random seed."""

import json
import random
from pathlib import Path

import numpy as np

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
