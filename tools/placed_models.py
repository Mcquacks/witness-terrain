"""What the land must know about each model: how it lies under it and where it is cut open.

Usage, from a checkout of the peters-house-capernaum repo, with Blender's Python:
    python <this file> <checkout> <model> [<model> ...]

Adds to layouts/placed/models.json, in each plan's own metres (x east, y north):
"lie" is the height of the land against the floor on a grid, for models made for
a shore or a slope; "holes" are the openings the model needs in the land.
"""

import importlib
import json
import pkgutil
import sys
from pathlib import Path

import bpy  # noqa: F401  (the buildings package needs it loaded first)
import numpy as np

OUT = Path(__file__).resolve().parent.parent / "layouts/placed/models.json"
STEP, ROOM = 0.5, 15


def main(checkout, keys):
    sys.path.insert(0, checkout)
    import buildings
    from buildings.build import make, settings
    from buildings.catalog import CATALOG
    from buildings.plans import every
    for m in pkgutil.iter_modules(buildings.__path__):
        if m.name.startswith("catalog"):
            importlib.import_module("buildings." + m.name)
    params = settings()
    plans = {p.key: p for p in every()}
    known = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    for key in keys or plans:
        plan, land, entry = plans[key], CATALOG[key].get("land", {}), {}
        if land.get("height") and key != "crosses":
            x0, y0, x1, y1 = plan.box
            x, y = np.arange(x0 - ROOM, x1 + ROOM + STEP, STEP), np.arange(y0 - ROOM, y1 + ROOM + STEP, STEP)
            z = np.broadcast_to(np.asarray(land["height"](*np.meshgrid(x, y)), float), (len(y), len(x)))
            entry["lie"] = {"x0": float(x[0]), "y0": float(y[0]), "step": STEP, "z": np.round(z, 2).tolist()}
            entry["water"] = land.get("water")
        if any(s["z0"] < -0.12 or s["col"] == "hole" for s in plan.shapes):
            b, _ = make(plan, params, with_land=False)
            holes = [np.round(np.asarray(q.exterior.coords)[:-1], 3).tolist() for h in b.holes for q in getattr(h, "geoms", [h])]
            if holes:
                entry["holes"] = holes
        if entry:
            known[key] = entry
            print(key, sorted(entry), flush=True)
        OUT.write_text("{\n" + ",\n".join(f"{json.dumps(k)}: {json.dumps(v)}" for k, v in sorted(known.items())) + "\n}\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
