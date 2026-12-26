"""Stage 18: holes in the land under the wells.

The heightmap is not touched. A landscape can only be opened on its own 1 m
grid, so each well is set down with its shaft in the middle of a grid square,
the four corners of that square are marked in the mask, and the stage checks
that the opening shows the whole shaft and stays under the well's own paving.
"""

import json
import math

import numpy as np
from PIL import Image
from scipy import ndimage
from shapely import STRtree
from shapely.geometry import LineString, Point

from .common import OUTPUT, RENDERS, load_params
from .stage17 import every_way

README_ROWS = [
    "| `holes.json` | Where the land is open under a well: the exact spot and turn of the building, and the size of the hole |",
    "| `holes_mask.png` | 8-bit, same size as the heightmap. White = hole, for the landscape's Visibility layer |",
]
README_SECTION = """## Holes under the wells

`holes_mask.png` lines up with the heightmap pixel for pixel, and the heightmap itself does not change. The landscape material needs a *Landscape Visibility Mask* node wired to its Opacity Mask, or no hole shows.

1. Load the mask into the landscape's Visibility layer. We found no official page on importing that layer from a file. If your import tool does not offer it, use the Visibility tool in Sculpt mode and paint the four grid points in `grid_points`: it is one small hole per well.
2. Put every part of the building at `building_location_unreal_cm` with the yaw in `building_yaw_deg`. The shaft is then in the middle of the hole, and the paving hides the hole's edge. Do not move one without the other.

The land under the wells is not level yet, so Z is only the ground's height at the shaft. Not yet tested in Unreal.
"""


def add_to_readme(path):
    """Add the holes to the README that the earlier stages write, once."""
    text = path.read_text(encoding="utf-8")
    if README_ROWS[0] in text:
        text = text[:text.index("\n## Holes under the wells")].rstrip("\n") + "\n"
        text = "\n".join(q for q in text.split("\n") if not q.startswith(("| `holes.json`", "| `holes_mask.png`")))
    lines = text.split("\n")
    last = max(i for i, q in enumerate(lines) if q.startswith("| `"))
    lines[last + 1:last + 1] = README_ROWS
    path.write_text("\n".join(lines).rstrip("\n") + "\n\n" + README_SECTION, encoding="utf-8")


def opening(mask, col, row, seen_from):
    """What the hole can come to, measured from the shaft: (nearest land, farthest open point).

    The drawn hole follows the mask, blended between grid points. Collision may
    open the whole square on any side of a marked point, so the farthest point
    counts every square that touches one.
    """
    g = np.arange(-3, 3.001, 0.02)
    x, y = np.meshgrid(g, g)
    v = ndimage.map_coordinates(mask.astype(float) / 255, [y + row + 0.5, x + col + 0.5], order=1)
    r = np.hypot(x, y)
    return float(r[v < seen_from].min()), float(r[v >= seen_from].max()), math.hypot(1.5, 1.5)


def run():
    params = load_params()
    cfg = params["stage18"]
    settings = json.loads((OUTPUT / "import_settings.json").read_text(encoding="utf-8"))
    raw = np.asarray(Image.open(OUTPUT / "heightmap.png")).astype(float)
    lake = np.asarray(Image.open(OUTPUT / "lake_mask.png")) > 127
    z_scale, z_at = settings["scale"]["z"], settings["location_cm"]["z"]
    h = (raw - 32768) / 128 * z_scale / 100 + z_at / 100

    ways = every_way()
    lines = [LineString(g) for *_, g in ways]
    tree = STRtree(lines)
    mask = np.zeros(raw.shape, np.uint8)
    holes, report = [], []
    for q in cfg["holes"]:
        col, row = (int(math.floor(v)) for v in q["near_m"])
        shaft = np.array([col + 0.5, row + 0.5])
        mask[row:row + 2, col:col + 2] = 255
        turn = math.radians(q["yaw_deg"])
        x, y = q["shaft_at"]
        base = shaft - [x * math.cos(turn) - y * math.sin(turn), x * math.sin(turn) + y * math.cos(turn)]
        ground = float(h[row:row + 2, col:col + 2].mean())
        yy, xx = np.mgrid[row - 3:row + 5, col - 3:col + 5]
        near = np.hypot(xx - shaft[0], yy - shaft[1]) <= q["cover_radius"] + 0.6
        patch = h[row - 3:row + 5, col - 3:col + 5]
        i = tree.nearest(Point(shaft))
        way_gap = lines[i].distance(Point(shaft)) - ways[i][2] / 2 - q["cover_radius"]
        holes.append({"name": q["name"], "building": q["building"],
                      "shaft_game_m": shaft.tolist(), "shaft_unreal_cm": [round(v * 100, 1) for v in (*shaft, ground)],
                      "building_location_unreal_cm": [round(v * 100, 1) for v in (*base, ground)], "building_yaw_deg": q["yaw_deg"],
                      "shaft_radius_cm": round(q["shaft_radius"] * 100), "hidden_by_paving_to_radius_cm": round(q["cover_radius"] * 100),
                      "grid_points": [[c, r] for r in (row, row + 1) for c in (col, col + 1)]})
        report.append({"name": q["name"], "ground_rise_under_paving_m": round(float(np.ptp(patch[near])), 2), "gap_to_nearest_way_m": round(way_gap, 1),
                       "in_water": bool(lake[row:row + 2, col:col + 2].any())})
    for q, r in zip(cfg["holes"], report):
        col, row = (int(math.floor(v)) for v in q["near_m"])
        land, open_to, solid_to = opening(mask, col, row, cfg["seen_open_from"])
        r |= {"nearest_land_to_shaft_middle_m": round(land, 2), "open_to_m": round(open_to, 2), "collision_open_to_at_most_m": round(solid_to, 2)}
        r["ok"] = land >= q["shaft_radius"] and open_to <= q["cover_radius"] and not r["in_water"] and r["gap_to_nearest_way_m"] >= cfg["keep_off_ways_m"]

    Image.fromarray(mask).save(OUTPUT / "holes_mask.png")
    out = {"units": "Unreal centimetres, X east, Y south; game metres x 100", "grid_points": "[column, row] in heightmap.png and holes_mask.png", "holes": holes}
    (OUTPUT / "holes.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    add_to_readme(OUTPUT / "README.md")
    report = {"holes": report, "ok": all(r["ok"] for r in report)}
    (RENDERS / "stage18_report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=1))
    if not report["ok"]:
        raise SystemExit("Stage 18 check failed: see renders/stage18_report.json")
