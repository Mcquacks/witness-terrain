"""The Jordan and the stream beside it, mapped for the first century.

The courses are points in params.json (stage9.rivers), placed on the real
troughs that the terrain still shows, and chosen from the sources in
DECISIONS.md D87. Stage 9 runs this first, because fields keep clear of the
water. Stage 13 cuts the channels into the land.

Output: output/rivers.json. For every river, a point about every 5 m with the
water surface, the bed and the width, and each place a road crosses it.
"""

import json

import numpy as np
import shapely
from scipy import ndimage
from shapely.geometry import LineString

from .common import OUTPUT


def course(points, step=5):
    """A smooth line through the points, as x and y about every `step` metres."""
    p = np.asarray(points, float)
    p = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = []
    for a, b, c, d in zip(p[:-3], p[1:-2], p[2:-1], p[3:]):
        t = np.linspace(0, 1, max(3, int(np.hypot(*(c - b)) / 2)), endpoint=False)[:, None]
        out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
    line = LineString(np.vstack([*out, p[-2:-1]]))
    n = max(2, round(line.length / step))
    return np.array([line.interpolate(q, normalized=True).coords[0] for q in np.linspace(0, 1, n + 1)])


README_ROW = "| `rivers.json` | The Jordan above and below the lake, and the Meshushim stream: water surface, bed, width and road crossings |"
MASK_ROW = "| `river_mask.png` | 8-bit, same size as the heightmap. White (255) = river water, black = everything else. The lake is in `lake_mask.png` |"
README_SECTION = """## Rivers

`rivers.json` holds each river as spline points about 5 m apart, in Unreal centimetres, in the direction the water flows. Z is the water surface, `bed_z_cm` the planned river bed and `ground_z_cm` the finished ground, which is higher at the fords. The heightmap already has the channels, banks and fords cut in it, so lay the water with `width_m` and turn off anything that carves the ground. `river_mask.png` marks the water. `crossings` gives the place and depth of each ford.
"""


def add_to_readme(path):
    """Add the rivers to the README that the earlier stages write, once."""
    text = path.read_text(encoding="utf-8")
    if "## Rivers" in text:
        return
    lines = text.splitlines()
    last = next(i for i, line in enumerate(lines) if line.startswith("| `roads.geojson`"))
    lines[last + 1:last + 1] = [README_ROW, MASK_ROW]
    path.write_text("\n".join(lines).rstrip("\n") + "\n\n" + README_SECTION, encoding="utf-8")


def build(cfg, h, lake, roads):
    """Work out every river, write rivers.json and return the finished courses."""
    rivers = []
    for v in cfg["rivers"]:
        xy = course(v["points"])
        ix, iy = np.clip(np.rint(xy).astype(int), 0, [h.shape[1] - 1, h.shape[0] - 1]).T
        low = ndimage.minimum_filter(h, 7)[iy, ix]     # the lowest ground beside the line
        wet = lake[iy, ix]
        level = np.where(wet, 0.0, low - v["bank_m"])
        if v["ends"] == "lake":                        # falls to the lake and never rises on the way
            level = np.maximum(np.minimum.accumulate(level), 0.0)
        elif v["ends"] == "crosses the map":
            level = np.minimum.accumulate(level)
        else:                                          # leaves the lake, so it can't stand above it
            level = np.minimum.accumulate(np.minimum(level, 0.0))
        level = ndimage.gaussian_filter1d(level, 3, mode="nearest")
        line = LineString(xy)
        crossings = []
        for r in roads:
            met = shapely.intersection(line, LineString([p[:2] for p in r["points_game_m"]]))
            for p in getattr(met, "geoms", [met]):
                if not p.is_empty and p.geom_type == "Point":
                    k = int(np.hypot(*(xy - [p.x, p.y]).T).argmin())
                    crossings.append({"road": r["name"], "kind": v["crossing"], "at_game_m": [round(p.x, 1), round(p.y, 1)],
                                      "at_unreal_cm": [round(p.x * 100), round(p.y * 100), round(float(level[k]) * 100)],
                                      "ford_depth_m": v["ford_depth_m"]})
        rivers.append({"name": v["name"], "flows": v["flows"], "source": v["source"], "width_m": v["width_m"], "depth_m": v["depth_m"],
                       "length_m": round(line.length), "crossings": crossings,
                       "points_unreal_cm": [[round(x * 100), round(y * 100), round(float(z) * 100)] for (x, y), z in zip(xy, level)],
                       "bed_z_cm": [round(float(z - v["depth_m"]) * 100) for z in level],
                       "ground_z_cm": [round(float(z) * 100) for z in h[iy, ix]]})
        cut = h[iy, ix] - level
        print(f"{v['name']}: {line.length:.0f} m, water from {level[0]:.2f} to {level[-1]:.2f} m, "
              f"ground above the water {np.median(cut[~wet]):.1f} m (most {cut[~wet].max():.1f}), crossings {[(c['road'], c['at_game_m']) for c in crossings]}")
    with open(OUTPUT / "rivers.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump({"units": "Unreal centimetres. Z of a point is the water surface; the lake is at 0", "rivers": rivers}, f, ensure_ascii=False)
    add_to_readme(OUTPUT / "README.md")
    return [np.asarray(r["points_unreal_cm"])[:, :2] / 100 for r in rivers]
