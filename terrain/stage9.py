"""Stage 9: farmland.

Lays out the fields, gardens, orchards, vineyards, olive groves and grazing
round the lake, for Alex to plant in Unreal. Nothing in the heightmap changes.

How an area is found:
1. Each area is an outline in params.json (stage9.areas), drawn from what the
   ancient sources, digs and surveys say grew where (see DECISIONS.md D78
   onward), and from the farms and fields the plan doc already places.
2. The outline is cut down to the ground that suits its crop: off the water,
   roads, towns, buildings and the Jordan, and no steeper than the crop's
   limit. Specks are dropped, small holes are filled and edges are rounded.
   Outlines are bent by a few metres first, and towns push the fields back
   unevenly, so no field edge is ruler-straight.
3. Where two outlines overlap, the one listed first keeps the ground.
4. Each area then spreads about grow_m metres past its outline, further in
   some places than others, over ground that suits its crop. Between two areas, the ground goes to the nearer one.
5. Checks: size, steepness, overlaps, and that every place in
   stage9.must_be_in falls inside the area it belongs to.

Outputs (game metres, x east, y south; Unreal cm = game m * 100):
- output/farmland.json: every area with its crop, source strength and outline.
- output/farmland.geojson: the same outlines, for viewing or other tools.
- output/farmland_mask.png: 8-bit, same size as the heightmap. The value is
  the crop number, 0 = not farmed. Use it to paint Landscape layers.
"""

import json

import contourpy
import numpy as np
from matplotlib.path import Path as Outline
from PIL import Image
from scipy import ndimage

from .common import OUTPUT, RENDERS, load_params, noise
from .rivers import build as build_rivers
from .stage8 import load_heights, rdp

# Places labelled on the renders: their name in locations.json, and the label
TOWNS = {"Capernaum": "Capernaum", "Chorazin": "Chorazin", "Bethsaida": "Bethsaida", "Magdala": "Magdala",
         "Tiberias": "Tiberias", "Hippos": "Hippos", "Farmsteads": "Farmsteads",
         "Warm springs (Tabgha)": "Tabgha", "Arbel cliffs and caves": "Arbel",
         "Jordan outlet (south edge)": "Jordan outlet"}


def fill(shape, outline):
    """True on every 1 m vertex inside an outline of [x, y] points."""
    pts = np.asarray(outline, float)
    out = np.zeros(shape, bool)
    x0, y0 = np.maximum(np.floor(pts.min(0)).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(pts.max(0)).astype(int) + 1, [shape[1], shape[0]])
    xx, yy = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
    inside = Outline(pts).contains_points(np.column_stack([xx.ravel(), yy.ravel()]))
    out[y0:y1, x0:x1] = inside.reshape(xx.shape)
    return out


def near_lines(shape, lines):
    """True close to any line. `lines` holds (points, distance in metres) pairs;
    a single point is a line of one. Heights on the points are ignored."""
    out = np.zeros(shape, bool)
    for distance in sorted({d for _, d in lines}):
        off = np.ones(shape, bool)
        for points in (p for p, d in lines if d == distance):
            pts = np.asarray(points, float)[:, :2]
            for a, b in zip(pts, np.vstack([pts[1:], pts[-1:]])):
                n = int(np.hypot(*(b - a)) * 2) + 2
                cells = np.rint(a + (b - a) * np.linspace(0, 1, n)[:, None]).astype(int)
                ok = (cells >= 0).all(1) & (cells[:, 0] < shape[1]) & (cells[:, 1] < shape[0])
                off[cells[ok, 1], cells[ok, 0]] = False
        out |= ndimage.distance_transform_edt(off) <= distance
    return out


def drop_small(mask, smallest):
    labels, n = ndimage.label(mask)
    if n == 0:
        return mask
    sizes = np.bincount(labels.ravel())
    keep = sizes >= smallest
    keep[0] = False
    return keep[labels]


def tidy(mask, allowed, sigma, smallest_patch, smallest_hole):
    """Round the edges, fill small holes and drop small patches."""
    out = np.zeros(mask.shape, bool)
    if not mask.any():
        return out
    ys, xs = np.nonzero(mask.any(1))[0], np.nonzero(mask.any(0))[0]
    pad = 20                                           # work on the area's own corner of the map only
    box = (slice(max(ys[0] - pad, 0), ys[-1] + pad), slice(max(xs[0] - pad, 0), xs[-1] + pad))
    mask, allowed = mask[box], allowed[box]
    mask = ndimage.gaussian_filter(mask.astype(float), sigma) > 0.5
    mask = ~drop_small(~mask, smallest_hole) & allowed
    out[box] = drop_small(mask, smallest_patch)
    return out


def outlines(mask, simplify_m):
    """Each patch as {"outer": ring, "holes": [rings]}, in game metres."""
    gen = contourpy.contour_generator(z=np.pad(mask, 1).astype(float), fill_type="OuterOffset")
    polygons, offsets = gen.filled(0.5, 2.0)
    patches = []
    for pts, off in zip(polygons, offsets):
        rings = []
        for a, b in zip(off[:-1], off[1:]):
            ring = np.asarray(pts[a:b]) - 1            # undo the padding
            half = len(ring) // 2                      # a closed ring is simplified in two halves
            ring = np.vstack([rdp(ring[:half + 1], simplify_m)[:-1], rdp(ring[half:], simplify_m)])
            rings.append([[round(float(x), 1), round(float(y), 1)] for x, y in ring])
        patches.append({"outer": rings[0], "holes": rings[1:]})
    return patches


def run():
    params = load_params()
    cfg = params["stage9"]
    h = load_heights()
    shape = h.shape
    lake = np.asarray(Image.open(OUTPUT / "lake_mask.png")) > 127
    gy, gx = np.gradient(ndimage.gaussian_filter(h, cfg["slope_smooth_sigma_m"]))
    slope = np.hypot(gx, gy) * 100
    with open(OUTPUT / "roads.json", encoding="utf-8") as f:
        roads = json.load(f)["roads"]
    with open(OUTPUT / "locations.json", encoding="utf-8") as f:
        places = json.load(f)["places"]

    blocked = ndimage.distance_transform_edt(~lake) <= cfg["shore_buffer_m"]
    lines = [(r["points_game_m"], r["width_m"] / 2 + cfg["road_verge_m"]) for r in roads]
    lines += [(xy, v["half_width_m"]) for xy, v in zip(build_rivers(cfg, h, lake, roads), cfg["rivers"])]
    lines += [([t["at"]], t["radius_m"]) for t in cfg["keep_out"] if "at" in t]
    blocked |= near_lines(shape, lines)
    rng = np.random.default_rng(cfg["edge_seed"])
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    by, bx = (np.rint(i + cfg["edge_bend_m"] * noise(shape, cfg["edge_bend_scale_m"], rng)).astype(int) for i in (yy, xx))
    by, bx = np.clip(by, 0, shape[0] - 1), np.clip(bx, 0, shape[1] - 1)
    towns = np.zeros(shape, bool)
    for t in cfg["keep_out"]:
        if "outline" in t:
            towns |= fill(shape, t["outline"])
    margin = np.clip(cfg["town_margin_m"] * (0.5 + 0.5 * noise(shape, cfg["edge_bend_scale_m"], rng)), 0, None)
    blocked |= ndimage.distance_transform_edt(~towns) <= margin
    m = cfg["map_edge_m"]
    blocked[:m] = blocked[-m:] = blocked[:, :m] = blocked[:, -m:] = True

    crops = cfg["crops"]
    taken = blocked.copy()
    cores, limits = [], []
    for a in cfg["areas"]:
        limits.append(a.get("max_slope_pct", crops[a["crop"]]["max_slope_pct"]))
        inside = fill(shape, a["envelope"])[by, bx]
        free = inside & ~taken
        core = tidy(free & (slope <= limits[-1]), free, cfg["round_sigma_m"], cfg["smallest_patch_m2"], cfg["smallest_hole_m2"])
        if not core.any():
            raise SystemExit(f"{a['id']} {a['name']}: no ground left after the checks")
        taken |= ndimage.binary_dilation(core, iterations=cfg["gap_m"])
        cores.append(core)

    uneven = np.clip(0.7 + 0.35 * noise(shape, cfg["edge_bend_scale_m"] / 2, rng), 0, 1.4)
    # Spread every area at once, so that neighbours meet halfway
    label = np.zeros(shape, np.uint8)
    for i, core in enumerate(cores, 1):
        label[core] = i
    distance, (iy, ix) = ndimage.distance_transform_edt(label == 0, return_indices=True)
    nearest = label[iy, ix]
    edge = (ndimage.maximum_filter(nearest, 2 * (cfg["gap_m"] // 2) + 1) != ndimage.minimum_filter(nearest, 2 * (cfg["gap_m"] // 2) + 1))

    # A valley rim, road or shore can be dead straight, so fields stop at uneven distances short of them
    limit_at = np.array([0, *limits], np.float32)[nearest]
    grow_at = np.array([0, *(a.get("grow_m", cfg["grow_m"]) for a in cfg["areas"])], np.float32)[nearest]
    usable = (label > 0) | (~blocked & (slope <= limit_at) & (distance <= grow_at * uneven))
    usable = ~drop_small(~usable, cfg["smallest_hole_m2"] * 4)
    setback = np.clip(cfg["edge_setback_m"] * (0.4 + noise(shape, cfg["edge_setback_scale_m"], rng)), 0, None)
    from_open = ndimage.distance_transform_edt(usable)

    mask = np.zeros(shape, np.uint8)
    areas = []
    for i, (a, core, limit) in enumerate(zip(cfg["areas"], cores, limits), 1):
        crop = crops[a["crop"]]
        room = core | ((nearest == i) & ~edge & ~blocked & (distance <= a.get("grow_m", cfg["grow_m"]) * uneven))
        room &= from_open > setback * a.get("setback", crop.get("setback", 1))
        cells = tidy((core & room) | (room & (slope <= limit)), room, cfg["round_sigma_m"], cfg["smallest_patch_m2"], cfg["smallest_hole_m2"])
        mask[cells] = crop["value"]
        # The label point is the spot deepest inside the area
        depth = ndimage.distance_transform_edt(cells)
        cy, cx = np.unravel_index(depth.argmax(), shape)
        if "label_at" in a and depth[a["label_at"][1], a["label_at"][0]] >= 5:   # keeps the plan doc's positions
            cx, cy = a["label_at"]
        patches = outlines(cells, cfg["simplify_m"])
        areas.append({
            "id": a["id"], "name": a["name"], "crop": a["crop"], "source_strength": a["evidence"],
            "farmed_by": a["who"], "why": a["why"],
            "centre_game_m": [int(cx), int(cy)],
            "centre_unreal_cm": [int(cx) * 100, int(cy) * 100, round(float(h[cy, cx]) * 100, 1)],
            "size_m2": int(cells.sum()),
            "slope_pct": {"mean": round(float(slope[cells].mean()), 1), "p95": round(float(np.percentile(slope[cells], 95)), 1)},
            "patches_game_m": patches,
            "patches_unreal_cm": [{"outer": [[round(x * 100), round(y * 100)] for x, y in p["outer"]],
                                   "holes": [[[round(x * 100), round(y * 100)] for x, y in q] for q in p["holes"]]}
                                  for p in patches],
        })
        cells_ok = not (cells & blocked).any()
        print(f"{a['id']:>3} {a['name']:<34} {a['crop']:<8} {cells.sum():>7} m2  (core {core.sum()})"
              f"  slope {areas[-1]['slope_pct']['mean']}%  {len(patches)} patches  centre {cx},{cy}" + ("" if cells_ok else "  OVERLAPS"))

    by_id = {a["id"]: a for a in cfg["areas"]}
    for m in cfg["must_be_in"]:
        x, y = m["at"]
        want = crops[by_id[m["area"]]["crop"]]["value"]
        near = mask[max(y - 8, 0):y + 9, max(x - 8, 0):x + 9]
        if want not in near:
            raise SystemExit(f"{m['name']} at {x}, {y} is not in {m['area']}")
    print("Every fixed farm place falls in its area.")

    points = [{**p, "unreal_cm": [p["at"][0] * 100, p["at"][1] * 100, round(float(h[p["at"][1], p["at"][0]]) * 100, 1)]}
              for p in cfg["points"]]
    data = {
        "units": {"game": "metres, x east, y south, origin NW corner", "unreal": "centimetres: X = game x * 100, Y = game y * 100"},
        "crops": crops, "areas": areas, "points": points,
    }
    with open(OUTPUT / "farmland.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False)
    features = []
    for a in areas:
        close = [[r + r[:1] for r in [p["outer"], *p["holes"]]] for p in a["patches_game_m"]]
        features.append({"type": "Feature",
                         "properties": {k: a[k] for k in ("id", "name", "crop", "source_strength", "farmed_by")},
                         "geometry": {"type": "MultiPolygon", "coordinates": close}})
    with open(OUTPUT / "farmland.geojson", "w", encoding="utf-8", newline="\n") as f:
        json.dump({"type": "FeatureCollection", "features": features}, f, ensure_ascii=False)
    Image.fromarray(mask).save(OUTPUT / "farmland_mask.png")

    add_to_readme(OUTPUT / "README.md")

    land = int((~lake).sum())
    totals = {k: int((mask == c["value"]).sum()) for k, c in crops.items()}
    report = {"land_m2": land, "crops_m2": totals, "farmed_share_of_land": round(sum(v for k, v in totals.items() if k != "pasture") / land, 3),
              "areas": [{k: a[k] for k in ("id", "name", "crop", "source_strength", "centre_game_m", "size_m2", "slope_pct")} for a in areas]}
    with open(RENDERS / "stage9_report.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)
    print(totals, f"farmed {report['farmed_share_of_land']:.0%} of the land")
    render(h, lake, mask, crops, areas, points, roads, places)


README_ROWS = [
    '| `farmland.json` | Every farm area: crop, who farms it, how strong the evidence is, and its outline in game metres and Unreal cm |',
    '| `farmland.geojson` | The same outlines in game metres, for viewing or other tools |',
    '| `farmland_mask.png` | 8-bit, same size as the heightmap. Each pixel is a crop number, 0 = not farmed (see Farmland below). It looks almost black in an image viewer |',
]
README_SECTION = """## Farmland

`farmland_mask.png` lines up with the heightmap pixel for pixel. Its values are 1 wheat and barley, 2 vegetable gardens, 3 flax, 4 fruit orchards, 5 vineyards, 6 olive groves, 7 grazing. Split it into one mask per value to paint Landscape layers or to drive foliage (PCG).

`farmland.json` has one entry per area. `patches_unreal_cm` holds its outlines (`outer`, and any `holes` that are too steep to farm). The areas stop short of roads, buildings and the shore, but only show where a crop belongs: break them into small plots with stone walls and paths.
"""


def add_to_readme(path):
    """Add the farmland to the README that Stages 5, 7 and 8 write, once."""
    text = path.read_text(encoding="utf-8")
    if "## Farmland" in text:
        return
    text = text.replace(" and `--stage 8` (roads)", ", `--stage 8` (roads) and `--stage 9` (farmland)")
    lines = text.splitlines()
    last = next(i for i, line in enumerate(lines) if line.startswith("| `roads.geojson`"))
    lines[last + 1:last + 1] = README_ROWS
    path.write_text("\n".join(lines).rstrip("\n") + "\n\n" + README_SECTION, encoding="utf-8")


def render(h, lake, mask, crops, areas, points, roads, places):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource
    from matplotlib.patches import Patch

    shade = LightSource(azdeg=315, altdeg=45).hillshade(h, vert_exag=2)
    img = np.repeat((0.55 + 0.45 * shade)[..., None], 3, axis=2) * np.array([0.93, 0.90, 0.84])
    for c in crops.values():
        on = mask == c["value"]
        rgb = np.array([int(c["color"][i:i + 2], 16) for i in (1, 3, 5)]) / 255
        a = 0.45 if c["name"] == "Grazing" else 0.8
        img[on] = (1 - a) * img[on] + a * rgb * (0.7 + 0.3 * shade[on][:, None])
    img[lake] = [0.62, 0.77, 0.87]
    halo = [pe.withStroke(linewidth=2.6, foreground="white")]
    views = {
        "stage9_farmland.png": (0, h.shape[1], 0, h.shape[0]),        # x0, x1, y0, y1
        "stage9_farmland_north.png": (650, 2100, 0, 830),
        "stage9_farmland_west.png": (0, 900, 430, 1850),
    }
    for name, (x0, x1, y0, y1) in views.items():
        whole = name == "stage9_farmland.png"
        wide = 12 if whole else 14 if x1 - x0 > y1 - y0 else 10
        fig, ax = plt.subplots(figsize=(wide, wide * (y1 - y0) / (x1 - x0) + 0.5), dpi=150)
        ax.imshow(np.clip(img, 0, 1), interpolation="nearest" if not whole else "antialiased")
        for r in roads:
            pts = np.array(r["points_game_m"])
            ax.plot(pts[:, 0], pts[:, 1], color="#5b4636", lw=1.6 if r["kind"] == "main" else 0.9)
        for p in places:
            x, y = p["game_x_m"], p["game_y_m"]
            if p["name"] in TOWNS and x0 < x < x1 and y0 < y < y1:
                ax.annotate(TOWNS[p["name"]], (x, y), fontsize=11, weight="bold", ha="center", color="#222222", path_effects=halo)
        for a in areas:
            x, y = a["centre_game_m"]
            if x0 < x < x1 and y0 < y < y1:
                text = a["id"] if whole else f"{a['id']} {a['name']}"
                ax.annotate(text, (x, y), fontsize=8.5 if whole else 7.5, ha="center", va="center", weight="bold",
                            color="#1d1d1d", path_effects=halo)
        for p in points:
            x, y = p["at"]
            if x0 < x < x1 and y0 < y < y1:
                ax.plot(x, y, "s", ms=4 if whole else 6, color="#111111", mec="white", mew=0.8)
                if not whole:
                    ax.annotate(p["name"], (x, y), fontsize=7, style="italic", xytext=(5, -11 if "press" in p["name"] else 5), textcoords="offset points", path_effects=halo)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y1, y0)
        ax.set_xlabel("game metres east")
        ax.set_ylabel("game metres south")
        ax.legend(handles=[Patch(color=c["color"], label=c["name"]) for c in crops.values()],
                  loc="center" if whole else "lower center" if wide == 14 else "upper right", fontsize=10, framealpha=0.95,
                  bbox_to_anchor=(0.6, 0.45) if whole else None)
        ax.set_title("Farmland round the lake")
        fig.tight_layout()
        fig.savefig(RENDERS / name, bbox_inches="tight")
        plt.close(fig)
