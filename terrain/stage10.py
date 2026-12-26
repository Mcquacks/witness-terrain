"""Stage 10: the settings of the region, and its wild ground.

Splits the land round the lake into settings that each look and feel
different, says what covers the ground that nobody farms, and finds the best
place in each setting to look out from. Nothing in the heightmap changes.
Needs Stage 9's farmland mask.

1. Settings are outlines in params.json (stage10.settings). Land that no
   outline covers joins the nearest one, so every metre has a setting.
2. Wild cover fills everything Stage 9 left alone, in this order: cliff and
   bare rock on steep faces, reeds on the marshy shore, thicket along the
   streams, and otherwise the setting's own cover.
3. Streams are traced from the terrain itself: rain is run downhill, and a
   stream starts where enough land drains through one point. The Jordan
   and the Meshushim stream follow the courses in stage9.rivers.
4. For each setting, points on a coarse grid are tested by looking out in
   every direction. The one that sees the most ground and water is its
   viewpoint, and its longest view is recorded.

Outputs:
- output/settings_mask.png: 8-bit, same size as the heightmap. Setting number, 0 = lake.
- output/wild_cover_mask.png: 8-bit, same size. Cover number, 0 = lake or farmed.
- output/settings.json: each setting's size, farmed share, cover and viewpoint.
"""

import heapq
import json

import numpy as np
from PIL import Image
from scipy import ndimage

from .common import OUTPUT, RENDERS, load_params
from .edges import load_playable
from .rivers import course
from .stage8 import load_heights
from .stage9 import fill, near_lines


def streams(h, lake, min_ha, step=4):
    """True on the coarse cells that at least min_ha of land drains through."""
    hc = ndimage.gaussian_filter(h, 3)[::step, ::step]
    wet = lake[::step, ::step]
    ny, nx = hc.shape
    seen = np.zeros(hc.shape, bool)
    parent = np.full(ny * nx, -1)
    queue, order = [], []
    for y, x in zip(*np.nonzero(wet | (np.pad(np.zeros((ny - 2, nx - 2)), 1, constant_values=1) > 0))):
        heapq.heappush(queue, (hc[y, x], int(y), int(x)))
        seen[y, x] = True
    while queue:                                       # flood inward from the lake and the map edge
        z, y, x = heapq.heappop(queue)
        order.append(y * nx + x)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                a, b = y + dy, x + dx
                if 0 <= a < ny and 0 <= b < nx and not seen[a, b]:
                    seen[a, b] = True
                    parent[a * nx + b] = y * nx + x
                    heapq.heappush(queue, (max(hc[a, b], z), a, b))
    area = np.full(ny * nx, step * step / 1e4)
    for i in reversed(order):
        if parent[i] >= 0:
            area[parent[i]] += area[i]
    return (area.reshape(ny, nx) >= min_ha) & ~wet


def look_out(h, x, y, eye, rays, step=12):
    """(ground seen in m2, longest view in m, its compass bearing) from a point."""
    r = np.arange(step, 3600, step)
    best, seen_area = (0, 0), 0.0
    for i in range(rays):
        t = 2 * np.pi * i / rays
        px, py = np.rint(x + r * np.sin(t)).astype(int), np.rint(y - r * np.cos(t)).astype(int)
        ok = (px >= 0) & (px < h.shape[1]) & (py >= 0) & (py < h.shape[0])
        d = r[ok]
        if not len(d):
            continue
        rise = (h[py[ok], px[ok]] - h[y, x] - eye) / d
        seen = rise >= np.maximum.accumulate(rise) - 1e-9
        seen_area += float((d[seen] * step).sum() * 2 * np.pi / rays)
        far = int(d[seen].max())
        if far > best[0]:
            best = (far, round(np.degrees(t)))
    return seen_area, best[0], best[1]


README_ROWS = [
    "| `settings_mask.png` | 8-bit, same size as the heightmap. Each pixel is a setting number, 0 = lake |",
    "| `wild_cover_mask.png` | 8-bit, same size. What grows where nobody farms, 0 = lake or farmed |",
    "| `settings.json` | Each setting's size, height, farmed share, wild cover and viewpoint, and the cover numbers |",
]
README_SECTION = """## Settings and wild ground

Together `farmland_mask.png` and `wild_cover_mask.png` cover every metre of land exactly once. Wild cover values are 1 cliff and bare rock, 2 reeds and marsh, 3 streamside thicket, 4 open oak woodland, 5 thorny scrub and spring grass, 6 dry grass and low shrubs. The plants that belong to each are in the plan doc.

`settings_mask.png` gives the 16 settings, for choosing foliage, sound, light and weather. Its borders are hard lines: blend over about 40 to 60 m.

Each viewpoint in `settings.json` was found on the bare terrain, without trees or buildings. Keep tall things out of its longest view.
"""


def add_to_readme(path):
    """Add the settings to the README that the earlier stages write, once."""
    text = path.read_text(encoding="utf-8")
    if "## Settings and wild ground" in text:
        return
    text = text.replace(" and `--stage 9` (farmland)", ", `--stage 9` (farmland) and `--stage 10` (settings, wild ground)")
    lines = text.splitlines()
    last = next(i for i, line in enumerate(lines) if line.startswith("| `farmland_mask.png`"))
    lines[last + 1:last + 1] = README_ROWS
    path.write_text("\n".join(lines).rstrip("\n") + "\n\n" + README_SECTION, encoding="utf-8")


def run():
    params = load_params()
    cfg = params["stage10"]
    h = load_heights()
    shape = h.shape
    lake = np.asarray(Image.open(OUTPUT / "lake_mask.png")) > 127
    farm = np.asarray(Image.open(OUTPUT / "farmland_mask.png"))
    grazing = params["stage9"]["crops"]["pasture"]["value"]
    surface = np.where(lake, 0.0, h)
    playable = load_playable()

    setting = np.zeros(shape, np.uint8)
    for s in cfg["settings"]:
        setting[fill(shape, s["outline"]) & (setting == 0)] = s["value"]
    iy, ix = ndimage.distance_transform_edt(setting == 0, return_distances=False, return_indices=True)
    setting = setting[iy, ix]
    setting[lake] = 0

    gy, gx = np.gradient(ndimage.gaussian_filter(h, params["stage9"]["slope_smooth_sigma_m"]))
    slope = np.hypot(gx, gy) * 100
    kinds = cfg["covers"]
    cover = np.zeros(shape, np.uint8)
    for s in cfg["settings"]:
        cover[setting == s["value"]] = kinds[s["wild_cover"]]["value"]
    coarse = streams(h, lake, cfg["stream_min_catchment_ha"])
    line = np.ones(shape, bool)
    ys, xs = np.nonzero(coarse)
    line[ys * 4, xs * 4] = False
    thicket = ndimage.distance_transform_edt(line) <= cfg["stream_thicket_m"]
    for s in cfg["settings"]:                          # on flat delta ground a traced line means little
        if not s.get("trace_streams", True):
            thicket &= setting != s["value"]
    thicket |= near_lines(shape, [(course(v["points"]), v["half_width_m"]) for v in params["stage9"]["rivers"]])
    cover[thicket] = kinds["thicket"]["value"]
    marsh = fill(shape, cfg["marsh"]) & (ndimage.distance_transform_edt(~lake) <= cfg["reed_depth_m"] * 2)
    for t in params["stage9"]["keep_out"]:
        if t["name"] == "Reeds":
            yy, xx = np.ogrid[:shape[0], :shape[1]]
            marsh |= (xx - t["at"][0]) ** 2 + (yy - t["at"][1]) ** 2 <= t["radius_m"] ** 2
    cover[marsh] = kinds["reeds"]["value"]
    cover[slope > cfg["rock_slope_pct"]] = kinds["rock"]["value"]
    cover[lake | (farm > 0)] = 0

    found = []
    step = cfg["view_step_m"]
    for s in cfg["settings"]:
        here = setting == s["value"]
        spots = [(x, y) for y in range(20, shape[0] - 20, step) for x in range(20, shape[1] - 20, step)
                 if here[y, x] and playable[y, x] and slope[y, x] < 35 and h[y, x] <= s.get("view_max_height_m", 1e9)]
        seen, far, bearing, x, y = max((*look_out(surface, x, y, cfg["view_eye_m"], cfg["view_rays"]), x, y) for x, y in spots)
        found.append({
            "value": s["value"], "name": s["name"], "size_m2": int(here.sum()),
            "farmed_share": round(float(((farm > 0) & (farm != grazing) & here).sum() / here.sum()), 2),
            "height_m": [round(float(v), 1) for v in np.percentile(h[here], [5, 95])],
            "wild_cover_m2": {k: int((here & (cover == c["value"])).sum()) for k, c in kinds.items()},
            "viewpoint": {"game_m": [x, y], "unreal_cm": [x * 100, y * 100, round(float(h[y, x]) * 100, 1)],
                          "ground_seen_m2": int(seen), "longest_view_m": far, "bearing_deg": bearing},
        })
        f = found[-1]
        print(f"{s['value']:>2} {s['name']:<36} {f['size_m2']:>8} m2  farmed {f['farmed_share']:.0%}  height {f['height_m']}"
              f"  view from {x},{y}: {far} m toward {bearing}, sees {seen / 1e6:.2f} km2")

    Image.fromarray(setting).save(OUTPUT / "settings_mask.png")
    Image.fromarray(cover).save(OUTPUT / "wild_cover_mask.png")
    data = {"covers": kinds, "settings": [{**f, "outline_game_m": s["outline"]} for f, s in zip(found, cfg["settings"])]}
    with open(OUTPUT / "settings.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(data, fh, indent=1, ensure_ascii=False)
    add_to_readme(OUTPUT / "README.md")
    render(h, lake, setting, cover, farm, params, found)


def render(h, lake, setting, cover, farm, params, found):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource
    from matplotlib.patches import Patch

    def rgb(c):
        return np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)]) / 255

    shade = LightSource(azdeg=315, altdeg=45).hillshade(h, vert_exag=2)[..., None]
    halo = [pe.withStroke(linewidth=3, foreground="white")]
    crops, covers = params["stage9"]["crops"], params["stage10"]["covers"]
    settings = params["stage10"]["settings"]

    zones = np.ones((*h.shape, 3))
    for s in settings:
        zones[setting == s["value"]] = rgb(s["color"])
    ground = np.ones((*h.shape, 3))
    for table, mask in ((covers, cover), (crops, farm)):
        for c in table.values():
            ground[mask == c["value"]] = rgb(c["color"])
    for name, img, title in (("stage10_settings.png", zones, "Settings of the lake region"),
                             ("stage10_land_cover.png", ground, "What grows where: farmland and wild ground")):
        img = img * (0.45 + 0.55 * shade)
        img[lake] = [0.62, 0.77, 0.87]
        fig, ax = plt.subplots(figsize=(12, 17), dpi=140)
        ax.imshow(np.clip(img, 0, 1))
        if name == "stage10_settings.png":
            for s, f in zip(settings, found):
                depth = ndimage.distance_transform_edt(np.pad(setting[::4, ::4] == s["value"], 1))
                cy, cx = np.unravel_index(depth.argmax(), depth.shape)
                ax.annotate(f"{s['value']} {s['name']}".replace(" and ", "\nand "), (np.clip((cx - 1) * 4, 230, h.shape[1] - 9 * len(s["name"])), (cy - 1) * 4), fontsize=11, weight="bold",
                            ha="center", va="center", path_effects=halo)
                x, y = f["viewpoint"]["game_m"]
                t = np.radians(f["viewpoint"]["bearing_deg"])
                ax.annotate("", (x + 130 * np.sin(t), y - 130 * np.cos(t)), (x, y), arrowprops={"arrowstyle": "->", "lw": 2, "color": "#111111"})
                ax.plot(x, y, "o", ms=8, color="#111111", mec="white")
            ax.plot([], [], "o-", color="#111111", label="Viewpoint and its longest view")
            ax.legend(loc="center", bbox_to_anchor=(0.36, 0.5), fontsize=11)
        else:
            ax.legend(handles=[Patch(color=c["color"], label=c["name"]) for c in [*crops.values(), *covers.values()]],
                      loc="center", bbox_to_anchor=(0.36, 0.48), fontsize=11)
        ax.set_xlabel("game metres east")
        ax.set_ylabel("game metres south")
        ax.set_title(title)
        fig.savefig(RENDERS / name, bbox_inches="tight")
        plt.close(fig)
