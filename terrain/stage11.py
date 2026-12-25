"""Stage 11: soft versions of Stage 10's masks, so no setting ends at a line.

Turns the hard setting and wild cover masks into weight maps, one image per
layer, that fade into each other. Nothing in the heightmap changes. Needs the
masks from Stages 9 and 10.

1. The borders are bent first: gently at random, and along the slopes and
   gullies, so the fade never runs in an even band.
2. Settings are blurred, more on flat open ground than on broken ground.
3. The main wild covers (oak, scrub, dry grass) are bent and blurred on their
   own, so plants don't change at the same place as the setting does. Clumps
   are added, so plants from one side turn up well inside the other.
4. Rock, reeds and thicket follow something real, so they only get a narrow
   soft edge. Fields and the shoreline stay sharp.

Outputs, all 8-bit and the same size as the heightmap:
- output/blend/setting_NN_*.png: the setting weights add up to 255 on land.
- output/blend/wild_N_*.png: the cover weights add up to 255 on wild ground
  and are 0 on farmed ground and in the lake.
"""

import numpy as np
from PIL import Image
from scipy import ndimage

from .common import OUTPUT, RENDERS, load_params
from .stage8 import load_heights

BLEND = OUTPUT / "blend"


def noise(shape, scale, rng):
    """Smooth random field, about -2 to 2, with bumps roughly scale metres wide."""
    step = max(1, int(scale / 4))
    small = rng.standard_normal((shape[0] // step + 9, shape[1] // step + 9)).astype(np.float32)
    small = ndimage.gaussian_filter(small, scale / step / 2)
    small /= small.std()
    yy, xx = np.mgrid[:shape[0], :shape[1]].astype(np.float32)
    return ndimage.map_coordinates(small, [yy / step + 4, xx / step + 4], order=1)


def bend(mask, h, cfg, rng):
    """The mask read through a map that is pushed about by noise and by the ground's shape."""
    relief = ndimage.gaussian_filter(h, 6) - ndimage.gaussian_filter(h, 40)
    gy, gx = np.gradient(ndimage.gaussian_filter(relief, 6))
    size = np.hypot(gx, gy) + 1e-6
    push = cfg["follow_ground_m"] * np.tanh(size * 15) / size
    yy, xx = np.mgrid[:h.shape[0], :h.shape[1]].astype(np.float32)
    wander = cfg["wander_m"]
    y = yy + gy * push + wander * noise(h.shape, cfg["wander_scale_m"], rng)
    x = xx + gx * push + wander * noise(h.shape, cfg["wander_scale_m"], rng)
    y = np.clip(np.rint(y), 0, h.shape[0] - 1).astype(int)
    x = np.clip(np.rint(x), 0, h.shape[1] - 1).astype(int)
    return mask[y, x]


def soften(mask, values, sigma):
    """One float layer per value, blurred."""
    return np.stack([ndimage.gaussian_filter((mask == v).astype(np.float32), sigma, mode="nearest") for v in values])


def to_bytes(layers, where):
    """Weights as 0-255 that add up to exactly 255 wherever `where` is true, and 0 elsewhere."""
    layers = layers / np.maximum(layers.sum(0), 1e-6)
    out = np.floor(layers * 255 + 0.5).astype(np.int16)
    top = layers.argmax(0)[None]
    np.put_along_axis(out, top, np.take_along_axis(out, top, 0) + 255 - out.sum(0)[None], 0)
    out[:, ~where] = 0
    return out.astype(np.uint8)


README_ROWS = [
    "| `blend/setting_*.png` | 8-bit, same size, one image per setting. How strongly that setting applies, 0 to 255. Soft version of `settings_mask.png` |",
    "| `blend/wild_*.png` | 8-bit, same size, one image per wild cover. Soft version of `wild_cover_mask.png` |",
]
README_SECTION = """## Soft blends

Use the images in `blend/` to paint and plant, so that no setting ends at a visible line. Use `settings_mask.png` and `wild_cover_mask.png` only where one clear answer is needed, such as which sound or weather area the player is in.

- The 11 `setting_*` weights add up to 255 everywhere on land. Use them to mix ground colour, grass, light and haze.
- The 6 `wild_*` weights add up to 255 on wild ground, and are 0 on fields and in the lake. Use them as Landscape layer weights or as foliage density.
- Fields keep the sharp edges in `farmland_mask.png`, because walls and terraces are sharp in life too.
"""


def add_to_readme(path):
    """Add the soft blends to the README that the earlier stages write, once."""
    text = path.read_text(encoding="utf-8")
    if "## Soft blends" in text:
        return
    text = text.replace(" and `--stage 10` (settings, wild ground)", ", `--stage 10` (settings, wild ground) and `--stage 11` (soft blends)")
    text = text.replace("Its borders are hard lines: blend over about 40 to 60 m.", "Its borders are hard lines. The soft version is in `blend/` (see Soft blends below).")
    lines = text.splitlines()
    last = next(i for i, line in enumerate(lines) if line.startswith("| `settings.json`"))
    lines[last + 1:last + 1] = README_ROWS
    path.write_text("\n".join(lines).rstrip("\n") + "\n\n" + README_SECTION, encoding="utf-8")


def run():
    params = load_params()
    cfg = params["stage11"]
    kinds = params["stage10"]["covers"]
    zones = params["stage10"]["settings"]
    h = load_heights().astype(np.float32)
    land = np.asarray(Image.open(OUTPUT / "lake_mask.png")) <= 127
    setting = np.asarray(Image.open(OUTPUT / "settings_mask.png"))
    cover = np.asarray(Image.open(OUTPUT / "wild_cover_mask.png"))
    wild = cover > 0
    rng = np.random.default_rng(cfg["seed"])

    iy, ix = ndimage.distance_transform_edt(~land, return_distances=False, return_indices=True)
    filled = setting[iy, ix]                           # carry the settings out over the lake, so the shore isn't an edge
    gy, gx = np.gradient(ndimage.gaussian_filter(h, 15))
    flat = np.clip(1 - np.hypot(gx, gy) * 100 / cfg["open_slope_pct"], 0, 1)
    flat = ndimage.gaussian_filter(flat, 30)

    values = [s["value"] for s in zones]
    bent = bend(filled, h, cfg, rng)
    narrow, wide = (soften(bent, values, cfg[k]) for k in ("sigma_broken_m", "sigma_open_m"))
    settings = to_bytes(narrow * (1 - flat) + wide * flat, land)
    del narrow, wide

    names = list(kinds)
    of_setting = np.zeros(256, np.uint8)
    for s in zones:
        of_setting[s["value"]] = kinds[s["wild_cover"]]["value"]
    main = sorted({int(of_setting[v]) for v in values})
    layers = np.zeros((len(names), *h.shape), np.float32)
    soft = soften(bend(of_setting[filled], h, cfg, rng), main, cfg["sigma_cover_m"])
    for v, w in zip(main, soft):                       # clumps: only matter where two covers already mix
        layers[v - 1] = w * np.exp(cfg["clump_strength"] * noise(h.shape, cfg["clump_scale_m"], rng))
    layers /= layers.sum(0)
    for v in range(1, len(names) + 1):
        if v in main:
            continue
        near = ndimage.gaussian_filter(wild.astype(np.float32), cfg["sigma_edge_m"])
        w = ndimage.gaussian_filter((cover == v).astype(np.float32), cfg["sigma_edge_m"]) / np.maximum(near, 1e-3)
        w = np.where(wild, np.clip(w, 0, 1), 0)
        layers *= 1 - w
        layers[v - 1] += w
    covers = to_bytes(layers, wild)

    BLEND.mkdir(exist_ok=True)
    for s, w in zip(zones, settings):
        slug = s["name"].lower().replace("-", " ").replace(" ", "_")
        Image.fromarray(w).save(BLEND / f"setting_{s['value']:02}_{slug}.png")
    for k, w in zip(names, covers):
        Image.fromarray(w).save(BLEND / f"wild_{kinds[k]['value']}_{k}.png")
    add_to_readme(OUTPUT / "README.md")
    check(settings, covers, setting, cover, land, wild, zones, names)
    render(h, land, setting, settings, cover, covers, params)


def check(settings, covers, setting, cover, land, wild, zones, names):
    """Stop if a weight is in the wrong place, and report how soft the result is."""
    total, planted = settings.sum(0, dtype=int), covers.sum(0, dtype=int)
    assert (total[land] == 255).all() and (total[~land] == 0).all(), "setting weights"
    assert (planted[wild] == 255).all() and (planted[~wild] == 0).all(), "cover weights"
    step = 0
    for w in settings.astype(np.int16):
        for d, both in ((np.abs(np.diff(w, axis=0)), land[1:] & land[:-1]), (np.abs(np.diff(w, axis=1)), land[:, 1:] & land[:, :-1])):
            step = max(step, int(d[both].max()))
    print(f"largest change between neighbouring metres, any setting: {step} of 255")
    for s, w in zip(zones, settings):
        here = setting == s["value"]
        print(f"{s['value']:>2} {s['name']:<36} pure {(w[here] >= 230).mean():.0%}  still the main setting {(w[here] >= 128).mean():.0%}"
              f"  area kept {w.sum() / 255 / here.sum():.0%}")
    for i, k in enumerate(names):
        print(f"wild {k:<8} hard {(cover == i + 1).sum() / land.sum():.1%}  soft {covers[i].sum() / 255 / land.sum():.1%}")


def render(h, land, setting, settings, cover, covers, params):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource

    def rgb(c):
        return np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)], np.float32) / 255

    shade = LightSource(azdeg=315, altdeg=45).hillshade(h, vert_exag=2)[..., None]
    farm = np.asarray(Image.open(OUTPUT / "farmland_mask.png"))
    zones, kinds = params["stage10"]["settings"], params["stage10"]["covers"].values()
    images = []
    for table, hard, soft in ((zones, setting, settings), (kinds, cover, covers)):
        a, b = np.zeros((*h.shape, 3), np.float32), np.zeros((*h.shape, 3), np.float32)
        for item, w in zip(table, soft):
            a[hard == item["value"]] = rgb(item["color"])
            b += w[..., None] / 255 * rgb(item["color"])
        for img in (a, b):
            if table is kinds:
                for c in params["stage9"]["crops"].values():
                    img[farm == c["value"]] = rgb("#f4efe2")
            img *= 0.45 + 0.55 * shade
            img[~land] = [0.62, 0.77, 0.87]
            images.append(np.clip(img, 0, 1))
    fig, axes = plt.subplots(1, 2, figsize=(17, 12.5), dpi=120)
    for ax, img, title in zip(axes, images[:2], ("Before: hard borders", "After: settings fade into each other")):
        ax.imshow(img)
        ax.set_title(title, fontsize=15)
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(RENDERS / "stage11_settings_soft.png")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(17, 12.5), dpi=120)
    for ax, img, title in zip(axes, images[2:], ("Before: wild ground, hard borders", "After: plants mix and clump (fields are pale)")):
        ax.imshow(img)
        ax.set_title(title, fontsize=15)
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(RENDERS / "stage11_wild_soft.png")
    plt.close(fig)
