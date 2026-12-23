"""Stage 6: look at it.

Everything here is read from the exported files (output/heightmap.png,
lake_mask.png, import_settings.json, locations.json), not from the build's
in-memory grids, so it shows what Unreal will get.

1. Three perspective views, lake filled at height 0:
   - from Capernaum looking south down the lake;
   - from a boat on the lake looking west at Arbel;
   - from Hippos looking west across the water.
   The renderer is a plain heightfield ray-caster: for each screen column a
   ray is marched across the grid, each sample is projected to a screen row,
   and the nearest sample that rises above everything in front of it paints
   the pixels it uncovers (a "y-buffer"). Distance haze, sky gradient, no
   textures or noise.
2. Arbel's cliff drop, measured on a profile through the steepest cell near
   Arbel, along the slope's direction.
3. Simple artefact checks: spikes (a cell far from its neighbours' median),
   terraces (flat steps in the land's height histogram), and the shoreline
   (lake mask edge against the heights).
"""

import json
import math

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import LightSource, LinearSegmentedColormap
from PIL import Image
from scipy import ndimage

from .common import OUTPUT, RENDERS, load_params


# ---------------------------------------------------------------------------
# Load the exported files
# ---------------------------------------------------------------------------

def load_exports():
    with open(OUTPUT / "import_settings.json", encoding="utf-8") as f:
        s = json.load(f)
    v = np.asarray(Image.open(OUTPUT / "heightmap.png")).astype(np.float64)
    h = (s["location_cm"]["z"] + (v - 32768) * s["scale"]["z"] / 128) / 100   # game metres
    water = np.asarray(Image.open(OUTPUT / "lake_mask.png")) == 255
    with open(OUTPUT / "locations.json", encoding="utf-8") as f:
        places = {p["name"]: p for p in json.load(f)["places"]}
    return h, water, places


# ---------------------------------------------------------------------------
# Colours
# ---------------------------------------------------------------------------

def surface_colours(h, water, p6):
    """Per-cell RGB: land coloured by height and lit by the sun; water flat blue."""
    land_cmap = LinearSegmentedColormap.from_list("land", p6["land_colours"])
    ls = LightSource(azdeg=p6["sun_azimuth_deg"], altdeg=p6["sun_altitude_deg"])
    shade = ls.hillshade(h, vert_exag=1, dx=1, dy=1)                       # 0..1, true slopes
    base = land_cmap(np.clip(h / p6["land_colour_top_m"], 0, 1))[..., :3]
    rgb = base * (0.35 + 0.75 * shade[..., None])
    # Water: one colour, a little darker over deeper water, so the shelf shows.
    depth = np.clip(-h, 0, None)
    shallow, deep = np.array(p6["water_shallow"]), np.array(p6["water_deep"])
    t = np.clip(depth / 7.0, 0, 1)[..., None]
    wrgb = shallow * (1 - t) + deep * t
    rgb[water] = wrgb[water]
    return np.clip(rgb, 0, 1)


# ---------------------------------------------------------------------------
# Renderer
# ---------------------------------------------------------------------------

def render_view(h, water, rgb, cam, p6):
    """Heightfield ray-cast from cam = {x, y, eye_z, yaw_deg, pitch_deg}.

    yaw: 0 = east (+X), 90 = south (+Y), 180 = west, 270 = north.
    Returns an H x W x 3 image.
    """
    W, H = p6["image_size"]
    fov = math.radians(p6["fov_deg"])
    focal = (W / 2) / math.tan(fov / 2)
    horizon = H / 2 + focal * math.tan(math.radians(cam.get("pitch_deg", 0.0)))

    ground = np.where(water, 0.0, h)               # lake filled at height 0
    ny, nx = ground.shape

    # Ray directions, one per column.
    yaw = math.radians(cam["yaw_deg"])
    offs = np.arctan((np.arange(W) + 0.5 - W / 2) / focal)    # angle from the view axis
    dirx, diry = np.cos(yaw + offs), np.sin(yaw + offs)

    # Distances along each ray: fine near the camera, coarser far away.
    d, dists = p6["near_m"], []
    while d < p6["far_m"]:
        dists.append(d)
        d += p6["step_base_m"] + d * p6["step_growth"]
    dists = np.array(dists)

    px = cam["x"] + dists[:, None] * dirx[None, :]            # steps x columns
    py = cam["y"] + dists[:, None] * diry[None, :]
    inside = (px >= 0) & (px <= nx - 1) & (py >= 0) & (py <= ny - 1)
    pxc, pyc = np.clip(px, 0, nx - 1), np.clip(py, 0, ny - 1)
    zs = ndimage.map_coordinates(ground, [pyc.ravel(), pxc.ravel()], order=1).reshape(px.shape)
    cols = np.stack([ndimage.map_coordinates(rgb[..., k], [pyc.ravel(), pxc.ravel()], order=1)
                     .reshape(px.shape) for k in range(3)], axis=-1)

    # Project: depth along the view axis (no fisheye), then screen row.
    zview = dists[:, None] * np.cos(offs)[None, :]
    rows = horizon - (zs - cam["eye_z"]) / zview * focal
    rows = np.where(inside, rows, np.inf)

    # Haze towards the sky colour with distance.
    haze = 1 - np.exp(-dists / p6["haze_m"])
    sky_h = np.array(p6["sky_horizon"])
    cols = cols * (1 - haze[:, None, None]) + sky_h * haze[:, None, None]

    # Sky: gradient from horizon colour (at the horizon) to top colour.
    yy = np.arange(H)[:, None]
    t = np.clip((horizon - yy) / (H / 2), 0, 1)[..., None]
    img = np.broadcast_to(sky_h * (1 - t) + np.array(p6["sky_top"]) * t, (H, W, 3)).copy()

    # Y-buffer: in each column, pixel row r shows the first step whose
    # running-minimum row reaches r.
    run_min = np.minimum.accumulate(rows, axis=0)              # non-increasing down the steps
    pix = np.arange(H)
    for c in range(W):
        m = run_min[:, c]
        # first step s with m[s] <= r  <=>  searchsorted on -m (non-decreasing)
        s_idx = np.searchsorted(-m, -(pix + 0.5), side="left")
        hit = s_idx < len(m)
        img[hit, c] = cols[s_idx[hit], c]
    return np.clip(img, 0, 1)


# ---------------------------------------------------------------------------
# Measurements
# ---------------------------------------------------------------------------

def arbel_cliff(h, arbel_xy, p6):
    """Cliff drop on a profile through the steepest cell near Arbel.

    Find the steepest land cell within search_m of Arbel; run a straight line
    through it along the downhill direction; the top is the highest point on
    the uphill half, the foot the lowest on the downhill half.
    """
    r = p6["arbel_search_m"]
    x0, y0 = int(round(arbel_xy[0])), int(round(arbel_xy[1]))
    gy, gx = np.gradient(h)
    slope = np.hypot(gx, gy)
    ys, xs = slice(max(0, y0 - r), y0 + r + 1), slice(max(0, x0 - r), x0 + r + 1)
    j, i = np.unravel_index(np.argmax(slope[ys, xs]), slope[ys, xs].shape)
    j += ys.start
    i += xs.start
    ux, uy = -gx[j, i], -gy[j, i]
    n = math.hypot(ux, uy)
    ux, uy = ux / n, uy / n                                    # downhill unit vector
    half = p6["arbel_profile_half_m"]
    t = np.arange(-half, half + 0.25, 0.25)                    # negative = uphill
    zx, zy = i + ux * t, j + uy * t
    z = ndimage.map_coordinates(h, [zy, zx], order=1)
    up, down = t <= 0, t >= 0
    k_top = np.argmax(np.where(up, z, -np.inf))
    k_foot = np.argmin(np.where(down, z, np.inf))
    run = float(t[k_foot] - t[k_top])
    seg = (t >= t[k_top]) & (t <= t[k_foot])
    local = np.degrees(np.arctan(np.abs(np.gradient(z[seg], 0.25))))
    return {
        "steepest_cell_game_xy": [int(i), int(j)],
        "downhill_direction_xy": [round(ux, 3), round(uy, 3)],
        "faces": compass(ux, uy),
        "top_game_xy": [round(float(zx[k_top]), 1), round(float(zy[k_top]), 1)],
        "top_m": round(float(z[k_top]), 2),
        "foot_game_xy": [round(float(zx[k_foot]), 1), round(float(zy[k_foot]), 1)],
        "foot_m": round(float(z[k_foot]), 2),
        "drop_m": round(float(z[k_top] - z[k_foot]), 2),
        "horizontal_m": round(run, 1),
        "mean_slope_deg": round(math.degrees(math.atan((z[k_top] - z[k_foot]) / run)), 1),
        "steepest_slope_deg": round(float(local.max()), 1),
        "profile": (t, z, t[k_top], t[k_foot]),
    }


def compass(ux, uy):
    """Direction a slope faces, from its downhill vector (+Y = south)."""
    ang = (math.degrees(math.atan2(-uy, ux)) + 360) % 360       # 0 = east, 90 = north
    names = ["east", "north-east", "north", "north-west", "west", "south-west", "south", "south-east"]
    return names[int(((ang + 22.5) % 360) // 45)]


def artefact_checks(h, water, p6):
    """Numbers for spikes, terraces and the shoreline."""
    land = ~water
    # Spikes: a cell far from the median of its 3 x 3 neighbourhood.
    med = ndimage.median_filter(h, size=3)
    dev = np.abs(h - med)
    spikes = int((dev[land] > p6["spike_threshold_m"]).sum())
    # Terraces: the 30 m data's stepping would pile land heights onto a few
    # levels. Compare the land height histogram (0.1 m bins) with a smoothed
    # copy of itself: big spikes = terraces.
    hl = h[land]
    bins = np.arange(np.floor(hl.min()), np.ceil(hl.max()) + 0.1, 0.1)
    counts, _ = np.histogram(hl, bins=bins)
    smooth = ndimage.uniform_filter1d(counts.astype(float), size=21)
    ratio = counts[smooth > 1000] / smooth[smooth > 1000]
    # Shoreline: land cells next to water that sit below the water.
    ring = ndimage.binary_dilation(water) & land
    labels, n_water = ndimage.label(water)
    return {
        "spike_threshold_m": p6["spike_threshold_m"],
        "max_deviation_from_neighbours_m": round(float(dev[land].max()), 3),
        "land_spike_cells": spikes,
        "height_histogram_peak_ratio": round(float(ratio.max()), 3),
        "shore_land_below_water_cells": int((h[ring] < 0).sum()),
        "shore_land_min_m": round(float(h[ring].min()), 3),
        "water_bodies": int(n_water),
        "max_land_slope_deg": round(float(np.degrees(np.arctan(np.hypot(*np.gradient(h))[land].max()))), 1),
    }


# ---------------------------------------------------------------------------
# Stage entry
# ---------------------------------------------------------------------------

def run():
    params = load_params()
    p6 = params["stage6"]
    h, water, places = load_exports()
    rgb = surface_colours(h, water, p6)

    def ground_at(x, y):
        return float(ndimage.map_coordinates(np.where(water, 0.0, h), [[y], [x]], order=1)[0])

    views = []
    for v in p6["views"]:
        cam = dict(v)
        if "place" in cam:                                     # stand on a named place
            p = places[cam["place"]]
            cam["x"], cam["y"] = p["game_x_m"], p["game_y_m"]
        if "stand_at" in cam:                     # a spot near the place, e.g. a town's edge
            cam["x"], cam["y"] = cam["stand_at"]
        if "look_at" in cam:                                   # aim at a place or a point
            tx, ty = cam["look_at"] if isinstance(cam["look_at"], list) else \
                (places[cam["look_at"]]["game_x_m"], places[cam["look_at"]]["game_y_m"])
            cam["yaw_deg"] = math.degrees(math.atan2(ty - cam["y"], tx - cam["x"]))
        cam["ground_m"] = ground_at(cam["x"], cam["y"])
        cam["eye_z"] = cam["ground_m"] + cam["eye_height_m"]
        img = render_view(h, water, rgb, cam, p6)
        out = RENDERS / v["file"]
        fig, ax = plt.subplots(figsize=(p6["image_size"][0] / 100, p6["image_size"][1] / 100 + 0.5), dpi=100)
        ax.imshow(img)
        ax.set_axis_off()
        ax.set_title(f"{v['title']}\neye at game ({cam['x']:.0f}, {cam['y']:.0f}), "
                     f"{cam['eye_z']:.1f} m ({cam['eye_height_m']} m above "
                     f"{'water' if cam['ground_m'] == 0 else 'ground'}), heading {heading(cam['yaw_deg'])}, "
                     f"{p6['fov_deg']}° field of view", fontsize=10)
        fig.tight_layout()
        fig.savefig(out)
        plt.close(fig)
        views.append({"file": v["file"], "eye_game_xyz": [round(cam["x"], 1), round(cam["y"], 1),
                                                          round(cam["eye_z"], 2)],
                      "heading": heading(cam["yaw_deg"]), "heading_deg_from_north": round((cam["yaw_deg"] + 90) % 360, 1)})

    arbel = arbel_cliff(h, (places["Arbel cliffs and caves"]["game_x_m"],
                            places["Arbel cliffs and caves"]["game_y_m"]), p6)
    render_arbel_profile(arbel, RENDERS / "stage6_arbel_profile.png")
    arbel.pop("profile")
    checks = artefact_checks(h, water, p6)

    report = {"views": views, "arbel_cliff": arbel, "checks": checks}
    with open(RENDERS / "stage6_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


def heading(yaw_deg):
    """Compass heading of a yaw (0 = east, 90 = south in game axes)."""
    bearing = (yaw_deg + 90) % 360                             # 0 = north, clockwise
    names = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    return f"{names[int(((bearing + 11.25) % 360) // 22.5)]} ({bearing:.0f}°)"


def render_arbel_profile(a, path):
    t, z, t_top, t_foot = a["profile"]
    fig, ax = plt.subplots(figsize=(10, 4.5), dpi=150)
    ax.plot(t, z, color="saddlebrown")
    ax.plot([t_top, t_foot], [a["top_m"], a["foot_m"]], "o", color="crimson")
    ax.annotate(f"top {a['top_m']} m", (t_top, a["top_m"]), xytext=(6, 6), textcoords="offset points")
    ax.annotate(f"foot {a['foot_m']} m", (t_foot, a["foot_m"]), xytext=(6, -14), textcoords="offset points")
    ax.set_title(f"Stage 6: Arbel cliff, {a['faces']}-facing. Drop {a['drop_m']} m over {a['horizontal_m']} m "
                 f"(mean {a['mean_slope_deg']}°, steepest {a['steepest_slope_deg']}°)\n"
                 f"profile through the steepest cell, game {tuple(a['steepest_cell_game_xy'])}, read from heightmap.png")
    ax.set_xlabel("distance along the slope (game m; negative = uphill)")
    ax.set_ylabel("game height (m)")
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
