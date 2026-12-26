"""Stage 3: the lake.

1. Lake mask: Stage 1's flat water area (real data at the lake surface),
   carried onto the game grid, then cleaned (holes filled, specks under
   50 m² dropped).
2. Lake bed: the data has no bed, so carve one from distance to shore:
   - shelf: 0 -> 2 m deep over the first 40 m (wadeable, boats can beach);
   - then an ease-out curve down to 43 / 6 = 7.17 m at the point furthest
     from shore. It starts at the shelf's slope (no kink) and flattens out
     into a broad basin in the middle;
   - beyond the shelf, a masked blur removes the creases that distance-to-
     shore leaves along the lake's medial axis (smooth_bed).
   Land is not touched.
3. Shoreline: the mask's outline as a closed polyline in game metres,
   written to output/shoreline.geojson.
4. Checks: renders/stage3_lake.png (mask outline, bed depths) and
   renders/stage3_profile.png (cross-section from Capernaum out into the lake).

Outputs for later stages: data/game_height_lake.npy, data/lake_mask.npy.
"""

import json

import numpy as np
from contourpy import contour_generator
from matplotlib import pyplot as plt
from matplotlib.colors import LightSource, ListedColormap, Normalize
from matplotlib.path import Path
from scipy import ndimage
from scipy.spatial import cKDTree

from .common import DATA, OUTPUT, RENDERS, load_params
from .hilltowns import shape_ground
from .stage1 import find_lake_surface
from .stage2 import game_transform, load_cropped_dem


# ---------------------------------------------------------------------------
# Mask
# ---------------------------------------------------------------------------

def lake_mask_on_game_grid(params, game_shape):
    """Carry Stage 1's real flat-water area onto the game grid.

    The real mask (one value per 30 m cell) is sampled bilinearly at each game
    vertex and thresholded at 0.5, so the shoreline follows the data smoothly
    instead of in 30 m steps (3.75 game m).
    """
    p1 = params["stage1"]
    dem, tr = load_cropped_dem(params)
    surface, lake_real, _ = find_lake_surface(dem.astype(np.float32), p1)
    if abs(surface - params["stage2"]["lake_surface_real_m"]) > 1e-6:
        raise SystemExit("Lake surface differs from params.json: re-check Stage 1.")

    _, _, (e0, n0), _ = game_transform(params)
    h = params["scale"]["horizontal_real_m_per_game_m"]
    ny, nx = game_shape
    east = e0 + np.arange(nx) * h
    north = n0 - np.arange(ny) * h
    res = tr.a
    cols = (east - tr.c) / res - 0.5
    rows = (tr.f - north) / -tr.e - 0.5
    rr, cc = np.meshgrid(rows, cols, indexing="ij")
    frac = ndimage.map_coordinates(lake_real.astype(np.float32), [rr, cc], order=1)
    return frac >= params["stage3"]["mask_threshold"]


def clean_mask(raw, min_speck_m2):
    """Fill holes, then drop separate water patches smaller than min_speck_m2.

    One cell is 1 m², so areas are cell counts. Returns the clean mask and a
    log of what changed.
    """
    filled = ndimage.binary_fill_holes(raw)
    hole_labels, n_holes = ndimage.label(filled & ~raw)
    holes = []
    for k in range(1, n_holes + 1):
        ys, xs = np.nonzero(hole_labels == k)
        holes.append({"area_m2": int(ys.size), "centre_game_xy": [round(float(xs.mean()), 1),
                                                                  round(float(ys.mean()), 1)]})

    labels, n = ndimage.label(filled)
    sizes = ndimage.sum(filled, labels, index=np.arange(1, n + 1))
    keep = np.zeros(n + 1, dtype=bool)
    keep[1:] = sizes >= min_speck_m2
    clean = keep[labels]
    specks = [int(s) for s in sizes if s < min_speck_m2]
    return clean, {"holes_filled": holes, "specks_dropped_m2": specks,
                   "water_bodies_kept": int(keep.sum())}


# ---------------------------------------------------------------------------
# Lake bed
# ---------------------------------------------------------------------------

def depth_curve(dist, dist_max, p3, vscale):
    """Depth below the surface (game m, positive down) for a distance from shore.

    0 <= d <= shelf_width:  linear shelf, 0 -> shelf_depth.
    d > shelf_width:        shelf_depth + A * (1 - (1 - t)^k), t = 0..1,
                            reaching max_depth at dist_max.
    The exponent k is chosen so the curve starts at the shelf's slope, so the
    bed has no kink at the shelf edge; it then flattens towards the middle.
    """
    w, s = p3["shelf_width_game_m"], p3["shelf_depth_game_m"]
    dmax = p3["max_depth_real_m"] / vscale
    a = dmax - s
    span = dist_max - w
    k = max(1.0, (s / w) * span / a)
    t = np.clip((dist - w) / span, 0.0, 1.0)
    deep = s + a * (1.0 - (1.0 - t) ** k)
    shelf = s * dist / w
    return np.where(dist <= w, shelf, deep), k, dmax



def smooth_bed(depth, mask, dist, p3):
    """Remove the creases a distance-to-shore bed has.

    Where the nearest shore switches from one side to another (the lake's
    medial axis, e.g. out from every bay), depth-from-distance folds into a
    sharp crease. Blur the depth inside the lake only (a masked Gaussian, so
    land never leaks in), then blend: the exact shelf is kept near the shore
    and the blurred bed is used further out.
    """
    sigma = p3["bed_smooth_sigma_m"]
    m = mask.astype(np.float64)
    num = ndimage.gaussian_filter(depth * m, sigma=sigma, mode="constant")
    den = ndimage.gaussian_filter(m, sigma=sigma, mode="constant")
    blurred = np.where(den > 0, num / np.maximum(den, 1e-12), 0.0)

    # Blend weight: 0 inside blend_start, 1 beyond blend_end, smoothstep between.
    a, b = p3["bed_blend_start_m"], p3["bed_blend_end_m"]
    t = np.clip((dist - a) / (b - a), 0.0, 1.0)
    w = t * t * (3 - 2 * t)
    return np.where(mask, (1 - w) * depth + w * blurred, 0.0)


# ---------------------------------------------------------------------------
# Shoreline
# ---------------------------------------------------------------------------

def simplify(points, tol):
    """Douglas-Peucker simplification of an open polyline (iterative)."""
    keep = np.zeros(len(points), dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(points) - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        a, b = points[i], points[j]
        seg = b - a
        seg_len = np.hypot(*seg)
        rel = points[i + 1:j] - a
        if seg_len == 0:
            d = np.hypot(rel[:, 0], rel[:, 1])
        else:
            d = np.abs(seg[0] * rel[:, 1] - seg[1] * rel[:, 0]) / seg_len
        m = int(d.argmax())
        if d[m] > tol:
            keep[i + 1 + m] = True
            stack += [(i, i + 1 + m), (i + 1 + m, j)]
    return points[keep]


def shoreline(mask, p3):
    """The mask's outer outline as a closed polyline in game metres (x east, y south).

    The mask is lightly blurred before contouring at 0.5, so the line runs
    between water and land cells without 1 m stair steps. Then it's simplified.
    """
    field = ndimage.gaussian_filter(mask.astype(np.float32), sigma=p3["shoreline_blur_sigma_m"])
    gen = contour_generator(z=field)          # x = column (game X), y = row (game Y)
    lines = gen.lines(0.5)
    outer = max(lines, key=len)
    if not np.allclose(outer[0], outer[-1]):
        outer = np.vstack([outer, outer[:1]])
    # Simplify as an open line that starts and ends at the same point.
    simple = simplify(outer[:-1], p3["shoreline_simplify_tol_m"])
    simple = np.vstack([simple, simple[:1]])
    return outer, simple, len(lines)



# ---------------------------------------------------------------------------
# Town ground
# ---------------------------------------------------------------------------

def hilltop_outline(e):
    """The edge of the flat top, in game metres, with its place along the ridge.

    A rounded rectangle along the ridge (axis_from to axis_to), wandering
    outward by up to `ragged_m` so no side is a ruled line. The rectangle
    itself always stays inside it, so the town plan fits."""
    a, b = np.array(e["axis_from"], float), np.array(e["axis_to"], float)
    length = np.hypot(*(b - a))
    u = (b - a) / length
    v = np.array([-u[1], u[0]])
    r, hx, hy = e["corner_radius_m"], length / 2, e["width_m"] / 2
    t = np.linspace(0, np.pi / 2, 20)
    q = np.concatenate([np.column_stack([sx * (hx - r) + r * np.cos(t + k), sy * (hy - r) + r * np.sin(t + k)])
                        for k, sx, sy in ((0, 1, 1), (np.pi / 2, -1, 1), (np.pi, -1, -1), (3 * np.pi / 2, 1, -1))])
    q = np.vstack([q, q[:1]])
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(q, axis=0).T))])
    n = 1999
    at = np.linspace(0, s[-1], n + 1)[:-1]
    q = np.column_stack([np.interp(at, s, q[:, 0]), np.interp(at, s, q[:, 1])])
    rng = np.random.default_rng(e["seed"])
    waves = np.concatenate([[0], (rng.normal(size=13) + 1j * rng.normal(size=13)) / np.arange(1, 14) ** 0.6, np.zeros(987)])
    wander = np.fft.irfft(waves, n + 1)[:-1]
    wander = (wander - wander.min()) / (wander.max() - wander.min())
    out = np.gradient(q, axis=0)
    out = np.column_stack([out[:, 1], -out[:, 0]]) / np.hypot(*out.T)[:, None]
    q = q + out * (wander * e["ragged_m"])[:, None]
    return (a + b) / 2 + q @ np.array([u, v]), q, u, v


def widen_hill(ground, mask, e):
    """Widen a real hilltop for a town, and keep the hill's own slopes round it.

    The flat top is set to height_m inside hilltop_outline. Outside it nothing
    is drawn by hand: every point takes its height from the real ground, read
    from closer in, so the real hillside with its spurs and gullies moves
    outward with the wider top. How far it moves fades to nothing at most
    reach_m from the top. Toward the saddle the ground stays where it is, and
    any difference in height at the rim is taken up over a short slope. Lake
    cells never change, and the change fades out near the shore."""
    top, reach = e["height_m"], e["reach_m"]
    rim, q, u, v = hilltop_outline(e)
    x0, y0 = np.floor(rim.min(0) - reach - 60).astype(int)
    x1, y1 = np.ceil(rim.max(0) + reach + 60).astype(int)
    x0, y0 = max(x0, 0), max(y0, 0)
    part = ground[y0:y1, x0:x1]
    shape = part.shape

    # The real top: the lowest closed contour round the summit
    summit = np.array(e["summit"], float) - [x0, y0]
    contours = contour_generator(z=ndimage.gaussian_filter(part, 1.5))
    real = None
    for level in np.arange(e["real_top_from_m"], top, 0.5):
        for line in contours.lines(level):
            if len(line) > 20 and np.allclose(line[0], line[-1]) and Path(line).contains_point(summit):
                real = line + [x0, y0]
        if real is not None:
            break

    # Pair each point of the new rim with the real rim in the same direction
    angle = np.linspace(-np.pi, np.pi, 721)[:-1]
    middle = real.mean(0)
    d = real - middle
    a = np.arctan2(d @ v, d @ u)
    order = np.argsort(a)
    radius = ndimage.gaussian_filter1d(np.interp(angle, a[order], np.hypot(*d.T)[order], period=2 * np.pi), 6, mode="wrap")
    a = np.arctan2(q[:, 1], q[:, 0])
    paired = middle + np.interp(a, angle, radius, period=2 * np.pi)[:, None] * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * v)
    stay = np.clip((e["saddle_from_m"] - q[:, 0]) / e["saddle_fade_m"], 0, 1)
    move = ndimage.gaussian_filter1d((paired - rim) * (stay * stay * (3 - 2 * stay))[:, None], 25, axis=0, mode="wrap")

    yy, xx = np.mgrid[y0:y0 + shape[0], x0:x0 + shape[1]]
    p = np.column_stack([xx.ravel(), yy.ravel()]).astype(float)
    dist, k = cKDTree(rim).query(p, k=24)
    w = 1 / (dist + 1e-3) ** 3
    w /= w.sum(1)[:, None]
    inside = Path(rim).contains_points(p)
    out = np.where(inside, 0, dist[:, 0])
    far = np.clip(out / 25, 0, 1)                                      # exact at the rim, evened out farther down

    def spread(values):
        near = (values[k] * w).sum(1)
        return near * (1 - far) + ndimage.gaussian_filter(near.reshape(shape), 12).ravel() * far

    def real_height(at):
        return ndimage.map_coordinates(ground, [at[:, 1], at[:, 0]], order=1, mode="nearest")

    run = spread(ndimage.gaussian_filter1d(np.clip(3.2 * np.hypot(*move.T), 30, reach), 60, mode="wrap"))
    t = np.clip(out / run, 0, 1)
    source = p + np.column_stack([spread(move[:, 0]), spread(move[:, 1])]) * (1 - t * t * (3 - 2 * t))[:, None]
    lift = spread(ndimage.gaussian_filter1d(top - real_height(rim + move), 20, mode="wrap"))
    t = np.clip(out / np.maximum(e["lift_run"] * np.abs(lift), 14), 0, 1)
    new = np.where(inside, top, real_height(source) + lift * (1 - t) ** 2 * (1 + 2 * t)).reshape(shape)
    inside = inside.reshape(shape)
    lip = np.where(inside, 0, np.clip(1 - ndimage.distance_transform_edt(~inside) / 12, 0, 1))
    new += (ndimage.gaussian_filter(new, 2.5) - new) * lip
    edge = dist[:, 0].reshape(shape)                                   # and no stair-steps along the rim itself
    new += (ndimage.gaussian_filter(new, 1.5) - new) * np.clip(2 - edge / 4, 0, 1)
    shore = np.clip(ndimage.distance_transform_edt(~mask)[y0:y1, x0:x1] / 40, 0, 1)
    made = ground.copy()
    made[y0:y1, x0:x1] = np.where(mask[y0:y1, x0:x1], part, part + (new - part) * shore)
    return made


def town_ground(carved, mask, edits):
    """Widen hills for towns that need it (params stage3.town_ground)."""
    out = carved
    log = []
    for e in edits:
        new = widen_hill(out, mask, e)
        changed = np.abs(new - out) > 1e-6
        ys, xs = np.nonzero(changed)
        log.append({"name": e["name"], "cells_changed": int(changed.sum()),
                    "changed_box_game_xy": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
                    "most_raised_m": round(float((new - out).max()), 3),
                    "most_lowered_m": round(float((out - new).max()), 3)})
        out = new
    return out, log

# ---------------------------------------------------------------------------
# Stage entry
# ---------------------------------------------------------------------------

def run():
    params = load_params()
    p3 = params["stage3"]
    vscale = params["scale"]["vertical_real_m_per_game_m"]

    game_path = DATA / params["stage2"]["game_height_file"]
    if not game_path.exists():
        raise SystemExit(f"{game_path} is missing: run --stage 2 first.")
    game = np.load(game_path).astype(np.float64)

    raw = lake_mask_on_game_grid(params, game.shape)
    mask, clean_log = clean_mask(raw, p3["min_speck_game_m2"])

    # Carve the bed. Distance is to the nearest land cell, in game metres.
    dist = ndimage.distance_transform_edt(mask)
    depth_raw, k, dmax = depth_curve(dist, dist.max(), p3, vscale)
    depth = smooth_bed(depth_raw, mask, dist, p3)
    carved = game.copy()
    carved[mask] = -depth[mask]
    deepest = np.unravel_index(np.argmax(np.where(mask, depth, -1)), mask.shape)  # (row, col)

    # Land next to the water must stay at or above the surface, or water
    # would show outside the shoreline. Checked, not changed.
    ring = ndimage.binary_dilation(mask, iterations=p3["shore_check_ring_m"]) & ~mask
    shore_land_min = float(game[ring].min())
    if shore_land_min < 0:
        raise SystemExit(f"Land beside the shore dips to {shore_land_min:.2f} m, below the water.")

    carved, ground_log = town_ground(carved, mask, p3["town_ground"])
    for name, town in params["hill_towns"].items():                  # towns built in rows on a slope
        before = carved
        carved, _ = shape_ground(before, town)
        moved = carved - before
        ground_log.append({"name": name, "cells_changed": int((np.abs(moved) > 1e-6).sum()),
                           "most_raised_m": round(float(moved.max()), 3), "most_lowered_m": round(float(-moved.min()), 3)})

    np.save(DATA / p3["carved_height_file"], carved.astype(np.float32))
    np.save(DATA / p3["mask_file"], mask)

    outer, simple, n_lines = shoreline(mask, p3)
    geo = {
        "type": "FeatureCollection",
        "name": "shoreline",
        "properties": {"units": "game metres", "axes": "x east, y south (+Y south), origin NW corner",
                       "unreal_cm": "multiply by 100", "water_surface_z_m": 0.0},
        "features": [{
            "type": "Feature",
            "properties": {"name": "Sea of Galilee shoreline", "closed": True,
                           "points": int(len(simple) - 1),
                           "simplify_tolerance_m": p3["shoreline_simplify_tol_m"]},
            "geometry": {"type": "LineString",
                         "coordinates": [[round(float(x), 2), round(float(y), 2)] for x, y in simple]},
        }],
    }
    shore_path = OUTPUT / "shoreline.geojson"
    with open(shore_path, "w", encoding="utf-8") as f:
        json.dump(geo, f)

    # Capernaum, for the cross-section.
    _, lonlat_to_game, _, _ = game_transform(params)
    cap = p3["profile_from"]
    cx, cy = (float(v) for v in lonlat_to_game(cap["lon"], cap["lat"]))

    render_lake(carved, mask, simple, (deepest[1], deepest[0]), (cx, cy), params, RENDERS / "stage3_lake.png")
    profile = render_profile(carved, mask, dist, (cx, cy), (deepest[1], deepest[0]), p3, dmax,
                             RENDERS / "stage3_profile.png")

    perim = float(np.sum(np.hypot(*np.diff(outer, axis=0).T)))

    # Crease measure: the largest bend in the bed (absolute Laplacian, 1/m)
    # beyond the shelf, before and after smoothing. Creases show as spikes.
    out = mask & (dist > p3["bed_blend_end_m"])
    crease_raw = float(np.abs(ndimage.laplace(depth_raw))[out].max())
    crease_smooth = float(np.abs(ndimage.laplace(depth))[out].max())
    shelf_zone = mask & (dist <= p3["shelf_width_game_m"])
    shelf_error = float(np.abs(depth - depth_raw)[shelf_zone].max())
    report = {
        "mask": {"raw_area_m2": int(raw.sum()), "clean_area_m2": int(mask.sum()), **clean_log},
        "bed": {"max_depth_m": round(float(depth[mask].max()), 3), "target_max_depth_m": round(dmax, 3),
                "deepest_point_game_xy": [int(deepest[1]), int(deepest[0])],
                "furthest_from_shore_m": round(float(dist.max()), 1),
                "shelf_width_m": p3["shelf_width_game_m"], "shelf_depth_m": p3["shelf_depth_game_m"],
                "ease_out_exponent": round(float(k), 3),
                "max_bend_beyond_shelf_raw": round(crease_raw, 4),
                "max_bend_beyond_shelf_smoothed": round(crease_smooth, 4),
                "shelf_change_from_smoothing_m": round(shelf_error, 6)},
        "shore_land_min_height_m": round(shore_land_min, 3),
        "shoreline": {"contours_found": n_lines, "perimeter_m": round(perim, 1),
                      "points_full": int(len(outer) - 1), "points_simplified": int(len(simple) - 1)},
        "capernaum_game_xy": [round(cx, 1), round(cy, 1)],
        "profile": profile,
        "town_ground": ground_log,
        "carved_height_range_m": {"min": float(carved.min()), "max": float(carved.max())},
    }
    with open(RENDERS / "stage3_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    print(f"Shoreline: {shore_path}")


# ---------------------------------------------------------------------------
# Renders
# ---------------------------------------------------------------------------

def render_lake(carved, mask, line, deepest_xy, cap_xy, params, path):
    """Hillshade of land, lake bed coloured by depth, mask outline and shoreline."""
    p1 = params["stage1"]
    ls = LightSource(azdeg=p1["hillshade_azimuth_deg"], altdeg=p1["hillshade_altitude_deg"])
    land = ListedColormap(plt.get_cmap("terrain")(np.linspace(0.25, 1.0, 256)))
    rgb = ls.shade(carved, cmap=land, norm=Normalize(0.0, float(carved.max())), blend_mode="soft",
                   vert_exag=p1["hillshade_vert_exag"], dx=1, dy=1)
    # Lake: depth colour (light = shallow, dark = deep), shaded by the bed.
    depth = np.where(mask, -carved, 0.0)
    water_rgb = plt.get_cmap("Blues")(Normalize(-1.0, float(depth.max()))(depth))
    shade = ls.hillshade(carved, vert_exag=20, dx=1, dy=1)[..., None]
    lake_rgb = water_rgb * (0.85 + 0.15 * shade)
    rgb[mask] = lake_rgb[mask]

    ny, nx = carved.shape
    fig, ax = plt.subplots(figsize=(9, 11.5), dpi=150)
    ax.imshow(rgb, extent=[0, nx - 1, ny - 1, 0], interpolation="bilinear")
    ax.contour(np.arange(nx), np.arange(ny), mask.astype(float), levels=[0.5],
               colors="red", linewidths=0.6)
    ax.plot(line[:, 0], line[:, 1], color="black", lw=0.5, ls="--")
    ax.plot(*cap_xy, "o", color="orange", ms=5)
    ax.annotate("Capernaum", cap_xy, xytext=(8, -8), textcoords="offset points", fontsize=8)
    ax.plot(*deepest_xy, "x", color="navy", ms=7)
    ax.annotate(f"deepest {-carved[deepest_xy[1], deepest_xy[0]]:.2f} m", deepest_xy,
                xytext=(8, 4), textcoords="offset points", fontsize=8, color="navy")
    ax.plot([cap_xy[0], deepest_xy[0]], [cap_xy[1], deepest_xy[1]], color="orange", lw=0.8)
    sm = plt.cm.ScalarMappable(cmap="Blues", norm=Normalize(-1.0, float(depth.max())))
    cb = fig.colorbar(sm, ax=ax, shrink=0.4, label="lake depth (game m)")
    cb.ax.set_ylim(0, float(depth.max()))   # colours start at -1 so shallow water still shows
    ax.set_title(f"Stage 3: lake mask (red) and shoreline polyline (black dashed)\n"
                 f"Lake area {mask.sum() / 1e6:.3f} km², orange line = profile")
    ax.set_xlabel("Game X (m, east)")
    ax.set_ylabel("Game Y (m, south)")
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def render_profile(carved, mask, dist, start, end, p3, dmax, path):
    """Cross-section from Capernaum straight out to the deepest point.

    Starts profile_back_m inland of Capernaum, on the same line, and samples
    every 0.5 m (bilinear). Returns the numbers for the report.
    """
    sx, sy = start
    ex, ey = end
    length = np.hypot(ex - sx, ey - sy)
    ux, uy = (ex - sx) / length, (ey - sy) / length
    back = p3["profile_back_m"]
    s = np.arange(-back, length + 0.5, 0.5)
    xs, ys = sx + ux * s, sy + uy * s
    z = ndimage.map_coordinates(carved, [ys, xs], order=1)
    wet = ndimage.map_coordinates(mask.astype(float), [ys, xs], order=1) >= 0.5
    shore_s = float(s[np.argmax(wet)])        # first water sample along the line
    from_shore = s - shore_s

    fig, (ax, axz) = plt.subplots(2, 1, figsize=(11, 8), dpi=150)
    for a in (ax, axz):
        a.fill_between(from_shore, z, 0, where=(z < 0) & wet, color="#9cc3e6", label="water")
        a.plot(from_shore, z, color="saddlebrown", lw=1.2, label="ground / lake bed")
        a.axhline(0, color="steelblue", lw=0.8, ls="--")
        a.axvline(0, color="grey", lw=0.6)
        a.axvline(p3["shelf_width_game_m"], color="grey", lw=0.6, ls=":")
        a.set_ylabel("game height (m)")
        a.grid(alpha=0.3)
    ax.axhline(-dmax, color="navy", lw=0.6, ls=":", label=f"target max depth {dmax:.2f} m")
    ax.set_title(f"Stage 3: profile from Capernaum to the deepest point ({length:.0f} m)\n"
                 f"x = distance from shore (negative = inland). Starts {back} m inland of Capernaum.")
    ax.legend(loc="lower left", fontsize=8)
    # Zoom on the shore and shelf.
    zoom = (from_shore >= -40) & (from_shore <= 120)
    axz.set_xlim(-40, 120)
    axz.set_ylim(min(-4, z[zoom].min() - 0.5), max(3, z[zoom].max() + 0.5))
    axz.axhline(-p3["shelf_depth_game_m"], color="navy", lw=0.6, ls=":")
    axz.set_title(f"Zoom: shore and shelf ({p3['shelf_depth_game_m']} m deep at "
                  f"{p3['shelf_width_game_m']} m from shore)")
    axz.set_xlabel("distance from shore (game m)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)

    def depth_at(d):
        return round(float(-np.interp(d, from_shore, z)), 3)

    return {"length_m": round(float(length), 1),
            "capernaum_to_shore_m": round(shore_s, 1),
            "capernaum_ground_m": round(float(np.interp(0.0, s, z)), 3),
            "depth_at_20m_m": depth_at(20), "depth_at_40m_m": depth_at(40),
            "depth_at_100m_m": depth_at(100), "depth_at_200m_m": depth_at(200),
            "depth_at_end_m": round(float(-z[-1]), 3)}
