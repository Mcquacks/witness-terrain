"""Stage 7: the map's edges.

The land keeps its real shape everywhere: no artificial cliffs, no
steepening. No message and no invisible wall is used on the east side. There
the player is stopped by real hillsides and gorges (edges.py), and Stage 15
closes the gaps between them with rock and thicket. North, west and south
join later regions; until then the player stops at the line and a message
says when the land beyond opens (Matt, D93).

1. The playable land: output/playable_mask.png, and its outline in
   output/boundary.json, split into four edges.
2. Arbel's face: left as the real, smooth slope in the heightmap (it is
   already under about 65 degrees), plus a mask of the face marking where
   rock cliff meshes go in Unreal (output/cliff_mask_arbel.png). The sheer
   rock, ledges and caves are built from those meshes.
3. The far terrain: low-detail land 2-3 km beyond each edge, from the same
   data at the same scales, for distant scenery only.
4. Checks and renders, read from the exported files. The main heightmap is
   Stage 5's and is not changed here; the checks prove that.

Directions: game +X = east, +Y = south.
"""

import json
import math

import numpy as np
from scipy import ndimage

from .common import DATA, OUTPUT, RENDERS, load_params
from .edges import find_playable


def border_distance(shape):
    """Distance (m) from each vertex to the nearest map border."""
    ny, nx = shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    return np.minimum.reduce([xx, nx - 1 - xx, yy, ny - 1 - yy]).astype(np.float64)


def load_places():
    with open(OUTPUT / "locations.json", encoding="utf-8") as f:
        return json.load(f)["places"]


def sample(h, xy):
    """Bilinear heights at game (x, y) points."""
    return ndimage.map_coordinates(h, [xy[:, 1], xy[:, 0]], order=1, mode="nearest")


def triangle_slopes(h):
    """Steepest of the two triangles in each 1 m quad, in degrees (both
    diagonal splits are tried, so the answer holds however Unreal splits it)."""
    a, b = h[:-1, :-1], h[:-1, 1:]          # top-left, top-right
    c, d = h[1:, :-1], h[1:, 1:]            # bottom-left, bottom-right
    # Split along a-d: triangles (a, b, d) and (a, c, d).
    t1 = np.hypot(b - a, d - b)
    t2 = np.hypot(c - a, d - c)
    # Split along b-c: triangles (a, b, c) and (b, c, d).
    t3 = np.hypot(b - a, c - a)
    t4 = np.hypot(d - c, d - b)
    worst_min = np.minimum(np.maximum(t1, t2), np.maximum(t3, t4))   # gentler split's steeper triangle
    gentlest = np.minimum.reduce([t1, t2, t3, t4])
    steepest = np.maximum.reduce([t1, t2, t3, t4])
    deg = lambda g: np.degrees(np.arctan(g))
    return deg(steepest), deg(gentlest), deg(worst_min)


def far_terrain(params, main_h):
    """Low-detail heights round the map, from the same data at the same scales.

    The far grid is centred on the map and spaced far['spacing_game_m'] apart.
    Under the map itself it is lowered out of sight (so it never pokes through
    the real landscape), except a strip just inside the map's border, where it
    stays at the real height so there is no gap at the seam.
    """
    import rasterio
    from rasterio.transform import from_origin
    from rasterio.warp import Resampling, reproject

    from .stage1 import download_dem
    from .stage2 import game_transform

    pf = params["stage7"]["far_terrain"]
    p1 = params["stage1"]
    hs = params["scale"]["horizontal_real_m_per_game_m"]
    vs = params["scale"]["vertical_real_m_per_game_m"]
    zero = params["world_height_zero_m"]
    sp = pf["spacing_game_m"]
    nxf, nyf = pf["components"]["x"] * pf["section_quads"] + 1, pf["components"]["y"] * pf["section_quads"] + 1
    ny, nx = main_h.shape
    x0 = -((nxf - 1) * sp - (nx - 1)) / 2
    y0 = -((nyf - 1) * sp - (ny - 1)) / 2
    _, _, (e0, n0), _ = game_transform(params)

    # Real grid (UTM 36N, 30 m) covering the far area plus a little margin.
    res = p1["utm_resolution_m"]
    west = np.floor((e0 + x0 * hs - 1000) / res) * res
    east = np.ceil((e0 + (x0 + (nxf - 1) * sp) * hs + 1000) / res) * res
    north = np.ceil((n0 - y0 * hs + 1000) / res) * res
    south = np.floor((n0 - (y0 + (nyf - 1) * sp) * hs - 1000) / res) * res
    W, Hh = int(round((east - west) / res)), int(round((north - south) / res))
    dst_t = from_origin(west, north, res, res)
    mosaic = np.full((Hh, W), np.nan, np.float32)
    tiles = []
    for tile in [{"dem_file": p1["dem_file"], "dem_url": p1["dem_url"], "dem_size_bytes": p1["dem_size_bytes"],
                  "dem_sha256": p1["dem_sha256"]}] + pf["extra_tiles"]:
        path, size, digest = download_dem(tile)
        tiles.append({"file": path.name, "size_bytes": size, "sha256": digest})
        part = np.full((Hh, W), np.nan, np.float32)
        with rasterio.open(path) as src:
            reproject(source=rasterio.band(src, 1), destination=part, src_transform=src.transform, src_crs=src.crs,
                      src_nodata=src.nodata, dst_transform=dst_t, dst_crs=f"EPSG:{p1['utm_epsg']}",
                      dst_nodata=np.nan, resampling=Resampling[p1["reproject_resampling"]])
        mosaic = np.where(np.isnan(mosaic), part, mosaic)
    if np.isnan(mosaic).any():
        raise SystemExit(f"Far terrain: {int(np.isnan(mosaic).sum())} cells have no data: a tile is missing.")
    # Light blur before sampling at the coarse spacing, so it doesn't alias.
    sigma_px = pf["prefilter_fraction"] * sp * hs / res
    mosaic = ndimage.gaussian_filter(mosaic.astype(np.float64), sigma_px)

    gx = x0 + np.arange(nxf) * sp
    gy = y0 + np.arange(nyf) * sp
    E, N = np.meshgrid(e0 + gx * hs, n0 - gy * hs)
    cols = (E - west) / res - 0.5
    rows = (north - N) / res - 0.5
    real = ndimage.map_coordinates(mosaic, [rows, cols], order=1, mode="nearest")
    far = (real - zero) / vs

    # Under the map: how far inside its border each far vertex is.
    XX, YY = np.meshgrid(gx, gy)
    inside_d = np.minimum.reduce([XX, (nx - 1) - XX, YY, (ny - 1) - YY])
    keep, full = pf["seam_keep_m"], pf["seam_keep_m"] + pf["sink_ramp_m"]
    ramp = np.clip((inside_d - keep) / (full - keep), 0, 1)
    sink = np.where(inside_d > 0, pf["seam_sink_m"] + (pf["sink_under_map_m"] - pf["seam_sink_m"]) * ramp * ramp * (3 - 2 * ramp), 0.0)
    # Under the map, the far surface must stay below the map's own ground: it
    # spans 16 m between vertices, so each vertex under the map, and each in
    # the first ring just outside it, takes the lowest main height within one
    # spacing of it when that is lower than its own.
    under = inside_d > -sp
    low = ndimage.minimum_filter(main_h, size=2 * sp + 1)
    lowz = ndimage.map_coordinates(low, [np.clip(YY[under], 0, ny - 1), np.clip(XX[under], 0, nx - 1)], order=1)
    far[under] = np.minimum(far[under], lowz)
    far = far - sink
    return far, dict(origin_game_m=(x0, y0), spacing=sp, size=(nxf, nyf), tiles=tiles, xx=gx, yy=gy,
                     inside_d=inside_d)


def export_heightmap(grid, name, settings_base, p5, z_fixed=None):
    """Write <name>.png and <name>.r16, return the import settings used.

    z_fixed = (z_scale, location_z_cm) keeps earlier import values if the
    heights still fit them; otherwise new ones are chosen the Stage 5 way.
    """
    from PIL import Image

    from .stage5 import MID, UNITS_PER_ZSCALE, choose_z, decode, encode, png_header

    hmin, hmax = float(grid.min()), float(grid.max())
    kept = False
    if z_fixed is not None:
        z_scale, loc_z = z_fixed
        step_cm = z_scale / UNITS_PER_ZSCALE
        lo = (loc_z - MID * step_cm) / 100
        hi = (loc_z + (65535 - MID) * step_cm) / 100
        kept = lo <= hmin and hmax <= hi
    if not kept:
        z_scale, loc_z, step_cm = choose_z(hmin, hmax, p5)
    values = encode(grid, z_scale, loc_z)
    lake_value = MID - loc_z * UNITS_PER_ZSCALE / z_scale
    assert abs(lake_value - round(lake_value)) < 1e-9, "height 0 is not on a whole value"
    png, r16 = OUTPUT / f"{name}.png", OUTPUT / f"{name}.r16"
    Image.fromarray(values).save(png, optimize=True)
    values.astype("<u2").tofile(r16)
    s = dict(settings_base)
    s["location_cm"] = dict(s["location_cm"], z=loc_z)
    s["scale"] = dict(s["scale"], z=z_scale)
    s["encoding"] = {
        "formula": "world Z (cm) = location Z + (value - 32768) * Z scale / 128",
        "cm_per_value": step_cm,
        "height_zero_value": int(round(lake_value)),
        "height_zero_world_z_cm": 0.0,
        "value_range": [int(values.min()), int(values.max())],
        "game_height_range_m": [round(hmin, 4), round(hmax, 4)],
        "covered_range_m": [round((loc_z - MID * step_cm) / 100, 3), round((loc_z + (65535 - MID) * step_cm) / 100, 3)],
    }
    # Read back from disk.
    w_, h_, depth, colour = png_header(png)
    back = np.asarray(Image.open(png)).astype(np.uint16)
    r16b = np.fromfile(r16, dtype="<u2").reshape(grid.shape)
    err = np.abs(decode(back, z_scale, loc_z) - grid)
    check = {"png_header_ok": (w_, h_, depth, colour) == (grid.shape[1], grid.shape[0], 16, 0),
             "png_equals_written": bool(np.array_equal(back, values)), "r16_equals_png": bool(np.array_equal(r16b, back)),
             "max_error_m": float(err.max()), "height_unit_m": step_cm / 100,
             "error_under_one_unit": bool(err.max() < step_cm / 100), "kept_earlier_z_settings": kept}
    if not all(check[k] for k in ("png_header_ok", "png_equals_written", "r16_equals_png", "error_under_one_unit")):
        raise SystemExit(f"Export check failed for {name}:\n" + json.dumps(check, indent=2))
    return s, check


def read_export(name, settings):
    """Heights back from an exported PNG, the way Unreal reads them."""
    from PIL import Image

    from .stage5 import decode
    v = np.asarray(Image.open(OUTPUT / f"{name}.png"))
    return decode(v, settings["scale"]["z"], settings["location_cm"]["z"])


def far_colours(far, sp, p6):
    """Colours for the far terrain: the same palette as Stage 6, lit at its spacing."""
    from matplotlib.colors import LightSource, LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("land", p6["land_colours"])
    ls = LightSource(azdeg=p6["sun_azimuth_deg"], altdeg=p6["sun_altitude_deg"])
    shade = ls.hillshade(far, vert_exag=1, dx=sp, dy=sp)
    base = cmap(np.clip(far / p6["land_colour_top_m"], 0, 1))[..., :3]
    return np.clip(base * (0.35 + 0.75 * shade[..., None]), 0, 1)


def render_world(h, water, rgb, far, frgb, fmeta, cam, pv):
    """Stage 6's ray-caster, but beyond the map's border it reads the far terrain."""
    W, H = pv["image_size"]
    fov = math.radians(pv["fov_deg"])
    focal = (W / 2) / math.tan(fov / 2)
    horizon = H / 2 + focal * math.tan(math.radians(cam.get("pitch_deg", 0.0)))
    ground = np.where(water, 0.0, h)
    ny, nx = ground.shape
    x0, y0 = fmeta["origin_game_m"]
    sp = fmeta["spacing"]
    fny, fnx = far.shape
    yaw = math.radians(cam["yaw_deg"])
    offs = np.arctan((np.arange(W) + 0.5 - W / 2) / focal)
    dirx, diry = np.cos(yaw + offs), np.sin(yaw + offs)
    d, dists = pv["near_m"], []
    while d < pv["far_m"]:
        dists.append(d)
        d += pv["step_base_m"] + d * pv["step_growth"]
    dists = np.array(dists)
    px = cam["x"] + dists[:, None] * dirx[None, :]
    py = cam["y"] + dists[:, None] * diry[None, :]
    on_map = (px >= 0) & (px <= nx - 1) & (py >= 0) & (py <= ny - 1)
    fx, fy = (px - x0) / sp, (py - y0) / sp
    on_far = (fx >= 0) & (fx <= fnx - 1) & (fy >= 0) & (fy <= fny - 1)
    mxy = [np.clip(py, 0, ny - 1).ravel(), np.clip(px, 0, nx - 1).ravel()]
    fxy = [np.clip(fy, 0, fny - 1).ravel(), np.clip(fx, 0, fnx - 1).ravel()]
    zs = np.where(on_map, ndimage.map_coordinates(ground, mxy, order=1).reshape(px.shape),
                  ndimage.map_coordinates(far, fxy, order=1).reshape(px.shape))
    cols = np.stack([np.where(on_map, ndimage.map_coordinates(rgb[..., k], mxy, order=1).reshape(px.shape),
                              ndimage.map_coordinates(frgb[..., k], fxy, order=1).reshape(px.shape))
                     for k in range(3)], axis=-1)
    zview = dists[:, None] * np.cos(offs)[None, :]
    rows = horizon - (zs - cam["eye_z"]) / zview * focal
    rows = np.where(on_map | on_far, rows, np.inf)
    haze = 1 - np.exp(-dists / pv["haze_m"])
    sky_h = np.array(pv["sky_horizon"])
    cols = cols * (1 - haze[:, None, None]) + sky_h * haze[:, None, None]
    yy = np.arange(H)[:, None]
    t = np.clip((horizon - yy) / (H / 2), 0, 1)[..., None]
    img = np.broadcast_to(sky_h * (1 - t) + np.array(pv["sky_top"]) * t, (H, W, 3)).copy()
    run_min = np.minimum.accumulate(rows, axis=0)
    pix = np.arange(H)
    for c in range(W):
        m = run_min[:, c]
        s_idx = np.searchsorted(-m, -(pix + 0.5), side="left")
        hit = s_idx < len(m)
        img[hit, c] = cols[s_idx[hit], c]
    return np.clip(img, 0, 1)



# ---------------------------------------------------------------------------
# The boundary
# ---------------------------------------------------------------------------

def boundary(params, playable):
    """The outline of the playable land, split into its four edges."""
    import contourpy

    from .stage9 import rdp
    d = params["stage7"]["boundary"]["inset_m"]
    ny, nx = playable.shape
    ring = max(contourpy.contour_generator(z=playable.astype(float)).lines(0.5), key=len)
    corners = [(d, d), (nx - 1, d), (nx - 1, ny - 1 - d), (d, ny - 1 - d)]
    corners[1] = tuple(ring[np.abs(ring[:, 1] - d) < 1][:, 0].max(keepdims=True)) + (d,)
    corners[2] = tuple(ring[np.abs(ring[:, 1] - (ny - 1 - d)) < 1][:, 0].max(keepdims=True)) + (ny - 1 - d,)
    ring = ring[:-1]
    at = [int(np.hypot(*(ring - c).T).argmin()) for c in corners]
    ring = np.roll(ring, -at[0], axis=0)
    at = [(i - at[0]) % len(ring) for i in at]
    if at[1] > at[2]:                                              # make it run clockwise from the north-west
        ring = np.vstack([ring[:1], ring[:0:-1]])
        at = [(-i) % len(ring) for i in at]
    ring = np.vstack([ring, ring[:1]])
    edges = []
    says = params["stage7"]["edge_messages"]
    for name, a, b in zip(("north", "east", "south", "west"), at, [*at[1:], len(ring) - 1]):
        line = rdp(ring[a:b + 1], 0.8)
        edges.append({"edge": name, "status": params["edges"][name],
                      "stopped_by": "real slopes and gorges, with the gaps closed in output/edge/" if name == "east" else "this line, with a message",
                      **({"message_key": says[name]["message_key"], "messages": {k: says[name][k] for k in ("story", "first_release")}} if name in says else {}),
                      "length_m": round(float(np.hypot(*np.diff(line, axis=0).T).sum()), 1),
                      "points_game_m": [[round(float(x), 1), round(float(y), 1)] for x, y in line],
                      "points_unreal_cm": [[round(float(x) * 100), round(float(y) * 100)] for x, y in line]})
    return {
        "units": "game metres (1 game m = 100 Unreal cm); Unreal X/Y in cm with the main landscape at location X 0, Y 0. "
                 "+X = east, +Y = south. The edges run clockwise from the north-west corner.",
        "inset_from_heightmap_edge_m": d,
        "steepest_walk_deg": params["stage7"]["playable"]["steepest_walk_deg"],
        "edges": edges,
        "note": "Show no message and use no invisible wall on the east edge: the ground stops the player. "
                "The outline is for checks and for keeping people and animals inside. "
                "The north, west and south edges stop the player at the line and show their message: 'story' names the act in which the land beyond opens, and 'first_release' is the text until then. "
                "A joins_later edge goes when the next region joins; the land simply continues.",
    }


# ---------------------------------------------------------------------------
# Arbel's cliff mask
# ---------------------------------------------------------------------------

def vertex_slopes(h):
    """Steepest triangle touching each vertex, in degrees (vertex grid)."""
    st = triangle_slopes(h)[0]
    p = np.pad(st, 1, mode="edge")
    return np.maximum.reduce([p[:-1, :-1], p[:-1, 1:], p[1:, :-1], p[1:, 1:]])


def cliff_mask(h, pc):
    """The face: steep ground connected to the Stage 6 steepest cell, tidied.

    Vertices steeper than min_slope_deg inside the search box form groups;
    the group(s) touching the seed are the face. Small gaps are closed and
    holes filled, and the mask is widened by edge_m so the meshes can cover
    the face's top edge and foot.
    """
    vs = vertex_slopes(h)
    x0, x1 = pc["box_x_m"]
    y0, y1 = pc["box_y_m"]
    box = np.zeros(h.shape, bool)
    box[y0:y1 + 1, x0:x1 + 1] = True
    steep = box & (vs >= pc["min_slope_deg"])
    lab, n = ndimage.label(steep)
    sx, sy = pc["seed_xy"]
    r = pc["seed_radius_m"]
    seeds = set(np.unique(lab[sy - r:sy + r + 1, sx - r:sx + r + 1]).tolist()) - {0}
    m = np.isin(lab, list(seeds))
    m = ndimage.binary_closing(m, iterations=pc["closing_m"])
    m = ndimage.binary_fill_holes(m)
    m = ndimage.binary_dilation(m, iterations=pc["edge_m"]) & box
    return m, {"groups_in_box": int(n), "groups_kept": len(seeds)}


# ---------------------------------------------------------------------------
# Renders
# ---------------------------------------------------------------------------

def paint_boundary(rgb, playable, width_m, colour):
    """Colour the land along the edge of the playable part, so it shows in the views."""
    r = int(np.ceil(width_m))
    line = ndimage.binary_dilation(playable, iterations=r) & ~ndimage.binary_erosion(playable, iterations=r)
    out = rgb.copy()
    out[line] = colour
    return out


def camera(v, places, ground):
    cam = dict(v)
    if "place" in cam:
        p = places[cam["place"]]
        cam["x"], cam["y"] = p["game_x_m"], p["game_y_m"]
    if "look_at" in cam:
        tx, ty = cam["look_at"]
        cam["yaw_deg"] = math.degrees(math.atan2(ty - cam["y"], tx - cam["x"]))
    z = float(ndimage.map_coordinates(ground, [[cam["y"]], [cam["x"]]], order=1)[0])
    cam["eye_z"] = z + cam["eye_height_m"]
    return cam


def render_edges(h, water, far, fmeta, places, b, playable, params, path):
    """One view of each edge from inside the map, boundary in red."""
    from matplotlib import pyplot as plt

    from .stage6 import heading, surface_colours
    p6, p7 = params["stage6"], params["stage7"]
    pv = dict(p6, **p7["view_settings"])
    rgb = paint_boundary(surface_colours(h, water, p6), playable, p7["boundary_line_width_m"], p7["boundary_colour"])
    frgb = far_colours(far, fmeta["spacing"], p6)
    ground = np.where(water, 0.0, h)
    views = p7["edge_views"]
    W, H = pv["image_size"]
    fig, axs = plt.subplots(2, 2, figsize=(2 * W / 100, 2 * H / 100 + 1.4), dpi=100)
    out = []
    for ax, v in zip(axs.ravel(), views):
        cam = camera(v, places, ground)
        img = render_world(h, water, rgb, far, frgb, fmeta, cam, pv)
        e = next(x for x in b["edges"] if x["edge"] == v["edge"])
        ahead = np.arange(1, 1500)
        yaw = math.radians(cam["yaw_deg"])
        cells = np.rint([cam["y"] + ahead * math.sin(yaw), cam["x"] + ahead * math.cos(yaw)]).astype(int)
        on = (cells[0] >= 0) & (cells[1] >= 0) & (cells[0] < h.shape[0]) & (cells[1] < h.shape[1])
        dist = int(np.argmin(playable[cells[0][on], cells[1][on]]))
        ax.imshow(img)
        ax.set_axis_off()
        ax.set_title(f"{v['edge'].capitalize()} edge ({e['status']}): {v['title']}\n"
                     f"eye at game ({cam['x']:.0f}, {cam['y']:.0f}), {cam['eye_z']:.1f} m, heading {heading(cam['yaw_deg'])}; "
                     f"edge {dist:.0f} m ahead", fontsize=10)
        out.append({"edge": v["edge"], "eye_game_xyz": [round(cam["x"], 1), round(cam["y"], 1), round(cam["eye_z"], 2)],
                    "heading": heading(cam["yaw_deg"]), "boundary_ahead_m": round(dist, 1)})
    fig.suptitle("Stage 7: each edge from inside the map, read from output/heightmap.png and far_terrain.png. "
                 "Red line = the edge of the playable land; beyond the heightmap: far terrain",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return out


def render_arbel(h, water, far, fmeta, places, mask, params, path):
    """Arbel's face from the valley below: as it is, and with the cliff mask."""
    from matplotlib import pyplot as plt

    from .stage6 import heading, surface_colours
    p6, p7 = params["stage6"], params["stage7"]
    v = p7["arbel_view"]
    pv = dict(p6, **p7["view_settings"], **({"fov_deg": v["fov_deg"]} if "fov_deg" in v else {}))
    rgb = surface_colours(h, water, p6)
    tint = rgb.copy()
    tint[mask] = tint[mask] * 0.45 + np.array(p7["cliff_mask_colour"]) * 0.55
    frgb = far_colours(far, fmeta["spacing"], p6)
    cam = camera(v, places, np.where(water, 0.0, h))
    W, H = pv["image_size"]
    fig, axs = plt.subplots(2, 1, figsize=(W / 100, 2 * H / 100 + 1.3), dpi=100)
    for ax, col, label in [(axs[0], rgb, "the heightmap as exported (real shape)"),
                           (axs[1], tint, "the same view with output/cliff_mask_arbel.png tinted: where the rock cliff meshes go")]:
        ax.imshow(render_world(h, water, col, far, frgb, fmeta, cam, pv))
        ax.set_axis_off()
        ax.set_title(label, fontsize=10)
    fig.suptitle(f"Stage 7: Arbel's north face from the valley below it. Eye at game ({cam['x']:.0f}, {cam['y']:.0f}), "
                 f"{cam['eye_z']:.1f} m, heading {heading(cam['yaw_deg'])}, {pv['fov_deg']}° field of view", fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return {"eye_game_xyz": [round(cam["x"], 1), round(cam["y"], 1), round(cam["eye_z"], 2)], "heading": heading(cam["yaw_deg"])}


def render_slope(h, base, mask, b, places, path):
    """Steepest triangle everywhere, and any cell steeper than in Stage 6."""
    from matplotlib import pyplot as plt
    from matplotlib.colors import ListedColormap
    st = triangle_slopes(h)[0]
    st0 = triangle_slopes(base)[0]
    inc = st - st0
    ny, nx = st.shape
    fig, ax = plt.subplots(figsize=(11.5, 15.5), dpi=150)
    pooled = ndimage.maximum_filter(st, size=2)[::2, ::2]
    im = ax.imshow(pooled, cmap="Greys", vmin=0, vmax=70, extent=[0, nx, ny, 0], interpolation="nearest")
    worse = ndimage.maximum_filter(inc > 0.01, size=2)[::2, ::2]
    ax.imshow(np.where(worse, 1.0, np.nan), cmap=ListedColormap(["red"]), extent=[0, nx, ny, 0], interpolation="nearest")
    ax.contour(np.arange(nx + 1), np.arange(ny + 1), mask.astype(float), levels=[0.5], colors="darkorange", linewidths=1.2)
    xs, ys = np.vstack([e["points_game_m"] for e in b["edges"]]).T
    ax.plot(xs, ys, color="crimson", lw=1, ls="--")
    for q in places.values():
        ax.plot(q["game_x_m"], q["game_y_m"], "o", color="gold", mec="k", ms=3.5)
    cb = fig.colorbar(im, ax=ax, shrink=0.35, pad=0.02)
    cb.set_label("steepest triangle in the quad (degrees)")
    ax.set_title(f"Stage 7 slope map, from output/heightmap.png: steepest triangle in each 1 m quad (either diagonal split)\n"
                 f"red = steeper than in Stage 6 ({int((inc > 0.01).sum())} quads; largest increase {inc.max():.3f}°). "
                 f"Steepest anywhere {st.max():.1f}°. Orange = Arbel cliff mask, dashed = boundary", fontsize=10)
    ax.set_xlabel("Game X (m, east)")
    ax.set_ylabel("Game Y (m, south)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# README
# ---------------------------------------------------------------------------

def write_readme(main_s, far_s, b, mask_info, path):
    """Stage 5's README, with the boundary, the cliff mask and the far terrain added."""
    from .stage5 import write_readme as base_readme
    base_readme(main_s, path)
    text = path.read_text(encoding="utf-8").replace(
        "Built by `python build_terrain.py --stage 5`.",
        "Built by `python build_terrain.py --stage 5` (landscape, lake) and `--stage 7` (boundary, cliff mask, far terrain).")
    text = text.replace(
        "| `import_settings.json` | The values below, in machine-readable form |",
        "| `import_settings.json` | The values below, in machine-readable form |\n"
        "| `boundary.json` | The outline of the playable land, split into four edges |\n"
        "| `playable_mask.png` | 8-bit, same size as the heightmap. White = the player can get there |\n"
        "| `cliff_mask_arbel.png` | 8-bit, same size as the heightmap. White = Arbel's cliff face, where rock cliff meshes go |\n"
        "| `far_terrain.png` / `.r16` | Low-detail land round the map, for distant scenery only (never walkable) |\n"
        "| `far_terrain_import_settings.json` | Import values for the far terrain |")
    fs = far_s
    text = text.replace("## Coordinates", f"""## The edges of the playable land

The land keeps its real shape everywhere. **East:** no message and no invisible wall. Hillsides steeper than {b['steepest_walk_deg']}° stop the player, so set the character's walkable floor angle to {b['steepest_walk_deg']}°, and Stage 15 closes the gaps between them (see `edge/`). **North, west and south** join later regions. Until then the player stops at the line and sees the message in `boundary.json`: use `first_release` in the first release and `story` once the acts are in. When a region joins, take its line and message away.

`playable_mask.png` is the same size as the heightmap: white = the player can get there. `boundary.json` holds its outline, split into the four edges.

## Arbel's cliff

The heightmap keeps Arbel's face as the real, smooth slope (steepest {mask_info['steepest_deg']:.1f}°). `cliff_mask_arbel.png` marks the face ({mask_info['area_m2']:,} m², game x {mask_info['bbox_game_m']['x'][0]}–{mask_info['bbox_game_m']['x'][1]}, y {mask_info['bbox_game_m']['y'][0]}–{mask_info['bbox_game_m']['y'][1]}): place rock cliff meshes there for the sheer rock, the ledges and the caves. It is the same size and orientation as the heightmap, so it can be imported as a landscape layer or read as a placement mask.

## Far terrain (distant scenery)

A second, separate Landscape (or a static mesh made from it), imported with these values:

| Setting | Value |
| --- | --- |
| Heightmap file | `far_terrain.png` |
| Section size | {fs['section_size_quads']} × {fs['section_size_quads']} quads |
| Sections per component | {fs['sections_per_component']} |
| Number of components | {fs['number_of_components']['x']} × {fs['number_of_components']['y']} |
| Overall resolution | {fs['resolution']['x']} × {fs['resolution']['y']} |
| Location (cm) | X {fs['location_cm']['x']:.0f}, Y {fs['location_cm']['y']:.0f}, Z {fs['location_cm']['z']:.6f} |
| Rotation | 0, 0, 0 |
| Scale | X {fs['scale']['x']}, Y {fs['scale']['y']}, Z {fs['scale']['z']} |

It is {fs['spacing_game_m']} m between vertices and reaches about {fs['reach_beyond_border_m']['min']:.0f}–{fs['reach_beyond_border_m']['max']:.0f} m beyond each edge of the heightmap. Under the main map it sits below the main ground everywhere (sunk {fs['sink_under_map_m']:.0f} m out of sight away from the edges), so it never shows through. Give it no collision.

## Coordinates""")
    path.write_text(text, encoding="utf-8")


# ---------------------------------------------------------------------------
# The stage
# ---------------------------------------------------------------------------

def run():
    import time
    from PIL import Image

    from .stage6 import artefact_checks
    params = load_params()
    p3, p5, p7 = params["stage3"], params["stage5"], params["stage7"]
    t0 = time.time()
    places_list = load_places()
    places = {p["name"]: p for p in places_list}

    # The main heightmap is Stage 5's. Read it back, and prove it is the real
    # terrain from Stage 3, unchanged.
    with open(OUTPUT / "import_settings.json", encoding="utf-8") as f:
        main_s = json.load(f)
    h = read_export("heightmap", main_s)
    base = np.load(DATA / p3["carved_height_file"]).astype(np.float64)
    water = np.asarray(Image.open(OUTPUT / "lake_mask.png")) == 255
    unit = main_s["encoding"]["cm_per_value"] / 100
    checks = {"heightmap_unchanged": {"max_difference_from_stage3_m": round(float(np.abs(h - base).max()), 6),
                                      "height_unit_m": unit,
                                      "ok": bool(np.abs(h - base).max() < unit)}}

    # Slopes compared with Stage 6. Stage 6 rendered Stage 5's 16-bit export
    # of the Stage 3 grid, so that is rebuilt here (encode, then decode) and
    # no cell of the current heightmap may be steeper than it.
    from .stage5 import decode, encode
    stage6 = decode(encode(base, main_s["scale"]["z"], main_s["location_cm"]["z"]),
                    main_s["scale"]["z"], main_s["location_cm"]["z"])
    st, st0 = triangle_slopes(h)[0], triangle_slopes(stage6)[0]
    inc = st - st0
    checks["slopes_vs_stage6"] = {"quads_steeper_than_stage6": int((inc > 0.01).sum()),
                                  "largest_increase_deg": round(float(inc.max()), 4),
                                  "steepest_anywhere_deg": round(float(st.max()), 2),
                                  "ok": bool(inc.max() <= 0.01)}

    # 1. The playable land and its outline.
    playable = find_playable(h, p7["playable"], p7["boundary"]["inset_m"])
    Image.fromarray(np.where(playable, 255, 0).astype(np.uint8)).save(OUTPUT / "playable_mask.png", optimize=True)
    b = boundary(params, playable)
    with open(OUTPUT / "boundary.json", "w", encoding="utf-8") as f:
        json.dump(b, f, indent=1, ensure_ascii=False)
    room = ndimage.distance_transform_edt(playable)
    pin = [{"name": p["name"], "to_edge_m": round(float(room[int(p["game_y_m"]), int(p["game_x_m"])]), 1)} for p in places_list]
    checks["boundary"] = {"all_places_inside": all(q["to_edge_m"] > 0 for q in pin),
                          "closest_place": min(pin, key=lambda q: q["to_edge_m"]),
                          "lake_inside": bool(playable[water].all()),
                          "playable_land_m2": int((playable & ~water).sum())}
    print(json.dumps(checks["boundary"], indent=1), [(e["edge"], e["length_m"]) for e in b["edges"]])

    # 2. Arbel's face and its cliff mask.
    pc = p7["cliff_mask_arbel"]
    mask, minfo = cliff_mask(h, pc)
    Image.fromarray(np.where(mask, 255, 0).astype(np.uint8)).save(OUTPUT / "cliff_mask_arbel.png", optimize=True)
    mask_back = np.asarray(Image.open(OUTPUT / "cliff_mask_arbel.png")) == 255
    vs = vertex_slopes(h)
    jj, ii = np.nonzero(mask)
    face_q = ndimage.binary_erosion(mask, iterations=1)[:-1, :-1]
    from .stage5 import png_header
    mw, mh, mdepth, mcol = png_header(OUTPUT / "cliff_mask_arbel.png")
    minfo.update({
        "area_m2": int(mask.sum()),
        "bbox_game_m": {"x": [int(ii.min()), int(ii.max())], "y": [int(jj.min()), int(jj.max())]},
        "steepest_deg": round(float(st[face_q].max()), 2),
        "mean_slope_deg": round(float(vs[mask].mean()), 1),
        "png": {"width": mw, "height": mh, "bit_depth": mdepth, "colour_type": mcol,
                "matches": bool(np.array_equal(mask_back, mask))},
    })
    # Stripes and terraces: Stage 6's artefact checks, on the whole map.
    art = artefact_checks(h, water, params["stage6"])
    checks["arbel"] = dict(minfo, limit_deg=pc["max_slope_deg"], ok=bool(minfo["steepest_deg"] <= pc["max_slope_deg"]))
    checks["artefacts"] = art
    print(f"Boundary and cliff mask done ({time.time() - t0:.0f} s)")

    # 3. Far terrain.
    far, fm = far_terrain(params, h)
    pf = p7["far_terrain"]
    ny, nx = h.shape
    x0, y0 = fm["origin_game_m"]
    sp = pf["spacing_game_m"]
    far_base = {
        "unreal_version": main_s["unreal_version"],
        "heightmap": "far_terrain.png (or far_terrain.r16: the same values)",
        "resolution": {"x": fm["size"][0], "y": fm["size"][1]},
        "section_size_quads": pf["section_quads"],
        "sections_per_component": "1 x 1",
        "number_of_components": dict(pf["components"]),
        "location_cm": {"x": x0 * 100, "y": y0 * 100, "z": 0.0},
        "rotation_deg": {"pitch": 0.0, "yaw": 0.0, "roll": 0.0},
        "scale": {"x": sp * 100, "y": sp * 100, "z": 0},
        "spacing_game_m": sp,
        "reach_beyond_border_m": {"min": round(min(-x0, -y0, x0 + (fm["size"][0] - 1) * sp - (nx - 1),
                                                   y0 + (fm["size"][1] - 1) * sp - (ny - 1)), 1),
                                  "max": round(max(-x0, -y0), 1)},
        "sink_under_map_m": pf["sink_under_map_m"], "seam_keep_m": pf["seam_keep_m"], "seam_sink_m": pf["seam_sink_m"],
        "collision": "none: scenery only, never walkable",
        "source_tiles": fm["tiles"],
        "coordinates": "Vertex (i, j) is at world X = location X + i * spacing * 100 cm, Y = location Y + j * spacing * 100 cm, "
                       "in the same frame as the main landscape (game (0, 0) = its NW corner).",
    }
    far_s, far_check = export_heightmap(far, "far_terrain", far_base, p5)
    with open(OUTPUT / "far_terrain_import_settings.json", "w", encoding="utf-8") as f:
        json.dump(far_s, f, indent=2)
    fd = read_export("far_terrain", far_s)
    fy, fx = (np.mgrid[0:ny, 0:nx] - np.array([y0, x0])[:, None, None]) / sp
    fz = ndimage.map_coordinates(fd, [fy.ravel(), fx.ravel()], order=1).reshape(h.shape)
    above = fz - h
    checks["far_terrain"] = dict(far_check, size=list(fm["size"]), origin_game_m=[x0, y0],
                                 height_range_m=[round(float(fd.min()), 2), round(float(fd.max()), 2)],
                                 far_minus_main_max_m=round(float(above.max()), 3),
                                 vertices_where_far_is_above_main=int((above > 0).sum()))
    write_readme(main_s, far_s, b, minfo, OUTPUT / "README.md")
    print(f"Far terrain exported ({time.time() - t0:.0f} s)")

    # 4. Renders, from the exported files.
    views = render_edges(h, water, fd, fm, places, b, playable, params, RENDERS / "stage7_edges.png")
    av = render_arbel(h, water, fd, fm, places, mask_back, params, RENDERS / "stage7_arbel.png")
    render_slope(h, stage6, mask_back, b, places, RENDERS / "stage7_slope.png")
    print(f"Rendered ({time.time() - t0:.0f} s)")

    report = {"edges_m": {e["edge"]: e["length_m"] for e in b["edges"]}, "checks": checks, "places": pin, "edge_views": views, "arbel_view": av}
    with open(RENDERS / "stage7_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(checks, indent=2, ensure_ascii=False))
    ok = (checks["heightmap_unchanged"]["ok"] and checks["slopes_vs_stage6"]["ok"] and checks["boundary"]["all_places_inside"]
          and checks["boundary"]["lake_inside"] and checks["arbel"]["ok"] and minfo["png"]["matches"]
          and checks["far_terrain"]["far_minus_main_max_m"] < 0)
    if not ok:
        raise SystemExit("Stage 7 check failed: see renders/stage7_report.json")