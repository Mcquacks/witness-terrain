"""Stage 7: the map's edges.

The game has no invisible walls, so the edges have to stop the player with
the land itself. This stage:

1. Arbel's north face. Shaped into a true sheer cliff: the upper two-thirds
   of the drop near-vertical (80 degrees or more), with narrow ledges partway
   down where caves can go. The cliff top's line and the land below stay as
   they were. This is a real cliff, not an edge wall, so it stays when other
   regions join on.
2. The wall route. Three lines, one between each pair of road gaps, each
   kept to its own sector of the map. Each is the cheapest path on a cost
   map where cheap = the real ground rises steeply on the path's outer side,
   so the route follows the real high ground (escarpments, gorge sides, hill
   fronts), passes outside every place on the map, and keeps off the lake.
3. The walls. Across a band along the route, the real rise is squeezed into
   a sheer face (steeper than 70 degrees). The land's own detail is kept on
   both sides; only the band's average slope is moved into the face.
4. The road gaps: where the playable land reaches the map's border. Written
   to output/edge_exits.json.
5. The far terrain: low-detail land 2-3 km beyond each edge, from the same
   data at the same scales, for distant scenery only.
6. Re-export the heightmap, then checks and renders, read from the exported
   files.

Directions: game +X = east, +Y = south. "Clockwise" is as seen on the map
(north up), so walking clockwise round the map the outside is on the left.
"""

import json
import math

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from .common import DATA, OUTPUT, RENDERS, load_params


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def border_distance(shape):
    """Distance (m) from each vertex to the nearest map border."""
    ny, nx = shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    return np.minimum.reduce([xx, nx - 1 - xx, yy, ny - 1 - yy]).astype(np.float64)


def load_places():
    with open(OUTPUT / "locations.json", encoding="utf-8") as f:
        return json.load(f)["places"]


def border_point(edge, along_m, shape):
    """Game (x, y) of a point on one border, along_m from that border's start
    (west end for north/south, north end for west/east)."""
    ny, nx = shape
    if edge == "north":
        return along_m, 0.0
    if edge == "south":
        return along_m, ny - 1.0
    if edge == "west":
        return 0.0, along_m
    if edge == "east":
        return nx - 1.0, along_m
    raise ValueError(edge)


def gap_middle(gap):
    """Along-border position (m) halfway between a gap's two end ranges."""
    a, b = gap["ccw_end_range_m"], gap["cw_end_range_m"]
    return (min(a[1], b[1]) + max(a[0], b[0])) / 2


# ---------------------------------------------------------------------------
# The wall route
# ---------------------------------------------------------------------------

# Eight neighbour steps on the route grid.
STEPS = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]


def clockwise_angle(xx, yy, centre):
    """Angle (degrees, 0-360) of points round the centre, increasing clockwise
    on the map (atan2 with +Y south already turns that way)."""
    return np.degrees(np.arctan2(yy - centre[1], xx - centre[0])) % 360


def route_cost_inputs(h, water, places, p7):
    """Slopes, border distance and the cells the route may use, on the route grid."""
    g = p7["route_grid_m"]
    ny0, nx0 = h.shape
    hs = ndimage.gaussian_filter(h, p7["route_slope_sigma_m"])
    gy, gx = np.gradient(hs)                                  # rise per metre
    sub = (slice(0, None, g), slice(0, None, g))
    gx, gy = gx[sub], gy[sub]
    dist = border_distance(h.shape)[sub]
    yy, xx = np.mgrid[0:ny0:g, 0:nx0:g].astype(np.float64)

    # Within each edge's zone depth of that edge.
    z = p7["zone_depth_m"]
    ok = (yy <= z["north"]) | (ny0 - 1 - yy <= z["south"]) | (xx <= z["west"]) | (nx0 - 1 - xx <= z["east"])
    # Off the lake and its shore.
    near_water = ndimage.distance_transform_edt(~water) <= p7["min_from_water_m"]
    ok &= ~near_water[sub]
    # Not right against the border: the wall's top needs room outside it.
    # The exception is the short run where a route leaves a road gap.
    close = dist < p7["min_from_border_m"]
    allow_close = np.zeros_like(ok)
    for gap in p7["gaps"]:
        for lo, hi in (gap["ccw_end_range_m"], gap["cw_end_range_m"]):
            allow_close |= gap_strip(gap["edge"], lo, hi, xx, yy, h.shape, p7["min_from_border_m"])
    ok &= ~close | allow_close

    # Every land place must end up inside: keep the route out of a buffer
    # round it, and out of a line from it to the map's middle, so the route
    # can only pass it on the border side.
    cx, cy = (nx0 - 1) / 2, (ny0 - 1) / 2
    for p in places:
        if p.get("water"):
            continue
        px, py = p["game_x_m"], p["game_y_m"]
        ok &= np.hypot(xx - px, yy - py) > p7["place_buffer_m"]
        ux, uy = cx - px, cy - py
        n = math.hypot(ux, uy)
        ux, uy = ux / n, uy / n
        along = (xx - px) * ux + (yy - py) * uy
        across = np.abs(-(xx - px) * uy + (yy - py) * ux)
        ok &= ~((along > 0) & (along < n) & (across <= 1.5 * g))
    return gx, gy, dist, ok, xx, yy


def gap_strip(edge, lo, hi, xx, yy, shape, depth_m):
    """Cells within depth_m of one border, between lo and hi (m) along it."""
    ny, nx = shape
    if edge == "north":
        return (yy < depth_m) & (xx >= lo) & (xx <= hi)
    if edge == "south":
        return (yy > ny - 1 - depth_m) & (xx >= lo) & (xx <= hi)
    if edge == "west":
        return (xx < depth_m) & (yy >= lo) & (yy <= hi)
    if edge == "east":
        return (xx > nx - 1 - depth_m) & (yy >= lo) & (yy <= hi)
    raise ValueError(edge)


def gap_end_nodes(edge, lo, hi, xx, yy, shape):
    """Route-grid node indices on one border, between lo and hi (m) along it."""
    ny, nx = shape
    g = xx[0, 1] - xx[0, 0]
    on = gap_strip(edge, lo, hi, xx, yy, shape, g / 2 + 1e-6)
    if edge == "south":                      # the route grid's last row may sit short of the border
        on = gap_strip(edge, lo, hi, xx, yy, shape, (ny - 1) - yy.max() + g / 2)
    if edge == "east":
        on = gap_strip(edge, lo, hi, xx, yy, shape, (nx - 1) - xx.max() + g / 2)
    return np.flatnonzero(on.ravel())


def route_graph(gx, gy, dist, ok, p7):
    """Directed graph: the cost of a step depends on which way it goes.

    Walking clockwise, the outside is on the left. A step costs its length
    divided by how steeply the ground rises towards the outside (plus
    cost_flat, so flat or falling ground is dear but not impossible), times a
    small penalty for being far in from the border. The cheapest path runs
    along the foot of steep ground that rises outwards.
    """
    ny, nx = gx.shape
    g = p7["route_grid_m"]
    eps, beta = p7["cost_flat"], p7["cost_inward_penalty"]
    scale = p7["inward_penalty_scale_m"]
    rows, cols, vals = [], [], []
    idx = np.arange(ny * nx).reshape(ny, nx)
    for dx, dy in STEPS:
        ys, xs = slice(max(0, -dy), ny - max(0, dy)), slice(max(0, -dx), nx - max(0, dx))
        yt, xt = slice(max(0, dy), ny - max(0, -dy)), slice(max(0, dx), nx - max(0, -dx))
        both = ok[ys, xs] & ok[yt, xt]
        L = math.hypot(dx, dy)
        ox, oy = dy / L, -dx / L                         # outward normal (left of travel)
        rise = 0.5 * ((gx[ys, xs] + gx[yt, xt]) * ox + (gy[ys, xs] + gy[yt, xt]) * oy)
        d = 0.5 * (dist[ys, xs] + dist[yt, xt])
        cost = g * L * (1 + beta * d / scale) / (eps + np.maximum(rise, 0))
        rows.append(idx[ys, xs][both])
        cols.append(idx[yt, xt][both])
        vals.append(cost[both])
    rows, cols, vals = map(np.concatenate, (rows, cols, vals))
    return coo_matrix((vals, (rows, cols)), shape=(ny * nx, ny * nx)).tocsr()


def find_route(h, water, places, p7):
    """The three wall lines, as arrays of game (x, y) points, with their gaps.

    Segment k runs clockwise from one gap's clockwise end to the next gap's
    counter-clockwise end, kept inside the map sector between the two gaps'
    middles (seen from the map's centre), so it can't go round the wrong way.
    """
    gx, gy, dist, ok, xx, yy = route_cost_inputs(h, water, places, p7)
    shape = h.shape
    centre = ((shape[1] - 1) / 2, (shape[0] - 1) / 2)
    ang = clockwise_angle(xx, yy, centre)
    gaps = {q["name"]: q for q in p7["gaps"]}
    segments = []
    for seg in p7["segments"]:
        a, b = gaps[seg["from"]], gaps[seg["to"]]
        a0 = clockwise_angle(*border_point(a["edge"], gap_middle(a), shape), centre)
        b0 = clockwise_angle(*border_point(b["edge"], gap_middle(b), shape), centre)
        sector = (ang - a0) % 360 <= (b0 - a0) % 360
        graph = route_graph(gx, gy, dist, ok & sector, p7)
        src = gap_end_nodes(a["edge"], *a["cw_end_range_m"], xx, yy, shape)
        tgt = gap_end_nodes(b["edge"], *b["ccw_end_range_m"], xx, yy, shape)
        d, pred, _ = dijkstra(graph, directed=True, indices=src, min_only=True, return_predecessors=True)
        best = tgt[np.argmin(d[tgt])]
        if not np.isfinite(d[best]):
            raise SystemExit(f"No wall route from the {a['name']} gap to the {b['name']} gap.")
        path = [best]
        while pred[path[-1]] >= 0:
            path.append(pred[path[-1]])
        path = path[::-1]
        pts = np.column_stack([xx.ravel()[path], yy.ravel()[path]])
        # Cut off any run along the border itself, so the line leaves and
        # meets the border once, then pin the two ends exactly onto it.
        g = p7["route_grid_m"]
        da = border_gap(a["edge"], pts, shape)
        db = border_gap(b["edge"], pts, shape)
        first = int(np.nonzero(da <= g / 2)[0].max())
        last = int(np.nonzero(db <= g / 2)[0].min())
        pts = pts[first:last + 1]
        pts[0] = border_point(a["edge"], along_border(a["edge"], pts[0]), shape)
        pts[-1] = border_point(b["edge"], along_border(b["edge"], pts[-1]), shape)
        segments.append({"from": a["name"], "to": b["name"], "points": pts, "cost": float(d[best])})
    return segments


def border_gap(edge, pts, shape):
    """Distance (m) from each point to one named border."""
    ny, nx = shape
    return {"north": pts[:, 1], "south": ny - 1 - pts[:, 1], "west": pts[:, 0], "east": nx - 1 - pts[:, 0]}[edge]


def along_border(edge, pt):
    return float(pt[0]) if edge in ("north", "south") else float(pt[1])


# ---------------------------------------------------------------------------
# Lines: smoothing, normals, and each cell's position relative to a line
# ---------------------------------------------------------------------------

def densify(pts, step=1.0):
    """Resample a polyline at an even spacing (m)."""
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(pts, axis=0).T))]
    n = max(int(round(d[-1] / step)), 1)
    s = np.linspace(0, d[-1], n + 1)          # both ends kept exactly
    return np.column_stack([np.interp(s, d, pts[:, 0]), np.interp(s, d, pts[:, 1])])


def smooth_pinned(xy, sigma):
    """Gaussian-smooth a line without moving its two end points (odd reflection)."""
    pad = int(4 * sigma) + 1
    pad = min(pad, len(xy) - 1)
    ext = np.vstack([2 * xy[0] - xy[pad:0:-1], xy, 2 * xy[-1] - xy[-2:-pad - 2:-1]])
    return ndimage.gaussian_filter1d(ext, sigma, axis=0)[pad:-pad]


def tangents_normals(xy):
    """Unit tangents, and normals to the left of travel (the outside, walking clockwise)."""
    t = np.gradient(xy, axis=0)
    t /= np.hypot(*t.T)[:, None]
    return t, np.column_stack([t[:, 1], -t[:, 0]])


def line_field(xy, normals, tangents, shape, reach):
    """For every cell within reach (m) of the line: its nearest line point, its
    signed distance along that point's normal (s, + = the normal's side) and
    its offset along the tangent. Returns full-size arrays; cells out of
    reach get index -1."""
    ny, nx = shape
    x0 = max(0, int(np.floor(xy[:, 0].min() - reach - 2)))
    x1 = min(nx, int(np.ceil(xy[:, 0].max() + reach + 3)))
    y0 = max(0, int(np.floor(xy[:, 1].min() - reach - 2)))
    y1 = min(ny, int(np.ceil(xy[:, 1].max() + reach + 3)))
    sub = np.full((y1 - y0, x1 - x0), -1, dtype=np.int64)
    # Mark the line on the grid at half-metre spacing so it has no holes.
    fine = densify(xy, 0.5)
    k_of_fine = np.searchsorted(np.r_[0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))],
                                np.r_[0, np.cumsum(np.hypot(*np.diff(fine, axis=0).T))], side="right") - 1
    k_of_fine = np.clip(k_of_fine, 0, len(xy) - 1)
    jj = np.clip(np.rint(fine[:, 1]).astype(int) - y0, 0, y1 - y0 - 1)
    ii = np.clip(np.rint(fine[:, 0]).astype(int) - x0, 0, x1 - x0 - 1)
    sub[jj, ii] = k_of_fine
    dist, (nj, ni) = ndimage.distance_transform_edt(sub < 0, return_indices=True)
    k = sub[nj, ni]
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float64)
    # Refine to the nearest of the neighbouring line points (the raster is coarse).
    best_k, best_d = k.copy(), np.full(k.shape, np.inf)
    for dk in range(-3, 4):
        kk = np.clip(k + dk, 0, len(xy) - 1)
        d2 = (xx - xy[kk, 0]) ** 2 + (yy - xy[kk, 1]) ** 2
        better = d2 < best_d
        best_k[better], best_d[better] = kk[better], d2[better]
    k = best_k
    dx, dy = xx - xy[k, 0], yy - xy[k, 1]
    s = dx * normals[k, 0] + dy * normals[k, 1]
    along = dx * tangents[k, 0] + dy * tangents[k, 1]
    far = dist > reach
    K = np.full(shape, -1, dtype=np.int64)
    S = np.zeros(shape)
    A = np.zeros(shape)
    K[y0:y1, x0:x1] = np.where(far, -1, k)
    S[y0:y1, x0:x1] = np.where(far, 0, s)
    A[y0:y1, x0:x1] = np.where(far, 0, along)
    return K, S, A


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


# ---------------------------------------------------------------------------
# Arbel's north face
# ---------------------------------------------------------------------------

def arbel_top_line(h, pa):
    """The cliff top: in each column, the first point north of the plateau
    where the ground starts falling faster than edge_slope_deg."""
    hs = ndimage.gaussian_filter(h, 1.0)
    y_lo, y_hi = pa["search_y_m"]
    lim = math.tan(math.radians(pa["edge_slope_deg"]))
    xs, ys = [], []
    for x in range(pa["x_range_m"][0], pa["x_range_m"][1] + 1):
        col = hs[y_lo:y_hi + 1, x]
        top = int(np.argmax(col[(y_hi - y_lo) // 2:])) + (y_hi - y_lo) // 2     # plateau high point
        y = top
        while y > 2 and (col[y] - col[y - 2]) / 2 < lim:
            y -= 1
        xs.append(x)
        ys.append(y_lo + y)
    xy = np.column_stack([xs, ndimage.gaussian_filter1d(np.array(ys, float), pa["line_smooth_sigma_m"], mode="nearest")])
    t, n = tangents_normals(xy)
    # The normal must point downhill, to the north (-Y).
    if n[len(n) // 2, 1] > 0:
        n = -n
    return xy, t, n


def ledge_window(i, n_pts, span, taper_frac=0.25):
    """0..1 along the face: 1 inside span (fractions of the face length), smooth ends."""
    f = i / max(n_pts - 1, 1)
    a, b = span
    w = (b - a) * taper_frac
    up = np.clip((f - a) / w, 0, 1)
    down = np.clip((b - f) / w, 0, 1)
    return 0.5 - 0.5 * np.cos(np.pi * np.minimum(up, down))


def arbel_profiles(h, xy, n, pa):
    """Per top-line point: real top and foot, the 2/3 point, and the new face layout."""
    u = np.arange(0, pa["foot_search_m"] + 0.01, 0.25)
    prof = np.stack([sample(h, xy[k] + u[:, None] * n[k]) for k in range(len(xy))])  # points x u
    top = prof[:, 0]
    lo = np.searchsorted(u, pa["foot_min_m"])
    k_foot = lo + np.argmin(prof[:, lo:], axis=1)
    foot = prof[np.arange(len(xy)), k_foot]
    drop = top - foot
    sheer = pa["sheer_fraction"] * drop                     # height of the near-vertical part
    base = top - sheer
    # Where the real slope comes back down to the base height: the bench ends there.
    below = prof <= (base - pa["bench_fall_m"])[:, None]
    below[:, :1] = False
    u_join = u[np.argmax(below, axis=1)]
    out = dict(top=top, foot=foot, u_foot=u[k_foot], drop=drop, sheer=sheer, base=base, u_join=u_join, u=u, prof=prof)
    for key in ("top", "foot", "u_foot", "drop", "sheer", "base", "u_join"):
        out[key + "_s"] = ndimage.gaussian_filter1d(out[key], pa["param_smooth_sigma_m"], mode="nearest")
    return out


def arbel_face_height(u, q, tan_face):
    """New height at distance u (m) out from the cliff top. All inputs are
    per-cell arrays; q holds that cell's profile values (see shape_arbel).

    From the top the face drops in near-vertical steps, broken by two ledges
    (flat strips q["w1"], q["w2"] m wide at fractions q["d1"], q["d2"] of the
    sheer height), down to the base at top - sheer. From the face's foot a
    bench runs out, falling slowly at first and then faster, to meet the real
    ground at u_join at its own height and slope. NaN = leave the cell as it
    is (u < 0 or u > u_join).
    """
    top, S = q["top"], q["sheer"]
    d1, d2 = q["d1"], q["d2"]
    w1, w2 = q["w1"], q["w2"]
    tilt1, tilt2 = 0.1 * np.clip(w1 / 0.5, 0, 1), 0.1 * np.clip(w2 / 0.5, 0, 1)
    # Break points along u, and heights at them.
    u1 = d1 * S / tan_face                     # end of first drop
    z1 = top - d1 * S
    u2 = u1 + w1                               # end of ledge 1
    z2 = z1 - tilt1
    u3 = u2 + (d2 - d1) * S / tan_face         # end of second drop
    z3 = z2 - (d2 - d1) * S
    u4 = u3 + w2                               # end of ledge 2
    z4 = z3 - tilt2
    u5 = u4 + (1 - d2) * S / tan_face          # foot of the face
    z5 = z4 - (1 - d2) * S
    z = np.full_like(u, np.nan)
    zone = [(u >= 0) & (u < u1), (u >= u1) & (u < u2), (u >= u2) & (u < u3), (u >= u3) & (u < u4),
            (u >= u4) & (u < u5)]
    vals = [top - (u - 0) * tan_face,
            z1 - tilt1 * (u - u1) / np.maximum(w1, 1e-6),
            z2 - (u - u2) * tan_face,
            z3 - tilt2 * (u - u3) / np.maximum(w2, 1e-6),
            z4 - (u - u4) * tan_face]
    for m, v in zip(zone, vals):
        z = np.where(m, v, z)
    # Bench: z = z5 + (z_join - z5) * f**p, f = 0..1 from the face foot to the
    # join. p is set so the slope at the join matches the real ground's.
    L = np.maximum(q["u_join"] - u5, 1.0)
    dz = q["z_join"] - z5
    p = np.clip(q["g_join"] * L / np.where(np.abs(dz) > 1e-6, dz, -1e-6), 1.0, 8.0)
    f = np.clip((u - u5) / L, 0, 1)
    bench = (u >= u5) & (u <= q["u_join"])
    z = np.where(bench, z5 + dz * f ** p, z)
    return z, u5


def shape_arbel(h, pa, seed):
    """Make Arbel's north face a sheer cliff. Returns the new grid and a record."""
    xy, t, n = arbel_top_line(h, pa)
    P = arbel_profiles(h, xy, n, pa)
    npts = len(xy)
    rng = np.random.default_rng(seed)
    per = {"top": P["top_s"]}
    for k, L in enumerate(pa["ledges"], start=1):
        win = np.array([ledge_window(i, npts, L["span_fraction"]) for i in range(npts)])
        wobble = ndimage.gaussian_filter1d(rng.standard_normal(npts), 6, mode="nearest")
        wobble *= L["depth_wobble"] / max(np.abs(wobble).max(), 1e-9)
        per[f"w{k}"] = L["width_m"] * win
        per[f"d{k}"] = L["depth_fraction"] + wobble
    # Full strength in the middle of the face, fading over taper_m at each end:
    # the sheer height itself shrinks to nothing there.
    i = np.arange(npts)
    strength = np.clip(np.minimum(i, npts - 1 - i) / pa["taper_m"], 0, 1)
    strength = 0.5 - 0.5 * np.cos(np.pi * strength)
    per["sheer"] = strength * P["sheer_s"]
    base = P["top_s"] - per["sheer"]
    # Where the bench meets the real ground: the first point that has fallen
    # bench_fall_m below the base; the real height and slope there.
    u, prof = P["u"], P["prof"]
    below = prof <= (base - pa["bench_fall_m"])[:, None]
    below[:, :1] = False
    kj = np.argmax(below, axis=1)
    per["u_join"] = ndimage.gaussian_filter1d(u[kj], pa["param_smooth_sigma_m"], mode="nearest")
    per["z_join"] = np.array([np.interp(per["u_join"][k], u, prof[k]) for k in range(npts)])
    grad = np.gradient(prof, u, axis=1)
    per["g_join"] = np.array([np.interp(per["u_join"][k], u, grad[k]) for k in range(npts)])
    per["strength"] = strength

    reach = float(per["u_join"].max()) + 3
    K, S, A = line_field(xy, n, t, h.shape, reach)
    cells = (K >= 0) & (S >= -1.5)
    jj, ii = np.nonzero(cells)
    # Each cell's profile values, blended between the two nearest top-line
    # points by its offset along the line, so neighbouring cells match.
    kf = np.clip(K[cells] + A[cells], 0, npts - 1)
    k0 = np.floor(kf).astype(int)
    k1 = np.minimum(k0 + 1, npts - 1)
    fr = kf - k0
    q = {key: v[k0] * (1 - fr) + v[k1] * fr for key, v in per.items()}
    nrm = n[k0] * (1 - fr)[:, None] + n[k1] * fr[:, None]
    nrm /= np.hypot(*nrm.T)[:, None]
    ss = S[cells]
    tan_face = math.tan(math.radians(pa["face_angle_deg"]))
    # 4 x 4 samples across each vertex's square, averaged, so the sharp face
    # doesn't alias into a staircase on the 1 m grid.
    ns = pa["supersample"]
    offs = (np.arange(ns) - (ns - 1) / 2) / ns * pa["supersample_footprint_m"]
    old = h[jj, ii]
    acc = np.zeros(len(jj))
    for oy in offs:
        for ox in offs:
            z, _ = arbel_face_height(ss + ox * nrm[:, 0] + oy * nrm[:, 1], q, tan_face)
            acc += np.where(np.isnan(z), old, z)
    shaped = acc / ns ** 2
    # Where the normals of a curving face converge, neighbouring cells can take
    # their profile from points far apart along the line. On the bench that
    # leaves faint seams, so the bench's change is smoothed a little there
    # (never the face itself).
    delta = np.zeros(h.shape)
    delta[jj, ii] = q["strength"] * (shaped - old)
    u5 = arbel_face_height(np.zeros(len(jj)), q, tan_face)[1]
    on_bench = np.zeros(h.shape, bool)
    on_bench[jj, ii] = ss > u5 + pa["bench_smooth_from_face_m"]
    soft = ndimage.gaussian_filter(delta, pa["bench_smooth_sigma_m"])
    delta = np.where(on_bench, soft, delta)
    new = h + delta
    zone = np.abs(delta) > 1e-3
    _, face_foot = arbel_face_height(np.zeros(npts), {k: v for k, v in per.items()}, tan_face)
    return new, dict(line=xy, normals=n, tangents=t, profiles=P, per=per, base=base,
                     face_foot_u=face_foot, zone=zone, tan_face=tan_face)

# ---------------------------------------------------------------------------
# The edge walls
# ---------------------------------------------------------------------------

def smooth_noise(rng, n, sigma):
    """Smooth random wobble along a line, scaled to a peak of 1."""
    w = ndimage.gaussian_filter1d(rng.standard_normal(n + int(8 * sigma)), sigma)[int(4 * sigma):int(4 * sigma) + n]
    return w / max(np.abs(w).max(), 1e-9)


def nearest_edge(xy, shape):
    """Which map border each point is nearest to."""
    ny, nx = shape
    d = np.stack([xy[:, 1], nx - 1 - xy[:, 0], ny - 1 - xy[:, 1], xy[:, 0]])
    return np.array(["north", "east", "south", "west"])[np.argmin(d, axis=0)]


def wall_lines(h, segments, p7, seed):
    """Final wall lines: smoothed, wobbled, with face heights and edge tags."""
    pr, pw = p7["route"], p7["wall"]
    hs = ndimage.gaussian_filter(h, pw["rise_sample_sigma_m"])
    rng = np.random.default_rng(seed)
    lines = []
    for seg in segments:
        xy = smooth_pinned(densify(seg["points"], 1.0), pr["line_smooth_sigma_m"])
        xy = densify(xy, 1.0)
        n_pts = len(xy)
        t, n = tangents_normals(xy)
        # Wobble the line sideways at two scales so it is never straight;
        # none at the ends, which stay pinned to the border.
        wob = sum(W["amplitude_m"] * smooth_noise(rng, n_pts, W["sigma_m"]) for W in pw["wiggle"])
        i = np.arange(n_pts)
        end = np.clip(np.minimum(i, n_pts - 1 - i) / pw["end_taper_m"], 0, 1)
        xy = xy + n * (wob * end)[:, None]
        t, n = tangents_normals(xy)
        w = pw["band_half_m"]
        rise = sample(hs, xy + w * n) - sample(hs, xy - w * n)
        rise = ndimage.gaussian_filter1d(rise, pw["rise_smooth_sigma_m"], mode="nearest")
        face = np.clip(pw["face_fraction_of_rise"] * rise, pw["min_face_m"], pw["max_face_m"])
        boosted = pw["face_fraction_of_rise"] * rise < pw["min_face_m"]
        edge = nearest_edge(xy, h.shape)
        # Edges listed in skip_edges (a region has joined there) get no wall.
        keep = (~np.isin(edge, pw["skip_edges"])).astype(float)
        keep = ndimage.gaussian_filter1d(keep, 10, mode="nearest") if pw["skip_edges"] else keep
        lines.append(dict(seg=seg, xy=xy, t=t, n=n, rise=rise, face=face * keep, boosted=boosted & (keep > 0.5),
                          edge=edge, keep=keep))
    return lines


def apply_wall(h, line, pw, protect):
    """Squeeze the band's average rise into a sheer face along one line.

    For a cell at signed distance s from the line (+ = outside), with face
    height A at its nearest line point:
        r(s) = smoothstep over the band (0 at s = -w, 1 at s = +w)
        t(s) = 0 inside the face, 1 outside it (a hard step, or a slope
               A / tan(angle) wide for tall faces)
        new = old + A * (t(s) - r(s))
    Both band edges are untouched (r = t there) and the land's own detail is
    kept everywhere; the ground inside is lowered and the ground outside
    raised by up to A/2 next to the face. 'protect' cells (Arbel) are left alone.
    """
    w = pw["band_half_m"]
    K, S, Al = line_field(line["xy"], line["n"], line["t"], h.shape, w + 2)
    cells = (K >= 0) & (np.abs(S) <= w)
    jj, ii = np.nonzero(cells)
    npts = len(line["xy"])
    kf = np.clip(K[cells] + Al[cells], 0, npts - 1)
    A = np.interp(kf, np.arange(npts), line["face"])
    s = S[cells]
    # A face narrower than about 1.5 m can't be drawn as a slope on a 1 m grid:
    # vertices that land partway up it would make walkable steps. Those faces
    # are one hard step (every vertex is at the foot or the top), so every
    # triangle across them rises at least A over 1 m. Taller faces are drawn
    # as a slope at face_angle_deg, which spans enough cells to stay steep.
    f = A / math.tan(math.radians(pw["face_angle_deg"]))
    ramp = f >= pw["ramp_min_width_m"]
    x = np.clip((s + w) / (2 * w), 0, 1)
    r = x * x * (3 - 2 * x)
    tt = np.where(ramp, np.clip(0.5 + s / np.maximum(f, 1e-6), 0, 1), (s >= 0).astype(float))
    delta = A * (tt - r)
    hit = protect[jj, ii]
    delta[hit] = 0.0
    out = h.copy()
    out[jj, ii] += delta
    band = np.zeros(h.shape, bool)
    band[jj, ii] = True
    return out, band, int(hit.sum()), K, S


# ---------------------------------------------------------------------------
# Inside / outside, gaps, and the wall checks
# ---------------------------------------------------------------------------

def outside_polygon(xy, shape):
    """The land between one wall line and the border it cuts off, as a polygon:
    the line, then the border walked back from the line's end to its start."""
    ny, nx = shape
    W, H = nx - 1, ny - 1
    total = 2 * (W + H)

    def perim(p):                       # clockwise distance round the border from (0, 0)
        x, y = p                        # (measured at the nearest border)
        k = int(np.argmin([y, W - x, H - y, x]))
        return [x, W + y, W + H + (W - x), 2 * W + H + (H - y)][k]
    corners = [(0, 0), (W, 0), (W, H), (0, H)]
    pe, ps = perim(xy[-1]), perim(xy[0])
    span = (pe - ps) % total
    back = sorted(((pe - perim(c)) % total, c) for c in corners if 0 < (pe - perim(c)) % total < span)
    return [tuple(p) for p in xy] + [c for _, c in back]


def playable_mask(lines, shape):
    """True where the player can be: everything not cut off by a wall."""
    from PIL import Image, ImageDraw
    img = Image.new("L", (shape[1], shape[0]), 0)
    dr = ImageDraw.Draw(img)
    for L in lines:
        dr.polygon(outside_polygon(L["xy"], shape), fill=1)
    play = np.asarray(img) == 0
    # Next to each wall, use the same rule that places the face (a vertex is
    # outside when it is on the far side of the line, s >= 0), so the mask
    # and the step agree cell for cell; the polygon's own rounding can be a
    # cell off.
    for L in lines:
        K, S, _ = line_field(L["xy"], L["n"], L["t"], shape, 4)
        near = (K >= 0) & (np.abs(S) <= 3)
        play = np.where(near, S < 0, play)
    return play


def triangle_graph_components(h, region, limit_deg, split):
    """Connected groups of walkable triangles (slope <= limit) inside 'region'
    (a quad mask). split 'ad' = each quad cut top-left to bottom-right, 'bc' =
    top-right to bottom-left. Returns labels for the two triangles of each
    quad (-1 = not walkable or not in region)."""
    from scipy.sparse.csgraph import connected_components
    a, b = h[:-1, :-1], h[:-1, 1:]
    c, d = h[1:, :-1], h[1:, 1:]
    lim = math.tan(math.radians(limit_deg))
    if split == "ad":     # T1 = (a, b, d) upper-right, T2 = (a, c, d) lower-left
        s1, s2 = np.hypot(b - a, d - b), np.hypot(c - a, d - c)
    else:                 # T1 = (a, b, c) upper-left, T2 = (b, c, d) lower-right
        s1, s2 = np.hypot(b - a, c - a), np.hypot(d - c, d - b)
    ok1 = region & (s1 <= lim)
    ok2 = region & (s2 <= lim)
    qy, qx = region.shape
    id1 = np.full(region.shape, -1, np.int64)
    id2 = np.full(region.shape, -1, np.int64)
    n1 = int(ok1.sum())
    id1[ok1] = np.arange(n1)
    id2[ok2] = n1 + np.arange(int(ok2.sum()))
    pairs = [(id1, id2, (0, 0))]                 # the two halves of one quad (shared diagonal)
    if split == "ad":
        pairs += [(id1, id2, (-1, 0)),           # T1's top edge = quad above's T2 bottom edge
                  (id1, id2, (0, 1))]            # T1's right edge = right quad's T2 left edge
    else:
        pairs += [(id1, id2, (-1, 0)),           # T1's top edge = quad above's T2 bottom edge
                  (id1, id2, (0, -1))]           # T1's left edge = left quad's T2 right edge
    rows, cols = [], []
    for A_, B_, (dy, dx) in pairs:
        src = A_[max(0, -dy):qy - max(0, dy), max(0, -dx):qx - max(0, dx)]
        dst = B_[max(0, dy):qy - max(0, -dy), max(0, dx):qx - max(0, -dx)]
        m = (src >= 0) & (dst >= 0)
        rows.append(src[m])
        cols.append(dst[m])
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    N = n1 + int(ok2.sum())
    g = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(N, N))
    _, lab = connected_components(g, directed=False)
    L1 = np.where(id1 >= 0, lab[np.maximum(id1, 0)], -1)
    L2 = np.where(id2 >= 0, lab[np.maximum(id2, 0)], -1)
    return L1, L2


# ---------------------------------------------------------------------------
# Road gaps
# ---------------------------------------------------------------------------

def gap_exits(lines, gaps, h, edges_status, inset_m):
    """Each road gap's mouth on the border, from the wall lines either side of it."""
    shape = h.shape
    out = []
    for gap in gaps:
        e = gap["edge"]
        # The line arriving at this gap ends on its counter-clockwise side;
        # the line leaving it starts on its clockwise side.
        arrive = next(L for L in lines if L["seg"]["to"] == gap["name"])["xy"][-1]
        leave = next(L for L in lines if L["seg"]["from"] == gap["name"])["xy"][0]
        a, b = along_border(e, arrive), along_border(e, leave)
        mid = (a + b) / 2
        bx, by = border_point(e, mid, shape)
        inward = {"north": (0, 1), "south": (0, -1), "west": (1, 0), "east": (-1, 0)}[e]
        mx, my = bx + inward[0] * inset_m, by + inward[1] * inset_m
        z_mouth = float(sample(h, np.array([[bx, by]]))[0])
        z_mark = float(sample(h, np.array([[mx, my]]))[0])
        out.append({
            "name": gap["name"], "road": gap["road"], "edge": e, "edge_status": edges_status[e],
            "mouth_from_m": round(min(a, b), 1), "mouth_to_m": round(max(a, b), 1),
            "mouth_width_m": round(abs(b - a), 1),
            "mouth_middle": {"game_x_m": round(bx, 2), "game_y_m": round(by, 2), "ground_m": round(z_mouth, 3),
                             "unreal_x_cm": round(bx * 100, 1), "unreal_y_cm": round(by * 100, 1),
                             "unreal_z_cm": round(z_mouth * 100, 1)},
            "marker": {"game_x_m": round(mx, 2), "game_y_m": round(my, 2), "ground_m": round(z_mark, 3),
                       "unreal_x_cm": round(mx * 100, 1), "unreal_y_cm": round(my * 100, 1),
                       "unreal_z_cm": round(z_mark * 100, 1),
                       "note": f"suggested caravan stop / milestone, {inset_m:.0f} m in from the border"},
            "outward_direction": {"north": "north (-Y)", "south": "south (+Y)", "west": "west (-X)", "east": "east (+X)"}[e],
        })
    return out


# ---------------------------------------------------------------------------
# Far terrain
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Renders
# ---------------------------------------------------------------------------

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


def render_views(h, water, far, fmeta, places, params):
    """The edge views, from the exported files."""
    from matplotlib import pyplot as plt

    from .stage6 import heading, surface_colours
    p6, p7 = params["stage6"], params["stage7"]
    pv = dict(p6, **p7["view_settings"])
    rgb = surface_colours(h, water, p6)
    frgb = far_colours(far, fmeta["spacing"], p6)
    out = []
    for v in p7["views"]:
        cam = dict(v)
        if "place" in cam:
            p = places[cam["place"]]
            cam["x"], cam["y"] = p["game_x_m"], p["game_y_m"]
        if "look_at" in cam:
            la = cam["look_at"]
            tx, ty = (places[la]["game_x_m"], places[la]["game_y_m"]) if isinstance(la, str) else la
            cam["yaw_deg"] = math.degrees(math.atan2(ty - cam["y"], tx - cam["x"]))
        ground = float(ndimage.map_coordinates(np.where(water, 0.0, h), [[cam["y"]], [cam["x"]]], order=1)[0])
        cam["eye_z"] = ground + cam["eye_height_m"]
        pvv = dict(pv, **({"fov_deg": v["fov_deg"]} if "fov_deg" in v else {}))
        img = render_world(h, water, rgb, far, frgb, fmeta, cam, pvv)
        fig, ax = plt.subplots(figsize=(pvv["image_size"][0] / 100, pvv["image_size"][1] / 100 + 0.5), dpi=100)
        ax.imshow(img)
        ax.set_axis_off()
        ax.set_title(f"{v['title']}\neye at game ({cam['x']:.0f}, {cam['y']:.0f}), {cam['eye_z']:.1f} m, "
                     f"heading {heading(cam['yaw_deg'])}, {pvv['fov_deg']}° field of view; "
                     f"beyond the border: far terrain", fontsize=10)
        fig.tight_layout()
        fig.savefig(RENDERS / v["file"])
        plt.close(fig)
        out.append({"file": v["file"], "eye_game_xyz": [round(cam["x"], 1), round(cam["y"], 1), round(cam["eye_z"], 2)],
                    "heading": heading(cam["yaw_deg"])})
    return out


def render_edges_map(h, water, play, lines, exits, arb, places, edges_status, path):
    """Where the walls and gaps are."""
    from matplotlib import pyplot as plt
    from matplotlib.colors import LightSource, Normalize
    ny, nx = h.shape
    fig, ax = plt.subplots(figsize=(11, 14.6), dpi=150)
    ls = LightSource(azdeg=315, altdeg=45)
    ax.imshow(ls.hillshade(h, vert_exag=2), cmap="gray", extent=[0, nx - 1, ny - 1, 0])
    ax.imshow(np.where(water, 1.0, np.nan), cmap="Blues", vmin=0, vmax=1.6, extent=[0, nx - 1, ny - 1, 0])
    ax.imshow(np.where(play, np.nan, 1.0), cmap="Greys", vmin=0, vmax=1.2, alpha=0.45, extent=[0, nx - 1, ny - 1, 0])
    norm = Normalize(5, 30)
    for L in lines:
        sc = ax.scatter(L["xy"][::2, 0], L["xy"][::2, 1], c=L["face"][::2], cmap="autumn_r", norm=norm, s=3, lw=0)
        b = L["boosted"]
        ax.scatter(L["xy"][b, 0][::6], L["xy"][b, 1][::6], s=1.5, color="magenta", lw=0)
    ax.plot(arb["line"][:, 0], arb["line"][:, 1], color="cyan", lw=2.5)
    ax.annotate("Arbel north face (sheer, real cliff)", arb["line"][len(arb["line"]) // 2], xytext=(30, -30),
                textcoords="offset points", fontsize=8, color="darkcyan", arrowprops=dict(arrowstyle="-", color="darkcyan"))
    for g in exits:
        e, a, b = g["edge"], g["mouth_from_m"], g["mouth_to_m"]
        p0, p1 = border_point(e, a, h.shape), border_point(e, b, h.shape)
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color="lime", lw=7, solid_capstyle="butt")
        m = g["marker"]
        ax.plot(m["game_x_m"], m["game_y_m"], "s", color="lime", mec="k", ms=7)
        ax.annotate(f"{g['road']}\ngap {g['mouth_width_m']:.0f} m wide", (m["game_x_m"], m["game_y_m"]),
                    xytext={"north": (-60, -40), "south": (10, -35), "west": (20, 10), "east": (-120, 10)}[e],
                    textcoords="offset points", fontsize=8, bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.5))
    for p in places.values():
        if p["kind"] != "water":
            ax.plot(p["game_x_m"], p["game_y_m"], "o", color="gold", mec="k", ms=4)
    for e, (x, y, rot) in {"north": (nx / 2, -40, 0), "south": (nx / 2, ny + 70, 0),
                           "west": (-60, ny / 2, 90), "east": (nx + 60, ny / 2, 270)}.items():
        ax.text(x, y, f"{e} edge: {edges_status[e]}", ha="center", va="center", rotation=rot, fontsize=9,
                color="k" if edges_status[e] == "permanent" else "dimgray")
    cb = fig.colorbar(sc, ax=ax, shrink=0.35, pad=0.06)
    cb.set_label("wall face height (game m); magenta = built up to the minimum")
    ax.set_xlim(-90, nx + 90)
    ax.set_ylim(ny + 100, -70)
    ax.set_aspect("equal")
    ax.set_title("Stage 7: the map's edges, read from output/heightmap.png\n"
                 "grey = beyond the walls (scenery only), green = road gaps, square = suggested marker, "
                 "cyan = Arbel's sheer north face", fontsize=10)
    ax.set_xlabel("Game X (m, east)")
    ax.set_ylabel("Game Y (m, south)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def render_slope_map(h, water, lines, exits, limit_deg, path):
    """Steepest triangle in every quad; red = steeper than the limit."""
    from matplotlib import pyplot as plt
    from matplotlib.colors import ListedColormap
    steep, _, _ = triangle_slopes(h)
    ny, nx = steep.shape
    # Show every 2 x 2 block's steepest quad, so 1 m faces stay visible.
    pooled = ndimage.maximum_filter(steep, size=2)[::2, ::2]
    fig, ax = plt.subplots(figsize=(11.5, 15.5), dpi=200)
    grey = np.clip(pooled / limit_deg, 0, 1)
    ax.imshow(grey, cmap="Greys", vmin=0, vmax=1.6, extent=[0, nx, ny, 0], interpolation="nearest")
    ax.imshow(np.where(pooled > limit_deg, 1.0, np.nan), cmap=ListedColormap(["red"]), extent=[0, nx, ny, 0],
              interpolation="nearest")
    ax.imshow(np.where(water[::2, ::2], 1.0, np.nan), cmap="Blues", vmin=0, vmax=1.6, extent=[0, nx, ny, 0])
    for g in exits:
        p0 = border_point(g["edge"], g["mouth_from_m"], h.shape)
        p1 = border_point(g["edge"], g["mouth_to_m"], h.shape)
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color="lime", lw=6, solid_capstyle="butt")
    ax.set_title(f"Stage 7 slope map: steepest triangle in each 1 m quad (either diagonal split), from output/heightmap.png\n"
                 f"red = steeper than {limit_deg}°, grey = gentler (darker = steeper), green = road gaps", fontsize=10)
    ax.set_xlabel("Game X (m, east)")
    ax.set_ylabel("Game Y (m, south)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def render_arbel_profile(before, after, arb, stats, path):
    """Arbel's north face before and after, through the Stage 6 steepest cell."""
    from matplotlib import pyplot as plt
    i0, j0 = stats["profile_through_game_xy"]
    ux, uy = stats["profile_direction_xy"]
    t = np.arange(-30, 110, 0.05)
    pts = np.column_stack([i0 + ux * t, j0 + uy * t])
    zb, za = sample(before, pts), sample(after, pts)
    fig, axs = plt.subplots(1, 2, figsize=(15, 6.2), dpi=150, gridspec_kw={"width_ratios": [2.2, 1]})
    ax = axs[0]
    ax.fill_between(t, za, -2, color="tan", alpha=0.35)
    ax.plot(t, zb, color="gray", lw=1.5, label="before (Stage 6)")
    ax.plot(t, za, color="saddlebrown", lw=2, label="after (Stage 7)")
    for name, key, dy in [("cliff top", "top_m", 4), ("face foot (2/3 down)", "base_m", -6), ("foot of the slope", "foot_m", -6)]:
        ax.axhline(stats[key], color="k", lw=0.5, ls=":")
        ax.text(t[-1], stats[key] + dy * 0.3, f"{name} {stats[key]:.1f} m", ha="right", fontsize=8)
    for k, L in enumerate(stats["ledges_on_profile"], start=1):
        ax.annotate(f"ledge {k}: {L['width_m']:.1f} m wide at {L['height_m']:.1f} m", (L["u_m"], L["height_m"]),
                    xytext=(25, 8 + 10 * k), textcoords="offset points", fontsize=8, arrowprops=dict(arrowstyle="->"))
    ax.set_xlabel("distance from the cliff top line, out over the valley (game m)")
    ax.set_ylabel("game height (m)")
    ax.set_aspect("equal")
    ax.set_xlim(-30, 110)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left")
    ax.set_title(f"Arbel's north face, profile through game {tuple(stats['profile_through_game_xy'])} (Stage 6's steepest cell)\n"
                 f"drop {stats['drop_m']:.1f} m; upper two-thirds: {stats['sheer_part_m']:.1f} m, "
                 f"average {stats['sheer_mean_slope_deg']:.1f}° over its steps (before: {stats['before_same_part_slope_deg']:.1f}°)",
                 fontsize=10)
    ax2 = axs[1]
    tt = (t > -3) & (t < 14)
    ax2.plot(t[tt], zb[tt], color="gray", lw=1.5)
    ax2.plot(t[tt], za[tt], color="saddlebrown", lw=2)
    ax2.set_aspect("equal")
    ax2.grid(alpha=0.3)
    ax2.set_title("the face, close up (same scale both ways)", fontsize=10)
    ax2.set_xlabel("game m")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

def arbel_stats(before, after, arb, through_xy, limit_face_deg):
    """Measure the new face on the exported heights, along one profile and
    along every top-line point where the cliff is at full strength."""
    xy, n, t = arb["line"], arb["normals"], arb["tangents"]
    per, base, u5 = arb["per"], arb["base"], arb["face_foot_u"]
    tan_lim = math.tan(math.radians(limit_face_deg))
    du = 0.05
    uu = np.arange(-30, 110 + du / 2, du)

    def measure(k, zz):
        """Steep drop (slope >= limit) on the face, the flat runs, for one profile."""
        face = (uu >= -0.5) & (uu <= u5[k] + 1.0)
        dz = -np.diff(zz) / du
        steep = (dz >= tan_lim) & face[:-1]
        drop = float(np.sum(dz[steep]) * du)
        run_ = float(np.sum(steep) * du)
        flat = (np.abs(dz) < math.tan(math.radians(30))) & face[:-1] & (uu[:-1] > 0.3) & (uu[:-1] < u5[k] - 0.3)
        lab, nl = ndimage.label(flat)
        ledges = []
        for c in range(1, nl + 1):
            idx = np.nonzero(lab == c)[0]
            if len(idx) * du >= 0.75:
                m = idx[len(idx) // 2]
                ledges.append({"u_m": round(float(uu[m]), 2), "width_m": round(len(idx) * du, 2),
                               "height_m": round(float(zz[m]), 2)})
        return drop, run_, ledges

    # The profile through the Stage 6 steepest cell.
    along = np.einsum("ij,ij->i", np.asarray(through_xy)[None, :] - xy, t)
    side = np.einsum("ij,ij->i", np.asarray(through_xy)[None, :] - xy, n)
    k = int(np.argmin(np.abs(along) + 1000 * (side < 0)))
    pts = xy[k] + uu[:, None] * n[k]
    zb, za = sample(before, pts), sample(after, pts)
    drop_k, run_k, ledges_k = measure(k, za)
    sheer = float(per["sheer"][k])
    ub = float(uu[np.argmax((uu >= 0) & (zb <= base[k]))])
    P = arb["profiles"]
    stats = {
        "profile_through_game_xy": [round(float(xy[k][0]), 1), round(float(xy[k][1]), 1)],
        "profile_direction_xy": [round(float(n[k][0]), 4), round(float(n[k][1]), 4)],
        "stage6_cell": list(through_xy),
        "top_m": round(float(per["top"][k]), 2),
        "base_m": round(float(base[k]), 2),
        "foot_m": round(float(P["foot_s"][k]), 2),
        "drop_m": round(float(per["top"][k] - P["foot_s"][k]), 2),
        "sheer_part_m": round(sheer, 2),
        "sheer_fraction_of_drop": round(sheer / float(per["top"][k] - P["foot_s"][k]), 3),
        "steep_drop_m": round(drop_k, 2),
        "steep_drop_fraction_of_sheer_part": round(drop_k / sheer, 3),
        "sheer_mean_slope_deg": round(math.degrees(math.atan2(drop_k, run_k)), 1),
        "before_same_part_slope_deg": round(math.degrees(math.atan2(sheer, ub)), 1),
        "before_same_part_run_m": round(ub, 1),
        "after_face_run_m": round(float(u5[k]), 2),
        "ledges_on_profile": ledges_k,
        "face_foot_to_join_m": [round(float(u5[k]), 1), round(float(per["u_join"][k]), 1)],
    }
    # Every top-line point at full strength.
    full = np.nonzero(per["strength"] >= 0.999)[0]
    fr, nled = [], []
    for kk in full:
        z = sample(after, xy[kk] + uu[:, None] * n[kk])
        d_, _, L_ = measure(kk, z)
        fr.append(d_ / per["sheer"][kk])
        nled.append(len(L_))
    steep, _, _ = triangle_slopes(after)
    zone_q = arb["zone"][:-1, :-1]
    top_change = np.abs(sample(after, xy) - sample(before, xy))
    K, S, _ = line_field(xy, n, t, before.shape, 5)
    behind = (K >= 0) & (S < -0.5)
    stats["along_face"] = {
        "face_length_full_strength_m": int(len(full)),
        "face_length_total_m": int(len(xy)),
        "steep_fraction_of_sheer_min": round(float(np.min(fr)), 3),
        "steep_fraction_of_sheer_median": round(float(np.median(fr)), 3),
        "ledges_per_profile_counts": {str(c): int(np.sum(np.array(nled) == c)) for c in sorted(set(nled))},
        "steepest_triangle_deg_before": round(float(triangle_slopes(before)[0][zone_q].max()), 1),
        "steepest_triangle_deg_after": round(float(steep[zone_q].max()), 1),
        "quads_steeper_than_80_before": int((triangle_slopes(before)[0][zone_q] > 80).sum()),
        "quads_steeper_than_80_after": int((steep[zone_q] > 80).sum()),
        "cells_changed": int(arb["zone"].sum()),
        "deepest_cut_m": round(float((before - after)[arb["zone"]].max()), 2),
        "largest_raise_m": round(float((after - before)[arb["zone"]].max()), 3),
        "height_change_on_the_line_itself_max_m (sampled between vertices)": round(float(top_change.max()), 3),
        "behind_top_line_change_max_m (vertices over 0.5 m back from it)": round(float(np.abs(after - before)[behind].max()), 4),
        "changed_out_to_m_from_top": round(float(per["u_join"].max()), 1),
    }
    return stats


def wall_slope_check(h, lines, limit_deg):
    """For each 1 m of wall: the steepest triangle within one cell of it."""
    steep, _, _ = triangle_slopes(h)
    big = ndimage.maximum_filter(steep, size=3)
    out = []
    for L in lines:
        keep = L["keep"] > 0.5
        x = np.clip(np.floor(L["xy"][:, 0]).astype(int), 0, steep.shape[1] - 1)
        y = np.clip(np.floor(L["xy"][:, 1]).astype(int), 0, steep.shape[0] - 1)
        s = big[y, x][keep]
        out.append({"from": L["seg"]["from"], "to": L["seg"]["to"], "length_m": int(keep.sum()),
                    "steepest_min_deg": round(float(s.min()), 1), "steepest_median_deg": round(float(np.median(s)), 1),
                    "metres_not_steeper_than_limit": int((s <= limit_deg).sum())})
    return out


def connectivity_check(h, play, limit_deg):
    """Over the whole map, can any walkable triangle inside reach one outside?"""
    region = np.ones((h.shape[0] - 1, h.shape[1] - 1), bool)
    qin = play[:-1, :-1] & play[:-1, 1:] & play[1:, :-1] & play[1:, 1:]
    qout = ~play[:-1, :-1] & ~play[:-1, 1:] & ~play[1:, :-1] & ~play[1:, 1:]
    res = {}
    for split in ("ad", "bc"):
        L1, L2 = triangle_graph_components(h, region, limit_deg, split)
        lin = set(np.unique(np.r_[L1[qin], L2[qin]]).tolist()) - {-1}
        lout = set(np.unique(np.r_[L1[qout], L2[qout]]).tolist()) - {-1}
        res[split] = {"groups_inside": len(lin), "groups_outside": len(lout), "shared": len(lin & lout)}
    res["ok"] = all(res[s]["shared"] == 0 for s in ("ad", "bc"))
    return res


# ---------------------------------------------------------------------------
# The stage
# ---------------------------------------------------------------------------

def write_readme(main_s, far_s, exits, path):
    """Stage 5's README, brought up to date with the walls, exits and far terrain."""
    from .stage5 import write_readme as base_readme
    e = dict(main_s["encoding"], lake_surface_value=main_s["encoding"]["height_zero_value"])
    base_readme(dict(main_s, encoding=e), path)
    text = path.read_text(encoding="utf-8").replace("--stage 5", "--stage 7")
    text = text.replace(
        "| `import_settings.json` | The values below, in machine-readable form |",
        "| `import_settings.json` | The values below, in machine-readable form |\n"
        "| `edge_exits.json` | The three road gaps through the edge walls, with a suggested marker point for each |\n"
        "| `far_terrain.png` / `.r16` | Low-detail land round the map, for distant scenery only (never walkable) |\n"
        "| `far_terrain_import_settings.json` | Import values for the far terrain |")
    fs = far_s
    rows = "\n".join(f"| {g['road']} | {g['edge']} ({g['edge_status']}) | {g['mouth_width_m']:.0f} m | "
                     f"X {g['marker']['unreal_x_cm']:.0f}, Y {g['marker']['unreal_y_cm']:.0f}, Z {g['marker']['unreal_z_cm']:.0f} |"
                     for g in exits)
    text = text.replace("## Coordinates", f"""## The map's edges

The playable area is closed by natural cliff walls a little inside the map's border, built in Stage 7. Everything beyond a wall is scenery: there is no walkable way to it. The only ways out are three road gaps, where the walkable land reaches the border:

| Road | Edge | Gap width | Suggested marker (Unreal cm) |
| --- | --- | --- | --- |
{rows}

The walkable ground in each gap runs right up to the landscape's edge, so something in Unreal has to meet the player there (the caravan stop and its travel prompt).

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

It is {fs['spacing_game_m']} m between vertices and reaches about {fs['reach_beyond_border_m']['min']:.0f}–{fs['reach_beyond_border_m']['max']:.0f} m beyond each border. Under the main map it is sunk {fs['sink_under_map_m']:.0f} m out of sight, except a {fs['seam_keep_m']:.0f} m strip just inside the border, where it sits {fs['seam_sink_m']} m below the real height so the seam doesn't show a gap. Give it no collision.

## Coordinates""")
    path.write_text(text, encoding="utf-8")


def run():
    import time
    from PIL import Image

    params = load_params()
    p3, p5, p7 = params["stage3"], params["stage5"], params["stage7"]
    seed = params["random_seed"]
    t0 = time.time()
    h0 = np.load(DATA / p3["carved_height_file"]).astype(np.float64)
    water = np.load(DATA / p3["mask_file"])
    places_list = load_places()
    places = {p["name"]: p for p in places_list}
    limit = p7["wall"]["walkable_limit_deg"]

    # 1. Arbel's north face.
    h1, arb = shape_arbel(h0, p7["arbel"], seed)
    print(f"Arbel face shaped: {int(arb['zone'].sum())} cells ({time.time() - t0:.0f} s)")

    # 2. The wall route and the walls.
    segs = find_route(h1, water, places_list, p7["route"])
    lines = wall_lines(h1, segs, p7, seed)
    protect = ndimage.binary_dilation(arb["zone"], iterations=3)
    g = h1.copy()
    protect_hits = 0
    for L in lines:
        g, _, hit, _, _ = apply_wall(g, L, p7["wall"], protect)
        protect_hits += hit
    play = playable_mask(lines, g.shape)
    print(f"Walls built ({time.time() - t0:.0f} s)")

    # 3. Export the main heightmap, keeping Stage 5's import values if they still fit.
    with open(RENDERS / "stage5_report.json", encoding="utf-8") as f:
        r5 = json.load(f)
    with open(OUTPUT / "import_settings.json", encoding="utf-8") as f:
        base = {k: v for k, v in json.load(f).items() if k != "encoding"}
    main_s, main_check = export_heightmap(g, "heightmap", base, p5, z_fixed=(r5["z_scale"], r5["location_z_cm"]))
    main_s["encoding"]["lake_surface_value"] = main_s["encoding"]["height_zero_value"]
    main_s["edges"] = "Closed by Stage 7 cliff walls; road gaps in edge_exits.json. Far scenery: far_terrain_import_settings.json."
    with open(OUTPUT / "import_settings.json", "w", encoding="utf-8") as f:
        json.dump(main_s, f, indent=2)
    gd = read_export("heightmap", main_s)                  # every check below reads the file back
    mask_back = np.asarray(Image.open(OUTPUT / "lake_mask.png")) == 255

    # 4. Checks on the exported heights.
    checks = {"export": main_check}
    checks["lake_mask_still_matches"] = bool(np.array_equal(mask_back, water))
    changed = np.abs(g - h0) > 1e-9
    checks["water_cells_changed"] = int((changed & water).sum())
    checks["arbel_cells_touched_by_walls"] = protect_hits
    pl = []
    for p in places_list:
        z = float(sample(gd, np.array([[p["game_x_m"], p["game_y_m"]]]))[0])
        inside = bool(play[int(round(p["game_y_m"])), int(round(p["game_x_m"]))])
        pl.append({"name": p["name"], "height_change_m": round(z - p["ground_height_m"], 4), "inside_walls": inside})
    checks["places"] = {"largest_height_change_m": max(abs(q["height_change_m"]) for q in pl),
                        "all_inside_walls": all(q["inside_walls"] for q in pl),
                        "list": pl}
    checks["playable_fraction"] = round(float(play.mean()), 4)
    checks["height_range_m"] = [round(float(gd.min()), 3), round(float(gd.max()), 3)]
    checks["wall_slopes"] = wall_slope_check(gd, lines, limit)
    checks["walkable_connectivity"] = connectivity_check(gd, play, limit)
    print(f"Connectivity checked ({time.time() - t0:.0f} s)")
    stats = arbel_stats(h0, gd, arb, tuple(p7["arbel"]["stage6_steepest_cell"]), p7["arbel"]["required_slope_deg"])
    stats["required_slope_deg"] = p7["arbel"]["required_slope_deg"]
    checks["arbel"] = stats

    # 5. Road gaps.
    exits = gap_exits(lines, p7["route"]["gaps"], gd, params["edges"], p7["exit_marker_inset_m"])
    with open(OUTPUT / "edge_exits.json", "w", encoding="utf-8") as f:
        json.dump({"units": "game metres (1 game m = 100 Unreal cm); Unreal X/Y/Z in cm with the main landscape at "
                            "location X 0, Y 0; heights are ground at that point (lake surface = 0)",
                   "mouth_from_m / mouth_to_m": "the gap's extent along its border, from the border's west or north end",
                   "exits": exits}, f, indent=2)

    # 6. Far terrain.
    far, fm = far_terrain(params, gd)
    pf = p7["far_terrain"]
    ny, nx = g.shape
    x0, y0 = fm["origin_game_m"]
    far_base = {
        "unreal_version": main_s["unreal_version"],
        "heightmap": "far_terrain.png (or far_terrain.r16: the same values)",
        "resolution": {"x": fm["size"][0], "y": fm["size"][1]},
        "section_size_quads": pf["section_quads"],
        "sections_per_component": "1 x 1",
        "number_of_components": dict(pf["components"]),
        "location_cm": {"x": x0 * 100, "y": y0 * 100, "z": 0.0},
        "rotation_deg": {"pitch": 0.0, "yaw": 0.0, "roll": 0.0},
        "scale": {"x": pf["spacing_game_m"] * 100, "y": pf["spacing_game_m"] * 100, "z": 0},
        "spacing_game_m": pf["spacing_game_m"],
        "reach_beyond_border_m": {"min": round(min(-x0, -y0, x0 + (fm["size"][0] - 1) * pf["spacing_game_m"] - (nx - 1),
                                                   y0 + (fm["size"][1] - 1) * pf["spacing_game_m"] - (ny - 1)), 1),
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
    checks["far_terrain"] = dict(far_check, size=list(fm["size"]), origin_game_m=[x0, y0],
                                 height_range_m=[round(float(fd.min()), 2), round(float(fd.max()), 2)])
    # Does the far terrain stay under the map's own ground? Checked at every
    # main vertex within the seam strip and under the whole map.
    bd = border_distance(gd.shape)
    fy, fx = (np.mgrid[0:ny, 0:nx] - np.array([y0, x0])[:, None, None]) / pf["spacing_game_m"]
    fz = ndimage.map_coordinates(fd, [fy.ravel(), fx.ravel()], order=1).reshape(gd.shape)
    above = fz - gd
    strip = bd < pf["seam_keep_m"]
    checks["far_terrain"]["far_minus_main_m"] = {
        "seam_strip_median": round(float(np.median(above[strip])), 2),
        "seam_strip_max": round(float(above[strip].max()), 3),
        "whole_map_max": round(float(above.max()), 3),
        "vertices_where_far_is_above_main": int((above > 0).sum())}
    write_readme(main_s, far_s, exits, OUTPUT / "README.md")
    print(f"Exported ({time.time() - t0:.0f} s)")

    # 7. Renders, all from the exported files.
    render_arbel_profile(h0, gd, arb, stats, RENDERS / "stage7_arbel_profile.png")
    render_edges_map(gd, water, play, lines, exits, arb, places, params["edges"], RENDERS / "stage7_edges.png")
    render_slope_map(gd, water, lines, exits, limit, RENDERS / "stage7_slope.png")
    views = render_views(gd, water, fd, fm, places, params)
    print(f"Rendered ({time.time() - t0:.0f} s)")

    walls = [{"from": L["seg"]["from"], "to": L["seg"]["to"], "length_m": len(L["xy"]),
              "nearest_edge_m": {str(k): int(v) for k, v in zip(*np.unique(L["edge"], return_counts=True))},
              "face_m": {"min": round(float(L["face"].min()), 1), "median": round(float(np.median(L["face"])), 1),
                         "max": round(float(L["face"].max()), 1)},
              "built_up_to_minimum_m": int(L["boosted"].sum())} for L in lines]
    report = {"walls": walls, "exits": [{k: g_[k] for k in ("name", "road", "edge", "mouth_width_m", "marker")} for g_ in exits],
              "checks": checks, "views": views}
    with open(RENDERS / "stage7_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    short = {k: v for k, v in checks.items() if k not in ("places",)}
    short["places"] = {k: v for k, v in checks["places"].items() if k != "list"}
    print(json.dumps({"walls": walls, "checks": short}, indent=2))
    ok = (checks["walkable_connectivity"]["ok"] and checks["places"]["all_inside_walls"]
          and checks["places"]["largest_height_change_m"] < 0.01 and checks["water_cells_changed"] == 0
          and all(w_["metres_not_steeper_than_limit"] == 0 for w_ in checks["wall_slopes"])
          and stats["along_face"]["steep_fraction_of_sheer_median"] >= p7["arbel"]["min_steep_fraction_median"]
          and stats["sheer_mean_slope_deg"] >= p7["arbel"]["required_slope_deg"]
          and checks["lake_mask_still_matches"]
          and checks["far_terrain"]["far_minus_main_m"]["whole_map_max"] < 0)
    if not ok:
        raise SystemExit("Stage 7 check failed: see renders/stage7_report.json")
