"""Stage 18: the ground under Capernaum.

layouts/capernaum.json says which finished model stands where: 80 buildings and
the lanes between them, plotted on the hillside as it was. This stage makes the
ground fit them, on the finished files of Stage 17.

1. Lanes: the planned lines are smoothed, kept off the walls and laid on even beds.
2. Floors: every building gets one level, close to the lane at its street door,
   moved up or down a little where that saves a deep cut or a high bank.
3. Ground: level under each building and a step beyond its walls. The five
   terraced homes have two levels. Between buildings the hillside stays.
   Uphill, earth lies right against the building, whose own wall holds it: the
   1 m grid cannot do that, so the last metres are a mesh, capernaum_earth.glb.
   Downhill, a dry stone wall holds the level ground up.
4. Clearing: field plots, walls, trees and old field lanes make way.
5. Checks: floors level, nothing standing in a street, and every way in the
   whole region walked again as in Stage 17.

Outputs: changes heightmap.png and .r16, roads.json, plots/* and the heights in
every file that places things on the ground; writes towns/capernaum.json and
towns/capernaum_earth.glb.
Checks: renders/stage18_report.json and renders/stage18_capernaum.png.
"""

import csv
import json
import math
import struct

import numpy as np
import rasterio.features as rio
import shapely
from matplotlib import pyplot as plt
from matplotlib.colors import LightSource
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree
from shapely.geometry import LineString, MultiPoint, Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import nearest_points, unary_union

from .common import OUTPUT, RENDERS, ROOT, load_params
from .stage12 import lines_of
from .stage13 import dense, read, sample, write
from .stage16 import WALL_M, lane_walls
from .stage17 import HILL_TOWNS, check, clear_walls, cm, heights, mend, push_off, shift, simple, strips
from .stage5 import decode, encode

TOWN = "capernaum"
SEAM_M = 3.2                                                           # how far the step between two house levels reaches past the lower rooms


def flat(q):
    return np.asarray(q["points_unreal_cm"], float)[:, :2] / 100


def raster(shapes, shape):
    shapes = [(g, 1) for g in shapes if not g.is_empty]
    if not shapes:
        return np.zeros(shape, bool)
    return rio.rasterize(shapes, out_shape=shape, transform=(1, 0, -0.5, 0, 1, -0.5)).astype(bool)


# --- The plan -----------------------------------------------------------------

def load_plan(cfg):
    """The plotted buildings and lanes, with the few small moves the ground asks for."""
    with open(ROOT / "layouts/capernaum.json", encoding="utf-8") as f:
        plan = json.load(f)
    out = []
    for b in plan["buildings"]:
        turn = math.radians(b["yaw_ue_deg"])
        x, y = cfg["moves"].get(b["code"], (0, 0))                      # along the building's own axes
        by = np.array([x * math.cos(turn) - y * math.sin(turn), x * math.sin(turn) + y * math.cos(turn)])
        face = math.radians(b["street_door_faces_compass_deg"])
        shape = Polygon(np.array(b["outline_game_m"]) + by).buffer(0)
        openings = [{**q, "at": np.array(q["at"]) + by} for q in b.get("openings", [])]
        b = {**b, "openings": [q for q in openings if q.get("level") != "upper"]}
        out.append({**b, "moved": by, "origin": np.array(b["origin_game_m"]) + by, "turn": turn, "shape": shape,
                    "door": np.array(b["street_door_game_m"]) + by, "out": np.array([math.sin(face), -math.cos(face)]),
                    "ground": shape.convex_hull if b["code"] in cfg["open_courts"] else shape})
        out[-1]["land"] = out[-1]["ground"]
        if "lower_level_game_m" in b:                                  # a terraced home: two levels, one behind the other
            low, up = Polygon(b["lower_level_game_m"]).buffer(0), Polygon(b["upper_level_game_m"]).buffer(0)
            out[-1].update(ground=low, shape=low, land=low.difference(up.buffer(0.3)))
            up = up.difference(low)
            up = max(getattr(up, "geoms", [up]), key=lambda g: g.area)
            out.append({**out[-1], "code": b["code"] + "-up", "over": b["code"], "ground": up, "shape": up, "land": up, "door": np.array(up.centroid.coords[0]),
                        "openings": [q for q in openings if q.get("level") == "upper"]})
    return out, plan["lanes"]


def local(b, x, y):
    """Game metres to the building's own axes, y pointing to its back as in its model."""
    dx, dy = x - b["origin"][0], y - b["origin"][1]
    c, s = math.cos(b["turn"]), math.sin(b["turn"])
    return dx * c + dy * s, dx * s - dy * c


def smooth_lane(points, width, houses, sigma):
    """A planned lane with its corners rounded, kept clear of the walls."""
    q = dense(np.column_stack([np.asarray(points, float), np.zeros(len(points))]))[:, :2]
    ends = q[[0, -1]].copy()
    for turn in range(6):
        if len(q) > 4:
            q = ndimage.gaussian_filter1d(q, sigma / (1 + turn), axis=0, mode="nearest")
        q[[0, -1]] = ends
        p = shapely.points(q)
        room = width / 2 + 0.25
        for i in np.flatnonzero(shapely.distance(houses, p) < room)[0:]:
            if min(i, len(q) - 1 - i) < 3:
                continue
            edge = np.array(nearest_points(houses.boundary, p[i])[0].coords[0])
            away = (q[i] - edge) * (-1 if houses.contains(p[i]) else 1)
            n = np.hypot(*away)
            if n > 1e-6:
                q[i] = edge + away / n * room
    return q


# --- Floors -------------------------------------------------------------------

def floor_level(h, b, ways, cfg):
    """(floor height, the point on the way it opens to, that way's height and half width)."""
    yy, xx = np.nonzero(raster([b["ground"]], h.shape))
    z = h[yy, xx]
    low, high = np.percentile(z, [3, 97])
    from_ = b["door"]
    if b["code"] in cfg["open_courts"]:
        near = min((g for g, w, _ in ways if w >= 3), key=lambda g: g.distance(b["ground"]))      # the court opens on the road
        from_ = np.array(nearest_points(b["ground"], near)[0].coords[0])
    if b["code"] in cfg["open_courts"]:
        ways = [q for q in ways if q[1] >= 3]
    best = min(ways, key=lambda w: w[0].distance(Point(from_)) - w[1])
    at = np.array(best[0].interpolate(best[0].project(Point(from_))).coords[0])
    k = np.hypot(*(best[2][:, :2] - at).T).argmin()
    lane_z, half = float(best[2][k, 2]), best[1]
    if b["code"] in cfg["set_floor_m"]:
        return cfg["set_floor_m"][b["code"]], from_, at, lane_z, half
    run_ = max(float(np.hypot(*(at - from_))) - half, 0.0)
    want = min(max(lane_z, high - cfg["easy_cut_m"]), max(lane_z, low + cfg["easy_fill_m"])) if high - cfg["easy_cut_m"] > lane_z else max(min(lane_z, low + cfg["easy_fill_m"]), high - cfg["easy_cut_m"], lane_z - 9)
    most = min(cfg["door_steps_m"], cfg["step_grade"] * run_)
    return float(np.clip(want, lane_z - most, lane_z + most)), from_, at, lane_z, half


def share_steps(buildings, cfg):
    """Neighbours that touch stand on one level when they nearly do already."""
    for i, a in enumerate(buildings):
        for b in buildings[:i]:
            if a["shape"].distance(b["shape"]) < 0.6 and 0 < abs(a["floor"] - b["floor"]) < cfg["share_within_m"]:
                a["floor"] = b["floor"] = (a["floor"] + b["floor"]) / 2


# --- Ground -------------------------------------------------------------------

def lay_ground(h, buildings, lanes, links, fixed, cfg):
    """Pads and beds first, then the hillside between them eased to meet both."""
    natural = h.copy()
    out = h.copy()
    set_, reach = np.zeros(h.shape, bool), cfg["reach_m"]
    upper, lower = np.full(h.shape, np.inf), np.full(h.shape, -np.inf)
    nearest = np.full(h.shape, np.inf)
    pad = np.zeros(h.shape, bool)
    yy, xx = np.mgrid[:h.shape[0], :h.shape[1]]

    steep = np.full(h.shape, cfg["bank_slope"])
    if cfg.get("bank_follows_hill"):                                   # on a steep hill a bank must be steeper still, or it never meets the land
        steep = steep + np.hypot(*np.gradient(ndimage.gaussian_filter(h, 3)))

    def window(g, room):
        x0, y0, x1, y1 = g.bounds
        return np.s_[max(int(y0 - room), 0):int(y1 + room) + 2, max(int(x0 - room), 0):int(x1 + room) + 2]

    for b in buildings:
        w = window(b["ground"], reach)
        x, y = xx[w], yy[w]
        d = shapely.distance(b["ground"], shapely.points(x, y))
        under = shapely.intersects(b["land"].buffer(0.15), shapely.box(x - 1, y - 1, x + 1, y + 1))   # every grid point that carries ground at its walls
        z = np.full(x.shape, b["floor"])
        kind = cfg["shore"].get(b["code"])
        if kind:                                                        # stands on the shore: its own model says how the land lies
            u, v = local(b, x, y)
            z = b["floor"] + (np.where(v > kind["level_from_y"], 0.0, np.maximum(kind["deepest"], (v - kind["level_from_y"]) * kind["slope"] - kind.get("step", 0))))
        if "lie" in b:                                                  # so does a model made for a shore or a slope
            z = b["floor"] + b["lie"](x, y)
        two = "lower_level_game_m" in b
        if "over" in b:                                                # no ledge of earth outside the wall, right above the lower yard
            lower_rooms = next(q["ground"] for q in buildings if q["code"] == b["over"])
            under &= (d == 0) | (shapely.distance(lower_rooms, shapely.points(x, y)) > SEAM_M - 1.2)
        mine = (under if two else under | (d <= cfg["pad_m"])) & (d < nearest[w])
        out[w] = np.where(mine, z, out[w])
        set_[w] |= mine
        pad[w] |= mine
        nearest[w] = np.where(mine, -1 if two and "over" not in b else d, nearest[w])      # nothing climbs into a lower room
        wall, bank = b.get("buried_to_m", cfg["house_wall_m"]), steep[w]
        give = wall + bank * np.maximum(d - cfg["pad_m"] - 1.4, 0)
        near = d < reach
        upper[w] = np.where(near, np.minimum(upper[w], z + give), upper[w])
        lower[w] = np.where(near, np.maximum(lower[w], z - give), lower[w])
    beds = np.full(h.shape, np.inf)
    for g, half in links + lanes:                                      # a lane wins over the doorsteps that meet it
        line = LineString(g[:, :2])
        w = window(line, reach)
        x, y = xx[w], yy[w]
        near_d, k = cKDTree(g[:, :2]).query(np.column_stack([x.ravel(), y.ravel()]), k=min(4, len(g)))
        near_d, k = near_d.reshape(*x.shape, -1), k.reshape(*x.shape, -1)
        c = 1 / (near_d + 0.05) ** 4
        z, d = (g[k, 2] * c).sum(-1) / c.sum(-1), near_d[..., 0]
        e = np.maximum(d - half, 0)
        mine = (e <= 0.5) & ~pad[w] & (d < beds[w])
        out[w] = np.where(mine, z, out[w])
        set_[w] |= mine
        beds[w] = np.where(mine, d, beds[w])
        give = cfg["lane_wall_m"] + steep[w] * np.maximum(e - 1.3, 0)
        near = e < reach
        upper[w] = np.where(near, np.minimum(upper[w], z + give), upper[w])
        lower[w] = np.where(near, np.maximum(lower[w], z - give), lower[w])
    free = ~set_
    eased = np.clip(natural, np.minimum(lower, upper), np.maximum(lower, upper))
    eased = np.where(lower > upper, (lower + upper) / 2, eased)
    out[free] = np.where(np.isfinite(eased), eased, natural)[free]
    out[fixed] = natural[fixed]
    return out, pad


def dip_pit(h, b, pit, depth):
    """The clay pit is lower than the yard, so the ground goes down under it."""
    c, s = math.cos(b["turn"]), math.sin(b["turn"])
    ring = [(b["origin"][0] + x * c + y * s, b["origin"][1] + x * s - y * c) for x, y in pit]
    x0, y0, x1, y1 = (int(v) for v in Polygon(ring).bounds)
    yy, xx = np.mgrid[y0 - 1:y1 + 3, x0 - 1:x1 + 3]
    inside = shapely.contains_xy(Polygon(ring).buffer(-0.35), xx, yy)
    h[yy[inside], xx[inside]] = b["floor"] - depth


# --- Walls --------------------------------------------------------------------

def downhill(before, buildings):
    """Which way the natural land falls at each building."""
    gy, gx = np.gradient(ndimage.gaussian_filter(before, 4))
    out = {}
    for b in buildings:
        cells = raster([b["ground"].buffer(3)], before.shape)
        v = -np.array([gx[cells].mean(), gy[cells].mean()])
        out[b["code"]] = v / max(np.hypot(*v), 1e-9)
    return out


def house_walls(h, buildings, ways, down, skip=("P1", "P8", "P7"), back_only=("P9",), open_plots=()):
    """Dry stone walls below the level ground, on the downhill side. Uphill the building's own wall holds the earth.

    `skip` gets none and `back_only` none toward the water. `open_plots` have no
    building wall, so they get a stone wall uphill too."""
    closed = unary_union([LineString(g[:, :2]).buffer(half + 0.3) for g, half in ways])
    every = unary_union([b["ground"].buffer(-0.1) for b in buildings])
    walls = []
    for b in buildings:
        if b["code"] in skip:
            continue
        ring = b["ground"].simplify(0.4).buffer(0.4)
        ring = LineString(ring.exterior.coords)
        n = int(ring.length / 0.5)
        p = np.array([ring.interpolate(i * ring.length / n).coords[0] for i in range(n + 1)])
        d = np.gradient(p, axis=0)
        d /= np.maximum(np.hypot(*d.T), 1e-9)[:, None]
        out = np.column_stack([d[:, 1], -d[:, 0]])
        if not b["ground"].distance(Point(p[0] + out[0])) > b["ground"].distance(Point(p[0])):
            out = -out
        reach = np.arange(0.2, 2.21, 0.1)                               # the wall stands where the ground makes its step
        side = np.array([sample(h, p + out * r) for r in reach])
        far = side[np.abs(side - b["floor"]).argmax(axis=0), np.arange(len(p))]
        at = (np.abs(side - b["floor"]) > np.abs(far - b["floor"]) / 2).argmax(axis=0)
        r = ndimage.gaussian_filter1d(ndimage.median_filter(reach[at], 7, mode="wrap"), 2, mode="wrap")
        p = p + out * r[:, None]
        beside = np.array([sample(h, p + out * r) for r in (0.7, 1.2)])
        low, high = beside.min(axis=0), beside.max(axis=0)
        open_ = ~shapely.contains_xy(closed, *p.T) & ~shapely.contains_xy(every, *p.T)
        if b["code"] in back_only:                                     # only at its back: the front is open to the water
            open_ &= local(b, *p.T)[1] > 5
        drop = b["floor"] - low
        want = (drop > 0.5) & ((out @ down[b["code"]] > 0.5) | (drop > 1.0))    # a small drop at the side is a bank of earth
        if "over" in b:                                                # beside the lower rooms the street-level model's own side walls do this
            lower = next(q for q in buildings if q["code"] == b["over"])["ground"]
            open_ &= shapely.distance(lower, shapely.points(p)) > SEAM_M
        for up, need in ((False, want), (True, high - b["floor"] > 0.7)):
            if up and b["code"] not in open_plots:
                continue
            need = ndimage.binary_closing(np.r_[False, need & open_, False], iterations=2)[1:-1] & open_
            marks = np.flatnonzero(np.diff(np.r_[False, need, False].astype(int)))
            for i, j in zip(marks[::2], marks[1::2]):
                if j - i < 3:
                    continue
                keep = np.unique(np.r_[np.arange(0, j - i, 3), j - i - 1])
                level = np.full(j - i, b["floor"])
                foot, top = (level, np.maximum(ndimage.median_filter(high[i:j], 5, mode="nearest"), b["floor"] + 0.4)) if up else (ndimage.median_filter(low[i:j], 5, mode="nearest"), level)
                walls.append({"lane": f"{'above' if up else 'below'} {b['code'].removesuffix('-up')}", "holds_up": "the bank above the plot" if up else "the ground of the building",
                              "tallest_m": round(float((top - foot).max()), 1), "points": p[i:j][keep], "bottom_z": foot[keep], "top_z": top[keep]})
    return walls


def earth_banks(h, buildings, ways, cfg):
    """Earth that lies against the uphill walls of each building and runs up to the land behind.

    One strip of mesh per stretch: rows from the wall face outward. It stays
    below windows, off doors and off the ways, and its outer edge dips into
    the land."""
    closed = unary_union([LineString(g[:, :2]).buffer(half + 0.35) for g, half in ways])
    shapely.prepare(closed)
    banks = []
    for b in buildings:
        if b["code"] in cfg["shore"] or b["code"] in cfg["no_earth"]:
            continue
        others = unary_union([q["ground"] for q in buildings if q is not b])
        ring = LineString(orient(b["ground"].simplify(0.1)).exterior.coords)     # anticlockwise, so that "out" points outward
        n = max(int(ring.length / 0.4), 8)
        p = np.array([ring.interpolate(i * ring.length / n).coords[0] for i in range(n)])
        d = np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0)
        d = ndimage.gaussian_filter1d(d, 1.2, axis=0, mode="wrap")
        d /= np.maximum(np.hypot(*d.T), 1e-9)[:, None]
        out = np.column_stack([d[:, 1], -d[:, 0]])
        steps = np.arange(0.2, cfg["earth_reach_m"] + 0.01, 0.1)
        shut = np.array([shapely.contains_xy(closed, *(p + out * r).T) | shapely.contains_xy(others, *(p + out * r).T) for r in steps])
        room = np.where(shut.any(axis=0), steps[shut.argmax(axis=0)] - 0.1, steps[-1])
        land = sample(h, p + out * room[:, None])
        cap = np.full(n, cfg["earth_at_wall_m"] if b["release"] not in cfg["no_window_list"] else cfg["earth_at_unlisted_m"])
        if "lower_level_game_m" in b and "over" not in b:
            cap[:] = cfg["earth_at_lower_level_m"]
        cap[:] = b.get("buried_to_m", cap[0])
        for q in b["openings"]:
            near = np.hypot(*(p - q["at"]).T) < q["half_width_m"] + (0.8 if q["bottom_m"] > 0.3 else 1.2)
            cap[near] = np.minimum(cap[near], q["bottom_m"] - 0.35 if q["bottom_m"] > 0.3 else 0)
        cap = np.where(room < 0.35, 0, np.maximum(cap, 0))
        if "over" not in b:
            cap[np.hypot(*(p - b["door"]).T) < 1.8] = 0
        up = np.clip(land - b["floor"] - 0.1 * room, 0, cap)
        up = np.minimum(ndimage.gaussian_filter1d(up, 2, mode="wrap"), cap)
        for _ in range(12):                                            # no step along the wall steeper than a bank
            up = np.minimum(up, np.minimum(np.roll(up, 1), np.roll(up, -1)) + 0.3)
        want = up > 0.1
        want |= np.roll(want, 1) | np.roll(want, -1)
        if not want.any():
            continue
        start = 0 if want.all() else int(np.flatnonzero(~want)[0])
        order = np.roll(np.arange(n), -start)
        marks = np.flatnonzero(np.diff(np.r_[False, want[order], False].astype(int)))
        for i, j in zip(marks[::2], marks[1::2]):
            k = order[i:j] if not want.all() else np.r_[order, order[0]]
            if len(k) < 4:
                continue
            rows = []
            top = b["floor"] + up[k]
            end = np.minimum(land[k], top + cfg["earth_slope"] * room[k])
            for t in np.linspace(0, 1, 6):
                r = t * room[k]
                rows.append(np.column_stack([p[k] + out[k] * np.where(t == 0, -0.12, r)[:, None], top + (end - top) * t]))
            last = p[k] + out[k] * (room[k] + 0.15)[:, None]
            rows.append(np.column_stack([last, np.minimum(end, sample(h, last)) - 0.2]))
            banks.append({"code": b["code"], "rows": np.array(rows), "up": up[k]})
    return banks


def write_earth(path, banks, off, origin, town="Capernaum", patches=()):
    """The banks as one glTF file: metres, x east, y up, z south, from the town's own origin."""
    blob, views, access, meshes, nodes = b"", [], [], [], []

    def put(a, kind, target, **more):
        nonlocal blob
        blob += b"\0" * (-len(blob) % 4)
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": a.nbytes, "target": target})
        blob += a.tobytes()
        access.append({"bufferView": len(views) - 1, "componentType": 5126 if a.dtype == np.float32 else 5125, "count": len(a), "type": kind, **more})
        return len(access) - 1

    patches = {q["code"]: (q["points"], q["faces"]) for q in patches}
    names = list(dict.fromkeys([q["code"] for q in banks] + list(patches)))
    for name in names:
        V, F, at = [], [], 0
        for q in (q for q in banks if q["code"] == name):
            m, n = q["rows"].shape[:2]
            v = q["rows"].reshape(-1, 3) + [*off, 0] - [*origin, 0]
            a = (np.arange(m - 1)[:, None] * n + np.arange(n - 1)).ravel()
            f = np.vstack([np.column_stack([a, a + 1, a + n]), np.column_stack([a + 1, a + n + 1, a + n])])
            v = v[:, [0, 2, 1]]
            side = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])[:, 1]
            f = np.where((side < 0)[:, None], f[:, ::-1], f)           # faces look up
            V.append(v)
            F.append(f + at)
            at += len(v)
        if name in patches:                                            # flat ground round an opening in the land
            v, f = patches[name]
            v = (np.asarray(v, float) + [*off, 0] - [*origin, 0])[:, [0, 2, 1]]
            side = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])[:, 1]
            V.append(v)
            F.append(np.where((side < 0)[:, None], f[:, ::-1], f) + at)
        V, F = np.vstack(V), np.vstack(F)
        face = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        N = np.zeros_like(V)
        for c in range(3):
            np.add.at(N, F[:, c], face)
        N /= np.maximum(np.linalg.norm(N, axis=1), 1e-9)[:, None]
        v32 = V.astype(np.float32)
        prim = {"attributes": {"POSITION": put(v32, "VEC3", 34962, min=v32.min(0).tolist(), max=v32.max(0).tolist()), "NORMAL": put(N.astype(np.float32), "VEC3", 34962),
                               "TEXCOORD_0": put(V[:, [0, 2]].astype(np.float32), "VEC2", 34962)}, "indices": put(F.astype(np.uint32).ravel(), "SCALAR", 34963), "material": 0}
        nodes.append({"mesh": len(meshes), "name": f"SM_{town}_Earth_{name}"})
        meshes.append({"name": f"SM_{town}_Earth_{name}", "primitives": [prim]})
    blob += b"\0" * (-len(blob) % 4)
    head = json.dumps({"asset": {"version": "2.0", "generator": "witness-terrain stage 18"}, "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}], "nodes": nodes, "meshes": meshes,
                       "materials": [{"name": "M_Landscape_Ground", "pbrMetallicRoughness": {"baseColorFactor": [0.42, 0.36, 0.24, 1], "metallicFactor": 0, "roughnessFactor": 1}}],
                       "buffers": [{"byteLength": len(blob)}], "bufferViews": views, "accessors": access}, separators=(",", ":")).encode()
    head += b" " * (-len(head) % 4)
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(head) + len(blob)) + struct.pack("<I4s", len(head), b"JSON") + head + struct.pack("<I4s", len(blob), b"BIN\0") + blob)
    return names


def check_earth(banks, buildings, h, ways):
    """Windows and doors stay free, and nothing of a bank stands in a street."""
    code, bad = {b["code"]: b for b in buildings}, []
    streets = unary_union([LineString(g[:, :2]).buffer(half) for g, half in ways])
    for q in banks:
        b, wall = code[q["code"]], q["rows"][0]
        for o in b["openings"]:
            near = np.hypot(*(wall[:, :2] - o["at"]).T) < o["half_width_m"] + 0.3
            if near.any() and wall[near, 2].max() > b["floor"] + max(o["bottom_m"] - 0.3, 0.06):
                bad.append([q["code"], "covers a " + o["kind"], [round(float(v)) for v in o["at"]]])
        v = q["rows"][:-1].reshape(-1, 3)
        over = shapely.contains_xy(streets, *v[:, :2].T) & (v[:, 2] > sample(h, v[:, :2]) + 0.1)
        if over.any():
            bad.append([q["code"], "stands in a street", [round(float(c)) for c in v[over][0, :2]]])
    return bad


def one_wall(street, houses, links):
    """Where a lane's wall and a building's wall hold the same step, the building's is enough. None crosses a doorstep."""
    near = unary_union([LineString(w["points"]).buffer(1.8) for w in houses] + [LineString(g[:, :2]).buffer(w + 0.4) for g, w, _ in links])
    out = []
    for w in street:
        p, (low, top) = np.asarray(w["points"]), (np.asarray(w["bottom_z"]), np.asarray(w["top_z"]))
        s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
        fine = np.unique(np.concatenate([s, np.arange(0, s[-1], 0.5)]))
        q = np.column_stack([np.interp(fine, s, p[:, 0]), np.interp(fine, s, p[:, 1])])
        marks = np.flatnonzero(np.diff(np.r_[False, ~shapely.contains_xy(near, *q.T), False].astype(int)))
        for i, j in zip(marks[::2], marks[1::2]):
            if fine[j - 1] - fine[i] < 2:
                continue
            keep = np.unique(np.r_[np.arange(i, j, 3), j - 1])
            b, t = np.interp(fine[keep], s, low), np.interp(fine[keep], s, top)
            out.append({**w, "tallest_m": round(float((t - b).max()), 1), "points": q[keep], "bottom_z": b, "top_z": t})
    return out


# --- Everything else gives way ------------------------------------------------

def clear_fields(files, before, taken, ways, half, ids, cfg17):
    """Plots, walls, trees and field works off the lots and lanes of the town."""
    count = {}
    files["walls"]["walls"], moved, opened = clear_walls(files["walls"]["walls"], ways, half, cfg17)
    kept = []
    for w in files["walls"]["walls"]:
        line = np.asarray(w["points_unreal_cm"], float) / 100
        g = LineString(line[:, :2])
        if not g.intersects(taken):
            kept.append(w)
            continue
        s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(line[:, :2], axis=0).T))])
        for p in lines_of(g.difference(taken)):
            if p.length < 2:
                continue
            q = np.asarray(p.coords)
            u = np.array([g.project(Point(v)) for v in q])
            new = {**w, "points_unreal_cm": cm(q, np.interp(u, s, line[:, 2]))}
            if "top_unreal_z_cm" in w:
                new["top_unreal_z_cm"] = [round(v) for v in np.interp(u, s, w["top_unreal_z_cm"])]
            kept.append(new)
    count["walls_cut"] = moved + opened
    files["walls"]["walls"] = kept

    lost = unary_union([taken] + list(strips(ways, half, 0.1)))
    shapely.prepare(lost)
    plots, trimmed = [], 0
    for p in files["plots"]["plots"]:
        ring = np.asarray(p["outline_unreal_cm"], float)[:, :2] / 100
        shape = Polygon(ring, [np.asarray(r, float)[:, :2] / 100 for r in p.get("holes_unreal_cm", [])]).buffer(0)
        if shape.intersection(lost).area < 0.5:
            plots.append(p)
            continue
        trimmed += 1
        left = shape.difference(lost).buffer(-0.5).buffer(0.5)
        left = max(getattr(left, "geoms", [left]), key=lambda g: g.area)
        if left.area < 40:
            continue
        left = shapely.simplify(left, 0.05)
        ring = np.asarray(left.exterior.coords)[:-1]
        p["outline_unreal_cm"] = cm(ring, sample(before, ring))
        p.pop("holes_unreal_cm", None)
        if left.interiors:
            p["holes_unreal_cm"] = [cm(np.asarray(r.coords)[:-1], sample(before, np.asarray(r.coords)[:-1])) for r in left.interiors]
        p["size_m2"] = round(left.area)
        gate = np.array(left.exterior.interpolate(left.exterior.project(Point(np.array(p["gate_unreal_cm"][:2]) / 100))).coords)
        p["gate_unreal_cm"] = cm(gate, sample(before, gate))[0]
        plots.append(p)
    count["plots_trimmed"], count["plots_gone"] = trimmed, len(files["plots"]["plots"]) - len(plots)
    files["plots"]["plots"] = plots
    ids[raster(list(getattr(lost, "geoms", [lost])), ids.shape)] = 0

    works = files["features"]["features"]
    files["features"]["features"] = [q for q in works if q["kind"] == "threshing_floor" or lost.distance(Point(np.array(q["at_unreal_cm"][:2]) / 100)) > 0.5]
    count["field_works_gone"] = len(works) - len(files["features"]["features"])
    return count, lost


def clear_old_lanes(entries, town_lanes, pads, houses):
    """Old field lanes step round a lot they only clip, and end where they meet a town lane."""
    new = unary_union([LineString(g[:, :2]).buffer(half) for g, half in town_lanes])
    keep, touched = [], []
    for q in entries:
        if len(q["points_unreal_cm"]) < 2:
            keep.append(q)
            continue
        line = LineString(flat(q))
        inside = line.intersection(pads).length
        shared = line.intersection(new.buffer(1.2)).length
        if inside < 0.05 and shared < 4:
            keep.append(q)
            continue
        if inside < 8 and shared < 4:
            touched.append((q["kind"], smooth_lane(flat(q), 2.0, houses.buffer(0.9), 2)))
            continue
        for p in lines_of(line.difference(unary_union([pads, new.buffer(1.2)]))):
            if p.length < 6:
                continue
            c = np.asarray(p.coords)
            for end in (0, -1):                                        # carry a cut end on to the lane it now meets
                link = shapely.shortest_line(Point(c[end]), unary_union([LineString(g[:, :2]) for g, _ in town_lanes]))
                if 0.05 < link.length < 5:
                    c = np.vstack([link.coords[-1], c]) if end == 0 else np.vstack([c, link.coords[-1]])
            touched.append((q["kind"], c))
    return keep, touched


# --- Run ----------------------------------------------------------------------

def run():
    params = load_params()
    cfg, cfg17 = params["stage18"], params["stage17"]
    imp = read("import_settings.json")
    scale, loc = imp["scale"]["z"], imp["location_cm"]["z"]
    whole = decode(np.asarray(Image.open(OUTPUT / "heightmap.png")), scale, loc).astype(float)
    lake = np.asarray(Image.open(OUTPUT / "lake_mask.png")) > 127
    water = np.asarray(Image.open(OUTPUT / "river_mask.png")) > 127
    files = {n: read(f"plots/{n}.json") for n in ("plots", "walls", "lanes", "features")}
    if files["lanes"].get("capernaum_laid"):
        raise SystemExit("Capernaum's ground is already shaped. Run Stages 12 to 17 first to start again")
    buildings, planned = load_plan(cfg)
    code = {b["code"]: b for b in buildings}
    houses = unary_union([b["ground"] for b in buildings if b["code"] not in cfg["ways_run_onto"]])

    # 1. The lane to the centurion's house stops at its door
    roads = read("roads.json")
    for r in roads["roads"]:
        if r["name"] == cfg["to_centurion"][0]:
            b = code[cfg["to_centurion"][1]]
            g = flat(r)
            stop = b["door"] + b["out"] * 1.2
            far = np.hypot(*(g - b["door"]).T) > 7
            g = np.vstack([g[:np.flatnonzero(far)[-1] + 1], b["door"] + b["out"] * 4, stop])
            line = smooth_lane(g, 1.0, b["ground"], 2)
            r["points_game_m"] = [[float(x), float(y), 0.0] for x, y in simple(line)]
            r["points_unreal_cm"] = [[x * 100, y * 100, 0.0] for x, y, _ in r["points_game_m"]]

    x0, y0, x1, y1 = cfg["box"]                                       # everything below works on this part of the map
    off = np.array([x0, y0])
    h = whole[y0:y1, x0:x1].copy()
    before = h.copy()
    near_box = shapely.box(x0 + 3, y0 + 3, x1 - 3, y1 - 3)

    def cropped(g):
        parts = lines_of(LineString(g).intersection(near_box))
        return [np.asarray(p.coords)[:, :2] - off for p in parts if p.length > 1]

    for b in buildings:
        b.update(origin=b["origin"] - off, door=b["door"] - off, **{k: shapely.transform(b[k], lambda q: q - off) for k in ("shape", "ground", "land")},
                 openings=[{**q, "at": q["at"] - off} for q in b["openings"]])
    houses = shapely.transform(houses, lambda q: q - off)
    kinds = params["stage8"]["kinds"]
    road_ways = [(g, r["width_m"], r["kind"], r["name"]) for r in roads["roads"] for g in cropped(flat(r))]

    lane_lines, lane_info = [], []
    for k in planned:
        g = np.array(k["points_game_m"], float)
        for c in cfg["ways_run_onto"]:                                  # a path to a building that moved goes with it
            b = code[c]
            if np.hypot(*b["moved"]) > 0 and b["shape"].distance(Point(g[-1] - off)) < 4:
                g[-1] += b["moved"]
        for b in buildings:                                             # a path leaves a door straight out, then turns
            for end in (0, -1):
                if b["code"] not in cfg["shore"] and np.hypot(*(g[end] - off - b["door"])) < 1:
                    step = b["door"] + b["out"] * next(r for r in np.arange(1.8, 6, 0.2) if b["ground"].distance(Point(b["door"] + b["out"] * r)) > 1.4) + off
                    if b["ground"].buffer(-0.6).contains(Point(b["door"])):      # the door is back under an awning: stop at its edge
                        g = np.vstack([step, g[1:]]) if end == 0 else np.vstack([g[:-1], step])
                    else:
                        g = np.vstack([g[:1], step, g[1:]]) if end == 0 else np.vstack([g[:-1], step, g[-1:]])
        lane_lines.append(smooth_lane(g - off, k["width_m"], houses, cfg["round_m"] * 2))
        lane_info.append((k["name"], k["width_m"]))
    pads = unary_union([b["ground"].buffer(cfg["pad_m"]) for b in buildings if b["code"] not in cfg["ways_run_onto"]])
    old_entries = files["lanes"]["lanes"]
    there = [i for i, q in enumerate(old_entries) if len(q["points_unreal_cm"]) > 1 and LineString(flat(q)).intersects(shapely.transform(pads, lambda q: q + off).buffer(3))]
    keep_old, touched = clear_old_lanes([{**old_entries[i], "points_unreal_cm": [[p[0] - 100 * x0, p[1] - 100 * y0, p[2]] for p in old_entries[i]["points_unreal_cm"]]} for i in there],
                                        [(np.column_stack([g, g[:, 0]]), w / 2) for g, (_, w) in zip(lane_lines, lane_info)], pads, houses)
    old_lines = [g for _, g in touched]

    # 2. Heights of the lanes, then of the floors
    every = lane_lines + old_lines
    pts = np.vstack([dense(np.column_stack([g, np.zeros(len(g))]))[:, :2] for g in every])
    fixed_z = np.full(len(pts), np.nan)
    road_lines = []
    for g, w, kind, name in road_ways:
        r = dense(np.column_stack([g, np.zeros(len(g))]))
        r[:, 2] = ndimage.gaussian_filter1d(sample(h, r[:, :2]), 2, mode="nearest") if name == cfg["to_centurion"][0] else sample(h, r[:, :2])
        road_lines.append((LineString(r[:, :2]), w / 2, r))
        d, k = cKDTree(r[:, :2]).query(pts, distance_upper_bound=w / 2 + 0.3)
        hit = np.isfinite(d)
        fixed_z[hit] = r[k[hit], 2]
    shaped = heights(every, h, fixed_z, {**cfg17, "deepest_m": cfg["lane_deepest_m"], "max_grade": cfg["lane_grade"]})
    town_ways = [(LineString(g[:, :2]), w / 2, g) for g, (_, w) in zip(shaped, lane_info)]

    links = []
    for b in buildings:
        if "over" in b:
            continue
        level, start, at, lane_z, half = floor_level(before, b, road_lines + town_ways, cfg)
        b.update(floor=level, start=start, at=at, lane_z=lane_z, half=half)
    share_steps([b for b in buildings if "over" not in b], cfg)
    for b in buildings:
        if "over" in b:
            under = code[b["over"]]
            b.update(floor=under["floor"] + b["upper_floor_above_lower_m"], start=under["start"], at=under["at"], half=under["half"], lane_z=under["lane_z"])
    for b in buildings:                                                # a path that ends at a door climbs evenly to its floor
        for g in shaped[:len(lane_lines)]:
            for end in (0, -1):
                if b["code"] not in cfg["shore"] and np.hypot(*(g[end, :2] - b["door"])) < 2.5:
                    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(g[:, :2], axis=0).T))])
                    s = s if end == 0 else s[-1] - s
                    give = cfg["lane_grade"] * np.maximum(s - 1.6, 0)
                    g[:, 2] = np.clip(g[:, 2], b["floor"] - give, b["floor"] + give)
    yard = code["P9"]                                                  # the path into the boatyard comes down to its level
    for g in shaped[:len(lane_lines)]:
        far = shapely.distance(yard["ground"], shapely.points(g[:, :2]))
        if far.min() < 0.1:
            give = cfg["lane_grade"] * np.maximum(far - 1.2, 0)
            g[:, 2] = np.clip(g[:, 2], yard["floor"] - give, yard["floor"] + give)
    for b in buildings:
        g = min([r for _, _, r in road_lines] + shaped[:len(lane_lines)], key=lambda g: np.hypot(*(g[:, :2] - b["at"]).T).min())
        b["lane_z"] = float(g[np.hypot(*(g[:, :2] - b["at"]).T).argmin(), 2])
    for b in buildings:
        far = np.hypot(*(b["at"] - b["start"]))
        if "over" in b or b["code"] in cfg["no_doorsteps"] or far - b["half"] < 0.3 or far > 14:
            continue
        s = np.linspace(0, 1, max(int(far / 0.25), 3))[:, None]
        edge = 1 - b["half"] / far
        t = np.clip((s[:, 0] * far - 0.3) / max(far * edge - 0.3, 0.2), 0, 1)
        links.append((np.column_stack([b["start"] + (b["at"] - b["start"]) * s, b["floor"] + (b["lane_z"] - b["floor"]) * t]), 0.8, b))

    # 3. Ground
    wet = lake[y0:y1, x0:x1]
    fixed = ndimage.binary_dilation(wet, iterations=1) | raster([LineString(g).buffer(w / 2) for g, w, _, n in road_ways if n != cfg["to_centurion"][0]], h.shape)
    lanes = [(g, w / 2) for g, (_, w) in zip(shaped, lane_info)] + [(g, 1.0) for g in shaped[len(lane_lines):]]
    lanes += [(r, half) for (line, half, r), (_, _, _, n) in zip(road_lines, road_ways) if n == cfg["to_centurion"][0]]
    h, pad = lay_ground(h, buildings, lanes, [(g, w) for g, w, _ in links], fixed, cfg)
    house_pads = raster([b["ground"].buffer(cfg["pad_m"]) for b in buildings if b["code"] not in ("P1", "P8")], h.shape)
    around = [(g, w, kinds[k]["max_grade"]) for g, w, k, _ in road_ways] + [(g[:, :2], w, 9) for g, (_, w) in zip(shaped, lane_info)] + [(g[:, :2], 2.0, 9) for g in shaped[len(lane_lines):]]
    turns = mend(h, around, wet | house_pads, house_pads.astype(float), cfg17)
    dip_pit(h, code["X2"], cfg["clay_pit"]["outline"], cfg["clay_pit"]["depth_m"])
    ease = np.minimum.reduce([np.arange(h.shape[1])[None, :].repeat(h.shape[0], 0), np.arange(h.shape[1])[::-1][None, :].repeat(h.shape[0], 0),
                              np.arange(h.shape[0])[:, None].repeat(h.shape[1], 1), np.arange(h.shape[0])[::-1][:, None].repeat(h.shape[1], 1)])
    h = np.where(ease < 3, before, h)

    old_whole = whole.copy()
    whole[y0:y1, x0:x1] = h
    values = encode(whole, scale, loc)
    values = np.where(np.abs(whole - old_whole) < 0.002, np.asarray(Image.open(OUTPUT / "heightmap.png")), values).astype(values.dtype)
    Image.fromarray(values).save(OUTPUT / "heightmap.png", optimize=True)
    values.astype("<u2").tofile(OUTPUT / "heightmap.r16")
    whole = decode(np.asarray(Image.open(OUTPUT / "heightmap.png")), scale, loc).astype(float)
    dh = whole - old_whole
    h = whole[y0:y1, x0:x1]

    # Walls and steps
    ways = [(g, half) for g, half in lanes] + [(g, w) for g, w, _ in links] + [(np.column_stack([g, np.zeros(len(g))]), w / 2) for g, w, _, _ in road_ways]
    walls = house_walls(h, buildings, ways, downhill(before, buildings))
    banks = earth_banks(h, buildings, ways, cfg)
    street_walls = lane_walls(h, [{"corners": np.asarray(b["ground"].exterior.coords), "kind": "public"} for b in buildings],
                        [{"name": n, "width_m": w, "points": g[:, :2]} for g, (n, w) in zip(shaped, lane_info)], [],
                        [{"points_game_m": np.column_stack([g, np.zeros(len(g))]), "width_m": w} for g, w, _, _ in road_ways])

    walls += one_wall(street_walls, walls, links)

    # 4. Clearing, in whole-map coordinates
    back = lambda g: np.column_stack([g[:, :2] + off, g[:, 2:]])  # noqa: E731
    taken = shapely.transform(unary_union([b["ground"].buffer(1.0) for b in buildings]), lambda q: q + off)
    new_ways = [back(dense(g)) for g, _ in lanes]
    ids = np.asarray(Image.open(OUTPUT / "plots/plots_mask.png")).copy()
    count, lost = clear_fields(files, old_whole, taken, new_ways, [w for _, w in lanes], ids, cfg17)
    Image.fromarray(ids).save(OUTPUT / "plots/plots_mask.png")
    farm = np.asarray(Image.open(OUTPUT / "farmland_mask.png")).copy()
    farm[raster(list(getattr(taken, "geoms", [taken])), farm.shape)] = 0
    Image.fromarray(farm).save(OUTPUT / "farmland_mask.png")
    with open(OUTPUT / "plots/trees.csv", encoding="utf-8") as f:
        trees = list(csv.DictReader(f))
    xy = np.array([[float(t["X"]), float(t["Y"])] for t in trees]) / 100
    pts = np.vstack([g[:, :2] for g in new_ways])
    room = np.concatenate([np.full(len(g), w) for g, (_, w) in zip(new_ways, lanes)])
    xy, hit = push_off(xy, cKDTree(pts), pts, room + cfg17["tree_gap_m"])
    stand = shapely.distance(taken, shapely.points(xy)) > 2
    count["trees_moved"], count["trees_gone"] = int((hit & stand).sum()), int((~stand).sum())
    for t, (x, y), z in zip(trees, xy, sample(whole, xy)):
        t["X"], t["Y"], t["Z"] = (round(x * 100), round(y * 100), round(float(z) * 100))
    trees = [t for t, s in zip(trees, stand) if s]
    with open(OUTPUT / "plots/trees.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(trees[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(trees)

    # 5. Write it all at the new heights
    for n in ("plots", "walls", "features"):
        files[n] = {k: v if k in ("units", "kinds") else shift(v, dh) for k, v in files[n].items()}
    for w in files["walls"]["walls"]:
        if "top_unreal_z_cm" in w:
            w["top_unreal_z_cm"] = [round(max(t + 100 * float(dh[round(p[1] / 100), round(p[0] / 100)]), p[2] + 20)) for t, p in zip(w["top_unreal_z_cm"], w["points_unreal_cm"])]
    kept = {i for i, q in zip(there, keep_old_flags(there, old_entries, keep_old, off))if q}
    fresh = [{"kind": k, "length_m": round(LineString(g[:, :2]).length, 1), "points_unreal_cm": cm(simple(back(g)), sample(whole, simple(back(g))))}
             for (k, _), g in zip(touched, shaped[len(lane_lines):])]
    files["lanes"]["lanes"] = [q for i, q in enumerate(old_entries) if i not in there or i in kept] + fresh
    files["lanes"] = {**files["lanes"], "lanes": [{**q, "points_unreal_cm": cm(flat(q), sample(whole, flat(q)))} for q in files["lanes"]["lanes"]], "capernaum_laid": True}
    for n, d in files.items():
        write(f"plots/{n}.json", d)
    for r in roads["roads"]:
        xy = np.asarray(r["points_game_m"])[:, :2]
        z = sample(whole, xy)
        r["points_game_m"] = [[round(float(x), 2), round(float(y), 2), round(float(v), 3)] for (x, y), v in zip(xy, z)]
        r["points_unreal_cm"] = [[round(float(x) * 100, 1), round(float(y) * 100, 1), round(float(v) * 100, 1)] for (x, y), v in zip(xy, z)]
        r["ground_m"] = [round(float(v), 3) for v in z]
    write("roads.json", roads, 1)
    d = read("roads.geojson")
    for q in d["features"]:
        if q["properties"].get("name") == cfg["to_centurion"][0]:
            r = next(r for r in roads["roads"] if r["name"] == cfg["to_centurion"][0])
            q["geometry"]["coordinates"] = [p[:len(q["geometry"]["coordinates"][0])] for p in r["points_game_m"]]
    write("roads.geojson", d)
    d = read("locations.json")
    for q in d["places"]:
        z = float(sample(whole, [q["game_x_m"], q["game_y_m"]])[0])
        q["ground_height_m"], q["unreal_z_cm"] = round(z, 3), round(z * 100, 1)
    write("locations.json", d, 2)
    write("farmland.json", shift(read("farmland.json"), dh))
    write("settings.json", shift(read("settings.json"), dh), 1)

    earth = write_earth(OUTPUT / f"towns/{TOWN}_earth.glb", banks, off, cfg["earth_origin_game_m"])
    town = town_file(whole, buildings, shaped, lane_info, links, walls, off, cfg)
    town["earth"] = {"file": f"{TOWN}_earth.glb", "location_unreal_cm": [100 * v for v in cfg["earth_origin_game_m"]] + [0], "meshes": [f"SM_Capernaum_Earth_{n}" for n in earth],
                     "note": "earth that lies against the uphill walls: use the landscape's own ground material and block the player with the mesh itself"}
    write(f"towns/{TOWN}.json", town, 1)
    add_to_readme(OUTPUT / "README.md")

    # 6. Checks
    report = {"buildings": sum("over" not in b for b in buildings), "earth_banks": len(earth), "earth_highest_at_a_wall_m": round(float(max(q["up"].max() for q in banks)), 2),
              "earth_in_the_way": check_earth(banks, buildings, h, ways), "stone_walls": len(walls), "stone_wall_m": round(sum(LineString(w["points"]).length for w in walls)), "steps_at_doors": sum(k["name"].endswith("door steps") for k in town["stairs"]), "mending_rounds": turns, **count,
              "ground_changed_m2": int((np.abs(dh) > 0.02).sum()), "most_cut_m": round(float(-dh.min()), 1), "most_filled_m": round(float(dh.max()), 1),
              "changed_lake": bool((np.abs(dh) > 0.001)[lake].any())}
    uneven, bare = [], []
    for b in buildings:
        if b["code"] in cfg["shore"]:
            continue
        cells = raster([b["ground"].buffer(0.3)], h.shape)
        if "over" in b:                                                # the step down lies hidden behind the lower rooms
            cells = raster([b["ground"].difference(code[b["over"]]["ground"].buffer(1.7))], h.shape)
        elif "lower_level_game_m" in b:
            cells = raster([b["land"]], h.shape)
        if b["code"] == "X2":
            cells &= ~raster([b["ground"].buffer(1)], h.shape) | (np.abs(h - b["floor"]) < 0.2)
        off_by = np.abs(h[cells] - b["floor"]).max()
        if off_by > 0.1:
            uneven.append([b["code"], round(float(off_by), 2)])
        ring = np.array(b["shape"].buffer(0.1).exterior.coords)
        if "over" in b:
            ring = ring[shapely.distance(code[b["over"]]["ground"], shapely.points(ring)) > SEAM_M]
        if "over" in b:                                                # the street-level model's side walls must reach the ground along the whole house
            side = np.array(unary_union([b["ground"], code[b["over"]]["ground"]]).buffer(0.1).exterior.segmentize(0.3).coords)
            under = float((code[b["over"]]["floor"] - sample(h, side)).max())
            if under > 0.14:
                bare.append([b["over"], round(under, 2)])
        gap = float((b["floor"] - sample(h, ring)).max())
        if gap > 0.14:                                                 # the models' walls start 14 cm under the ground
            bare.append([b["code"], round(gap, 2)])
    report["floors_not_level"], report["ground_too_low_at_a_wall"] = uneven, bare
    report["floors"] = {b["code"]: {"floor_m": round(b["floor"], 2), "above_the_lane_m": round(b["floor"] - b["lane_z"], 2),
                                    "deepest_cut_m": round(float((before[c := raster([b["ground"]], h.shape)] - b["floor"]).max()), 1), "highest_fill_m": round(float((b["floor"] - before[c]).max()), 1)} for b in buildings}
    report["walk"] = check(whole, lake | water, cfg17, params, HILL_TOWNS + (TOWN,))
    report["ok"] = report["walk"]["ok"] and not uneven and not bare and not report["earth_in_the_way"] and not report["changed_lake"]
    with open(RENDERS / "stage18_report.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=1)
    print(json.dumps({k: v for k, v in report.items() if k != "floors"}, indent=1))
    render(h, wet, buildings, town, road_ways, off, banks)
    if not report["ok"]:
        raise SystemExit("Stage 18 check failed: see renders/stage18_report.json")


def keep_old_flags(there, entries, kept, off):
    """Which of the old lanes near the town stayed exactly as they were."""
    same = {tuple(q["points_unreal_cm"][0][:2]) + tuple(q["points_unreal_cm"][-1][:2]) for q in kept}
    for i in there:
        a, b = entries[i]["points_unreal_cm"][0], entries[i]["points_unreal_cm"][-1]
        yield (a[0] - 100 * int(off[0]), a[1] - 100 * int(off[1]), b[0] - 100 * int(off[0]), b[1] - 100 * int(off[1])) in same


def town_file(whole, buildings, shaped, info, links, walls, off, cfg):
    out = []
    upper = {b["over"]: b for b in buildings if "over" in b}
    for b in buildings:
        if "over" in b:
            continue
        ring = np.asarray(b["shape"].simplify(0.15).exterior.coords)[:-1] + off
        o = b["origin"] + off
        out.append({"code": b["code"], "name": b["who"], "type": "camp" if b["code"] == "P7" else "shore" if b["code"] in cfg["shore"] else "house" if b["code"][0] in "HSWEU" and b["code"] not in ("W1b", "W6s") else "building", "model": b["model"],
                    "release": b["release"], "size_m": b["size_m"], "location_unreal_cm": [round(float(o[0]) * 100, 1), round(float(o[1]) * 100, 1), round(b["floor"] * 100, 1)],
                    "yaw_deg": b["yaw_ue_deg"], "street_door_unreal_cm": [round(float(v) * 100) for v in b["door"] + off] + [round(b["floor"] * 100)],
                    "ground_is_level": b["code"] not in cfg["shore"], "floors": [{"corners_unreal_cm": cm(ring, np.full(len(ring), b["floor"])), "floor_z_cm": round(b["floor"] * 100)}]})
        if b["code"] in upper:
            u = upper[b["code"]]
            ring = np.asarray(u["shape"].simplify(0.15).exterior.coords)[:-1] + off
            out[-1]["model_upper"], out[-1]["upper_location_unreal_cm"] = b["model_upper"], [*out[-1]["location_unreal_cm"][:2], round(u["floor"] * 100, 1)]
            out[-1]["floors"].append({"corners_unreal_cm": cm(ring, np.full(len(ring), u["floor"])), "floor_z_cm": round(u["floor"] * 100)})
    lanes, stairs = [], []
    for g, (n, w) in zip(shaped, info):
        q = simple(g[:, :2] + off)
        lanes.append({"name": n, "width_m": w, "points_unreal_cm": cm(q, sample(whole, q))})
    for g, w, b in links:
        far = np.hypot(*(g[-1, :2] - g[0, :2]))
        run_ = far - b["half"]
        q = np.array([g[0, :2], g[0, :2] + (g[-1, :2] - g[0, :2]) * max(run_, 0.4) / far]) + off
        up = b["floor"] - b["lane_z"]
        if abs(up) > 0.2:
            stairs.append({"name": f"{b['code']} door steps", "width_m": 2 * w, "rise_m": round(up, 2), "points_unreal_cm": cm(q, [b["floor"], b["lane_z"]])})
    return {"town": "Capernaum", "units": "Unreal centimetres unless a name says metres. X = east, Y = south, yaw 0 = +X, turning toward +Y",
            "corners": "the outline of the building, in order", "buildings": out, "lanes": lanes, "stairs": stairs, "lane_walls_thick_m": WALL_M,
            "lane_walls": [{"lane": w["lane"], "holds_up": w["holds_up"], "tallest_m": w["tallest_m"], "bottom_unreal_cm": cm(w["points"] + off, w["bottom_z"]), "top_unreal_cm": cm(w["points"] + off, w["top_z"])} for w in walls]}


README_ROW = "| `towns/capernaum.json` | Where every building of Capernaum stands: model, location, turn and floor height, with the lanes, doorsteps and stone walls |"
README_SECTION = """## Capernaum

`towns/capernaum.json` places all 80 buildings. Put every part of a `model` at `location_unreal_cm`, turned by `yaw_deg`; that is the model's own origin, and its Z is the floor. The heightmap is already level under each one, so shape nothing by hand. `release` names the download the model is in. Build stone steps along every line in `stairs`, from the street door to the lane. Five homes have two models: put `model_upper` at `upper_location_unreal_cm` with the same turn.

`towns/capernaum_earth.glb` is the earth that lies against the uphill walls, one mesh per building. The land has one point per metre and cannot reach a wall by itself. Import the file at the location under `earth` (metres become centimetres, X east, Y south), give it the landscape's ground material, and use the mesh itself for collision. The building's own wall holds this earth, so build no other wall there. `lane_walls` are dry stone walls that hold the ground between levels, each with a bottom line and a top line down its middle, `lane_walls_thick_m` thick. The quay, Zebedee's jetty and the boatyard stand on the shore, where the ground slopes under them as their models expect.
"""


def add_to_readme(path):
    text = path.read_text(encoding="utf-8")
    if README_ROW in text:
        return
    lines = text.split("\n")
    at = next(i for i, q in enumerate(lines) if q.startswith("| `towns/gamla.json`"))
    lines.insert(at + 1, README_ROW)
    text = "\n".join(lines)
    mark = "\n## Holes under the wells"
    text = text.replace(mark, "\n" + README_SECTION + mark) if mark in text else text.rstrip("\n") + "\n\n" + README_SECTION
    path.write_text(text, encoding="utf-8")


def render(h, wet, buildings, town, road_ways, off, banks):
    shade = LightSource(315, 40).hillshade(h, vert_exag=1.5)
    rgb = np.array([0.93, 0.89, 0.78]) * (0.4 + 0.6 * shade)[..., None]
    rgb[wet] = [0.62, 0.77, 0.87]
    fig, ax = plt.subplots(figsize=(22, 13), dpi=110)
    x0, y0 = off
    ax.imshow(rgb, extent=[x0 - 0.5, x0 + h.shape[1] - 0.5, y0 + h.shape[0] - 0.5, y0 - 0.5])
    ax.contour(np.arange(h.shape[1]) + x0, np.arange(h.shape[0]) + y0, h, levels=np.arange(0, 60, 1), colors="#7a6a3a", linewidths=0.35)
    for g, w, *_ in road_ways:
        ax.plot(*(g + off).T, color="#a67c52", lw=2.2)
    for k in town["lanes"]:
        ax.plot(*flat(k).T, color="#5b3a8c", lw=1.2)
    for k in town["stairs"]:
        ax.plot(*flat(k).T, color="#d81b60", lw=2.5)
    for w in town["lane_walls"]:
        ax.plot(*(np.array(w["bottom_unreal_cm"])[:, :2] / 100).T, color="#333333", lw=1.4)
    for q in banks:
        edge = np.vstack([q["rows"][0][:, :2], q["rows"][-1][::-1, :2]]) + off
        ax.fill(*edge.T, color="#8d9a4a", alpha=0.8, lw=0)
    for b in buildings:
        ring = np.asarray(b["shape"].exterior.coords) + off
        ax.fill(*ring.T, color="#d9985f", alpha=0.6, lw=0)
        c = b["shape"].centroid
        ax.text(c.x + x0, c.y + y0, f"{b['code']}\n{b['floor']:.1f}", fontsize=6, ha="center", va="center")
    ax.set(xlim=(930, 1470), ylim=(645, 335), title="Capernaum: floors (m above the lake), lanes, doorsteps (pink), walls (black) and earth against the buildings (green)", aspect="equal")
    fig.tight_layout()
    fig.savefig(RENDERS / "stage18_capernaum.png")
    plt.close(fig)
