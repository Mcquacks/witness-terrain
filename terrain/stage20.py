"""Stage 20: the ground and the paths for the buildings placed after the towns.

Each file in layouts/placed/ lists buildings for one part of the map: which
model stands where, the outline of its walls and where it opens. This stage
fits the land to them, on the finished files of Stages 18 and 19.

1. Small things (a bench, a trough, a heap of wood) step off any path or wall
   they would stand on, and get a level spot only where the land slopes.
2. Paths: every plot that no road or path reaches gets one. It takes the
   easiest way over the land, round buildings and walls, to the nearest path.
3. Ground: walled buildings stand level with the hill against their own back
   and side walls, as in Stage 18. Open plots (a market, a pen, a net yard)
   are levelled whole, with a stone wall where the hill rises or drops.
4. Clearing: field plots, walls, trees and old field lanes make way.
5. Checks: floors level, nothing that already stood has moved, and every way in
   the whole region walked again.

Outputs: changes heightmap.png and .r16, plots/* and the heights in every file
that places things on the ground; writes towns/<name>.json and
towns/<name>_earth.glb for each list.
Checks: renders/stage20_report.json and renders/stage20_<name>.png.
"""

import csv
import json
import math
import os

import numpy as np
import rasterio.features as rio
import shapely
from matplotlib import pyplot as plt
from matplotlib.colors import LightSource
from PIL import Image
from scipy import ndimage, sparse
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import nearest_points, unary_union

from .common import OUTPUT, RENDERS, ROOT, load_params
from .stage3 import shoreline
from .stage12 import lines_of
from .stage13 import dense, read, sample, write
from .stage16 import WALL_M, lane_walls
from .stage17 import HILL_TOWNS, check, cm, heights, mend, push_off, shift, simple, walk
from .stage18 import (check_earth, clear_fields, clear_old_lanes, downhill, earth_banks, flat, floor_level,
                      house_walls, keep_old_flags, lay_ground, one_wall, raster, share_steps, smooth_lane, write_earth)
from .stage5 import decode, encode

QUAY_TOP_M, QUAY_BED_M = 0.95, -0.6                # the quay pieces reach from 0.95 m above the lake to 0.65 m below it
BEFORE = HILL_TOWNS + ("capernaum",)
STEPS = [(a, b) for a in range(-2, 3) for b in range(-2, 3) if math.gcd(a, b) == 1]      # 16 directions


def load_layout(name):
    """The list of one area, with shapes to work with."""
    with open(ROOT / f"layouts/placed/{name}.json", encoding="utf-8") as f:
        d = json.load(f)
    with open(ROOT / "layouts/placed/models.json", encoding="utf-8") as f:
        models = json.load(f)
    upper = []
    for b in d["buildings"]:
        plot = Polygon(b["plot_game_m"]).buffer(0)
        b["plot"] = plot
        b["shape"] = Polygon(b["footprint_game_m"]).buffer(0)
        b["ground"] = b["land"] = b["shape"]
        b["wide"] = "level_game_m" in b                                # paved ground in front of its walls
        if b["wide"]:
            b["ground"] = b["land"] = Polygon(b["level_game_m"]).buffer(0).union(b["shape"])
        if "rock_game_m" in b:                                         # rooms in the rock: only the ground in front is levelled
            b["rock"] = Polygon(b["rock_game_m"]).buffer(0)
            out, at = np.array(b["gates"][0]["out"]), np.array(nearest_points(b["rock"], Point(b["way_in_game_m"]))[0].coords[0])
            side = np.array([-out[1], out[0]]) * 40
            front = Polygon([at - side - out * 0.3, at + side - out * 0.3, at + side + out * 40, at - side + out * 40])
            left = plot.intersection(front).difference(b["rock"].buffer(0.3))
            near = Point(b["way_in_game_m"])
            b["ground"] = b["land"] = min(getattr(left, "geoms", [left]), key=lambda g: g.distance(near) - g.area / 1000)
        b["origin"], b["door"] = np.array(b["origin_game_m"], float), np.array(b["way_in_game_m"], float)
        b["moved"] = np.zeros(2)
        b["release"] = b.get("release") or ""
        b["openings"] = [{"bottom_m": 0, "kind": "door", **q, "at": np.array(q["at"], float)} for q in b.get("openings", [])]
        b["more_ways_in"] = [{**q, "at": np.array(q["at"], float), "out": np.array(q["out"], float)} for q in b.get("more_ways_in", [])]
        b["gates"] = [(np.array(q["at"], float), np.array(q["out"], float)) for q in b.get("gates", [])]
        if b["gates"]:
            k = int(np.argmin([math.dist(q, b["door"]) for q, _ in b["gates"]]))
            b["door"], b["out"] = b["gates"][k]
        b["turn"] = math.radians(b["yaw_ue_deg"])
        model = models.get(b["model"].removesuffix("_m"), {})
        if b["model"].startswith("drain"):                             # runs down beside its street, so it leans as the street does
            b["leans"] = True
        if "lie" in model and b["kind"] in ("shore", "slope"):
            b["lie"], b["water"] = lie_of(b, model["lie"]), model["water"]
        b["holes"] = [to_game(b, q) for q in model.get("holes", [])] if "rock" not in b else []
        b["holes"] += [np.array(q, float) for q in b.get("holes_game_m", [])]
        if "lower_level_game_m" in b:                                  # a terraced home: two levels, one behind the other
            low, up = Polygon(b["lower_level_game_m"]).buffer(0), Polygon(b["upper_level_game_m"]).buffer(0)
            up = largest(up.difference(low))
            doors = b["openings"]
            b.update(ground=low, shape=low, land=low.difference(up.buffer(0.3)), openings=[q for q in doors if q.get("level") != "upper"])
            upper.append({**b, "code": b["code"] + "-up", "over": b["code"], "ground": up, "shape": up, "land": up, "plot": up, "door": np.array(up.centroid.coords[0]),
                          "moved": np.zeros(2), "gates": [], "more_ways_in": [], "openings": [{**q} for q in doors if q.get("level") == "upper"], "holes": []})
    d["buildings"] += upper
    return d


def to_game(b, q):
    """Points of the plan (x east, y north) in game metres."""
    q = np.asarray(q, float)
    x = b["plan_width_m"] - q[:, 0] if b["mirrored"] else q[:, 0]
    c, s = math.cos(b["turn"]), math.sin(b["turn"])
    return np.column_stack([b["origin"][0] + x * c + q[:, 1] * s, b["origin"][1] + x * s - q[:, 1] * c])


def lie_of(b, grid):
    """How the land lies round a model made for it, against its floor."""
    z = np.asarray(grid["z"])

    def lie(x, y):
        dx, dy = x - b["origin"][0], y - b["origin"][1]
        c, s = math.cos(b["turn"]), math.sin(b["turn"])
        u, v = dx * c + dy * s, dx * s - dy * c
        u = b["plan_width_m"] - u if b["mirrored"] else u
        return ndimage.map_coordinates(z, [(v - grid["y0"]) / grid["step"], (u - grid["x0"]) / grid["step"]], order=1, mode="nearest")
    return lie


# --- 1. Small things ----------------------------------------------------------

def step_aside(shape, taken, most, touching):
    """The nearest free spot. What it touches already only counts once it moves."""
    foot = shape.buffer(0.1)
    shapely.prepare(taken)
    if not taken.intersects(foot):
        return np.zeros(2)
    taken = unary_union([taken] + touching)
    shapely.prepare(taken)
    for r in np.arange(0.25, most + 0.01, 0.25):
        for a in np.arange(0, 2 * math.pi, math.pi / 8) if r else (0,):
            by = np.array([r * math.cos(a), r * math.sin(a)])
            if not taken.intersects(shapely.transform(foot, lambda q: q + by)):
                return by
    return None


def move(b, by):
    for k in ("plot", "shape", "ground", "land", "rock"):
        if k in b:
            b[k] = shapely.transform(b[k], lambda q: q + by)
    b["origin"], b["door"], b["moved"] = b["origin"] + by, b["door"] + by, b["moved"] + by
    b["gates"] = [(q + by, n) for q, n in b["gates"]]
    b["holes"] = [q + by for q in b["holes"]]
    for k in ("openings", "more_ways_in"):
        b[k] = [{**q, "at": q["at"] + by} for q in b[k]]


# --- 2. Paths -----------------------------------------------------------------

def easiest_way(h, goal, starts, blocked, dear, cfg, limit=None):
    """The way over the land that climbs least, from the best of `starts` to the nearest `goal` cell.

    With a `limit` it never goes where even a flight of steps would be too steep."""
    low = ndimage.gaussian_filter(h, 0.8)
    ny, nx = h.shape
    number = np.arange(ny * nx).reshape(ny, nx)
    src, dst, cost = [], [], []
    slope = np.hypot(*np.gradient(ndimage.gaussian_filter(h, 1)))
    for dy, dx in STEPS:
        a = np.s_[max(-dy, 0):ny - max(dy, 0), max(-dx, 0):nx - max(dx, 0)]
        b = np.s_[max(dy, 0):ny + min(dy, 0), max(dx, 0):nx + min(dx, 0)]
        far = math.hypot(dy, dx)
        climb = np.abs(h[b] - h[a]) / far
        free = ~(blocked[a] | blocked[b])
        if limit:
            free &= np.abs(low[b] - low[a]) / far <= limit
        if far > 1.5:                                                  # a long step does not jump a corner
            for t in (0.34, 0.66):
                my, mx = round(dy * t), round(dx * t)
                free &= ~blocked[a[0].start + my:a[0].stop + my, a[1].start + mx:a[1].stop + mx]
        c = far * dear[b] * (1 + (climb / cfg["easy_grade"]) ** 2 + 0.5 * slope[b] / cfg["easy_grade"])
        src.append(number[a][free])
        dst.append(number[b][free])
        cost.append(c[free])
    g = sparse.csr_matrix((np.concatenate(cost), (np.concatenate(src), np.concatenate(dst))), shape=(ny * nx,) * 2)
    ends = number[goal]
    if not len(ends):
        return None, None
    d, back, _ = dijkstra(g, indices=ends, return_predecessors=True, min_only=True)
    cells = [number[min(max(int(round(q[1])), 0), ny - 1), min(max(int(round(q[0])), 0), nx - 1)] for q in starts]
    k = int(np.argmin(d[cells]))
    if not np.isfinite(d[cells[k]]):
        return None, None
    line = [cells[k]]
    while back[line[-1]] >= 0:
        line.append(back[line[-1]])
    line = np.array(line)
    return k, np.column_stack([line % nx, line // nx]).astype(float)


def climbing_way(h, start, end, blocked, grade, cell=3):
    """A road that never climbs faster than `grade`: long legs and as few hairpins as the hill allows."""
    ny, nx = h.shape[0] // cell, h.shape[1] // cell
    low = ndimage.gaussian_filter(h, cell / 2)[cell // 2::cell, cell // 2::cell][:ny, :nx]
    shut = ndimage.maximum_filter(blocked, cell)[cell // 2::cell, cell // 2::cell][:ny, :nx]
    slope = np.hypot(*np.gradient(low, cell))
    turns = sorted(STEPS, key=lambda s: math.atan2(s[0], s[1]))
    n, many = ny * nx, len(turns)
    number = np.arange(n).reshape(ny, nx)
    src, dst, cost = [], [], []
    for k, (dy, dx) in enumerate(turns):
        a = np.s_[max(-dy, 0):ny - max(dy, 0), max(-dx, 0):nx - max(dx, 0)]
        b = np.s_[max(dy, 0):ny + min(dy, 0), max(dx, 0):nx + min(dx, 0)]
        far = cell * math.hypot(dy, dx)
        free = ~(shut[a] | shut[b]) & (np.abs(low[b] - low[a]) / far <= grade)
        for j in range(many):                                          # heading j before, k after
            turn = min((k - j) % many, (j - k) % many)
            if turn > 3:
                continue
            src.append(number[a][free] * many + j)
            dst.append(number[b][free] * many + k)
            cost.append(far * (1 + slope[b][free]) + 5.0 * turn ** 1.5)
    g = sparse.csr_matrix((np.concatenate(cost), (np.concatenate(src), np.concatenate(dst))), shape=(n * many,) * 2)
    at = lambda q: number[min(int(q[1] / cell), ny - 1), min(int(q[0] / cell), nx - 1)]  # noqa: E731
    first = at(start) * many + np.arange(many)
    d, back, _ = dijkstra(g, indices=first, return_predecessors=True, min_only=True)
    last = at(end) * many + np.arange(many)
    k = last[d[last].argmin()]
    if not np.isfinite(d[k]):
        return None
    line = [k]
    while back[line[-1]] >= 0:
        line.append(back[line[-1]])
    line = np.array(line[::-1]) // many
    q = np.column_stack([line % nx, line // nx]) * cell + cell // 2
    return np.vstack([start, q[1:-1], end]).astype(float)


def draw_paths(h, layout, ways, solid, floors, wet, off, cfg):
    """A path for every building that asks for one, joined to the nearest way."""
    standing_ = [b for b in layout["buildings"] if b["kind"] not in ("none", "gate")]
    base = raster([solid.buffer(cfg["path_room_m"])] + [b["rock"] for b in standing_ if "rock" in b] + [b["ground"].buffer(cfg["path_room_m"]) if b["kind"] != "small" else b["shape"].buffer(1.1) for b in standing_], h.shape) | ndimage.binary_dilation(wet, iterations=2)
    wide = raster([b["ground"].buffer(cfg["path_room_m"] + 1.2) for b in standing_ if b["kind"] not in ("small", "gate")], h.shape)
    none = np.zeros(h.shape, bool)
    bare = raster([solid] + [b["rock"] for b in standing_ if "rock" in b] + [b["ground"] for b in standing_ if b["kind"] != "small"], h.shape)
    tight = raster([solid.buffer(cfg["alley_room_m"])] + [b["rock"] for b in standing_ if "rock" in b] + [b["ground"].buffer(cfg["alley_room_m"]) for b in standing_], h.shape) | ndimage.binary_dilation(wet, iterations=2)
    dear = np.where(raster([unary_union(floors).buffer(3.2)] if floors else [], h.shape), 2.5, 1.0)       # not through the earth against a house
    out, lost, fine = [], [], []
    ways = list(ways)
    first = lambda p: not any(p["name"].startswith(n) for n in cfg["climbing_roads"])  # noqa: E731
    for p in sorted(layout["paths"], key=first):
        start = np.array(p["from"]) - off
        b = min((b for b in standing_ if b["gates"]), key=lambda b: np.hypot(*(np.array(b["way_in_game_m"]) - off - start)))
        lines = unary_union([LineString(g).buffer(w / 2) for g, w in ways])
        if any(p["name"].startswith(n) for n in cfg["climbing_roads"]):
            to = np.array(p["to"]) - off
            b = min((b for b in standing_ if b["gates"]), key=lambda b: min(np.hypot(*(b["door"] - q)) for q in (start, to)))
            foot = start if np.hypot(*(b["door"] - to)) < np.hypot(*(b["door"] - start)) else to
            near = min((LineString(q) for q, _ in ways), key=lambda q: q.distance(Point(foot)))
            foot = np.array(near.interpolate(near.project(Point(foot))).coords[0])
            top = b["door"] + b["out"] * 6
            clear = base & ~raster([Point(foot).buffer(7), Point(top).buffer(7)], h.shape)
            g = climbing_way(h, top, foot, clear, cfg["climbing_grade"])
            if g is None:
                lost.append(b["code"])
                continue
            meets = np.flatnonzero(shapely.distance(lines, shapely.points(g)) < 1.5)
            if len(meets) and meets[0] > 2:                            # from there on it is the street that is there
                near = min((LineString(q) for q, _ in ways), key=lambda q: q.distance(Point(g[meets[0]])))
                g = np.vstack([g[:meets[0]], near.interpolate(near.project(Point(g[meets[0]]))).coords[0]])
            g = smooth_lane(np.vstack([b["door"], g]), p["width_m"], unary_union([solid] + [q["ground"] for q in standing_ if q is not b]), 4)
            out.append((g, p["width_m"], p["name"], b["code"]))
            ways.append((g, p["width_m"]))
            continue
        near = [lines.distance(Point(q)) for q, _ in b["gates"]]
        if min(near) < 1.0:                                            # stands on a way already
            b["door"], b["out"] = b["gates"][int(np.argmin(near))]
            fine.append(b["code"])
            continue
        gate = unary_union([LineString([q - n * 0.5, q + n * 3.2]).buffer(1.0) for q, n in b["gates"]])
        blocked = base & ~(raster([gate], h.shape) & ~raster([solid.buffer(0.6)] + [q["ground"].buffer(0.6) for q in standing_ if q is not b], h.shape))
        tries = {}
        for i, more in enumerate((wide, none, None) if not any("floor_m" in b for b in standing_) else (none, None)):                                        # keeps well off the other buildings if it can
            if more is None:                                           # a narrow alley between two houses
                shut = tight & ~(raster([gate], h.shape) & ~bare)
            else:
                shut = blocked | (more & ~raster([gate.buffer(1)], h.shape))
            goal = raster([LineString(g).buffer(0.75) for g, _ in ways], h.shape) & ~shut
            tries[i] = (shut, goal)
            k, g = easiest_way(h, goal, [q + n for q, n in b["gates"]], shut, dear, cfg, cfg["steepest_steps"])
            if g is not None:
                break
        if g is None:                                                  # no gentle way at all
            for shut, goal in tries.values():
                k, g = easiest_way(h, goal, [q + n for q, n in b["gates"]], shut, dear, cfg)
                if g is not None:
                    break
        if g is None:
            lost.append(b["code"])
            continue
        b["door"], b["out"] = b["gates"][k]
        near = min((LineString(q) for q, _ in ways), key=lambda q: q.distance(Point(g[-1])))
        end = np.array(near.interpolate(near.project(Point(g[-1]))).coords[0])
        g = np.vstack([b["door"], b["door"] + b["out"] * 1.5, g[2:-1], end]) if len(g) > 3 else np.vstack([b["door"], end])
        g = smooth_lane(g, p["width_m"], unary_union([solid] + [q["ground"] for q in standing_ if q is not b]), cfg["round_m"])
        out.append((g, p["width_m"], f"{p['name']} path", b["code"]))
        ways.append((g, p["width_m"]))
    return out, lost


def steep_parts(g, h, width, limit, built):
    """Where a path still climbs too fast to walk: (from, to) indexes of stretches that need steps."""
    q, climb, _, _ = walk(h, np.column_stack([g[:, :2], np.zeros(len(g))]), width, built)
    bad = ndimage.binary_closing(np.r_[False, climb > limit, False], iterations=3)[1:-1]
    marks = np.flatnonzero(np.diff(np.r_[False, bad, False].astype(int)))
    return q, list(zip(marks[::2], marks[1::2]))


# --- Rooms in the rock --------------------------------------------------------

def into_the_hill(h, before, b, lanes):
    """The hill stays as it is over rooms cut in the rock. Where the land is lower than
    the top of the model's own rock, it opens and the rock itself shows."""
    x0, y0, x1, y1 = (int(v) for v in b["rock"].buffer(9).bounds)
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, h.shape[1] - 1), min(y1, h.shape[0] - 1)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    w = np.s_[y0:y1, x0:x1]
    face = np.array(nearest_points(b["rock"], Point(b["door"]))[0].coords[0])
    behind = (xx - face[0]) * b["out"][0] + (yy - face[1]) * b["out"][1] < 0.3
    points = shapely.points(xx, yy)
    apart = shapely.distance(b["ground"], points)
    in_rock = shapely.distance(b["rock"], points) < 0.05
    on_path = raster([LineString(g[:, :2]).buffer(half + 0.6) for g, half in lanes], h.shape)[w] if lanes else np.zeros(xx.shape, bool)
    h[w] = np.where(behind & (apart > 1.45) & ~on_path, before[w], h[w])
    h[w] = np.where(behind & (apart <= 1.45) & ~on_path, b["floor"], h[w])       # so the land does not rise in front of the rock face
    top = b["floor"] + b["rock_top_m"]
    low = np.minimum(np.minimum(h[w][:-1, :-1], h[w][1:, :-1]), np.minimum(h[w][:-1, 1:], h[w][1:, 1:])) < top
    inside = b["rock"].buffer(-0.15)
    open_ = unary_union([shapely.box(x0 + c, y0 + r, x0 + c + 1, y0 + r + 1) for r, c in zip(*np.nonzero(low))]).intersection(inside)
    b["holes"] = [np.asarray(g.exterior.coords)[:-1] for g in getattr(open_, "geoms", [open_]) if g.geom_type == "Polygon" and g.area > 0.2]


# --- Openings in the land -----------------------------------------------------

def clear_inside(h, b, home=False):
    """Two terraces closer than the grid can step: where the land comes up through a floor, it opens."""
    if "rock" in b or "lie" in b or (b["holes"] and "floor_m" not in b) or not (b["kind"] == "walled" or "floor_m" in b):
        return
    x0, y0, x1, y1 = (int(v) for v in b["shape"].bounds)
    z = h[y0:y1 + 2, x0:x1 + 2]
    high = np.maximum(np.maximum(z[:-1, :-1], z[1:, :-1]), np.maximum(z[:-1, 1:], z[1:, 1:])) > b["floor"] + 0.12
    over = unary_union([shapely.box(x0 + c, y0 + r, x0 + c + 1, y0 + r + 1) for r, c in zip(*np.nonzero(high))]).intersection(b["shape"].buffer(-0.2))
    mine = [np.asarray(g.exterior.coords)[:-1] for g in getattr(over, "geoms", [over]) if g.geom_type == "Polygon" and g.area > 0.05]
    if home and mine:                                                  # only where it would show inside the walls, which are half a metre thick
        room = largest(b["shape"].buffer(-0.5))
        x, y = np.arange(x0, x1 + 1, 0.25), np.arange(y0, y1 + 1, 0.25)
        q = np.column_stack([v.ravel() for v in np.meshgrid(x, y)])
        q = q[shapely.contains_xy(room, *q.T)]
        mine = mine if (sample(h, q) > b["floor"] + 0.06).any() else []
    b["holes"] = b["holes"] + mine
    b["opened"] = unary_union([Polygon(q).buffer(0) for q in b["holes"]]) if mine else None


def open_land(h, buildings, cfg):
    """Grid points to hide under wells and pools, and the ground that closes the ring round each opening.

    The land opens by whole squares. Every square an opening touches is hidden,
    and a patch of ground with the true outline cut out of it goes in instead."""
    mask, patches, filled = np.zeros(h.shape, bool), [], set()
    for b in buildings:
        if not b["holes"]:
            continue
        cut = unary_union([Polygon(q).buffer(0) for q in b["holes"]])
        beside = [Polygon(q).buffer(0) for o in buildings if o is not b for q in o["holes"]]
        x0, y0, x1, y1 = (int(math.floor(v)) for v in cut.bounds)
        squares = [(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1) if shapely.box(x, y, x + 1, y + 1).intersects(cut)]
        cut_all = unary_union([cut] + beside)
        points = {(x + i, y + j) for x, y in squares for i in (0, 1) for j in (0, 1)}
        for x, y in points:
            mask[y, x] = True
        around = {(x - i, y - j) for x, y in points for i in (0, 1) for j in (0, 1)} - filled      # a square between two openings is filled once
        filled |= around
        V, F = [], []
        for x, y in sorted(around):                                    # every square that a hidden point touches
            left = shapely.box(x, y, x + 1, y + 1).difference(cut_all)
            for t in shapely.constrained_delaunay_triangles(left).geoms if not left.is_empty else ():
                q = np.asarray(t.exterior.coords)[:3]
                F.append([len(V), len(V) + 1, len(V) + 2])
                V += [(*c, z) for c, z in zip(q, sample(h, q))]
        patches.append({"code": b["code"], "points": np.array(V), "faces": np.array(F), "squares": squares, "hidden": sorted(points), "opening": cut})
    return mask, patches


# --- 3 to 5. One list ---------------------------------------------------------

def make_room(name, layout, town, laid_again):
    """Buildings of an earlier town that now have a finished model move to the new list, with their floor height."""
    d = read(f"towns/{town}.json")
    mine = {b["stands_for"]: b for b in layout["buildings"] if "stands_for" in b}
    for q in d["buildings"]:
        if q["code"] in mine and q.get("floors"):
            mine[q["code"]]["floor_m"] = q["floors"][0]["floor_z_cm"] / 100
    d["buildings"] = [q for q in d["buildings"] if q["code"] not in mine]
    for kind in ("lanes", "stairs"):                                   # ways laid again to make room for a bigger building
        d[kind] = [k for k in d[kind] if k["name"] not in laid_again]
    layout["streets"] = layout["streets"] + [{"name": k, **w} for k, w in laid_again.items()]
    here = unary_union([b["ground"].buffer(0.5) for b in mine.values()])
    kept, gone = [], 0
    for w in d["lane_walls"]:
        line = np.array(w["bottom_unreal_cm"], float) / 100
        top = np.array(w["top_unreal_cm"], float)[:, 2] / 100
        g = LineString(line[:, :2])
        if not g.intersects(here):
            kept.append(w)
            continue
        gone += 1
        s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(line[:, :2], axis=0).T))])
        for part in lines_of(g.difference(here)):
            if part.length > 1.5:
                q = np.asarray(part.coords)[:, :2]
                u = [g.project(Point(v)) for v in q]
                kept.append({**w, "bottom_unreal_cm": cm(q, np.interp(u, s, line[:, 2])), "top_unreal_cm": cm(q, np.interp(u, s, top))})
    d["lane_walls"] = kept
    d["more_buildings"] = f"towns/{name}.json"
    write(f"towns/{town}.json", d, 1)
    return gone


def quay_side(buildings, start, whole, lake, trees):
    """The town quay stands solid on the shore with open water along its front.

    The old shoreline wanders in front of and behind the quay. In front, land is
    taken down to the lake bed at the quay's foot; under the paving, land is made
    up to just below it, so that no pit shows where two pieces meet at an angle.
    """
    quays = [b for b in buildings if b["model"].startswith("quay")]
    if not quays:
        return np.zeros(whole.shape, bool)
    for b in quays:
        b["origin"], b["turn"] = np.array(b["origin_game_m"], float), math.radians(b["yaw_ue_deg"])
    piece = lambda b, near, far, more=0: Polygon(to_game(b, [[-more, near], [b["plan_width_m"] + more, near], [b["plan_width_m"] + more, far], [-more, far]]))  # noqa: E731
    join = lambda g: unary_union(g).buffer(3, join_style="mitre").buffer(-3, join_style="mitre")  # noqa: E731
    paving = join([piece(b, 0, 8) for b in quays])
    water = join([piece(b, -25, 0.5) for b in quays]).difference(paving)
    top = QUAY_TOP_M
    x0, y0, x1, y1 = (int(v) for v in unary_union([paving, water]).buffer(8).bounds)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    old, new = start[y0:y1, x0:x1], whole[y0:y1, x0:x1].copy()
    at = shapely.points(xx, yy)
    off = shapely.distance(water, at)
    in_paving, edge = shapely.distance(paving, at) < 1e-6, shapely.distance(water, at)
    beside = ~in_paving & (off < 6)
    behind = shapely.distance(join([piece(b, 8, 20, 1) for b in quays]), at) < 0.5
    pit = (new < 0.5) & (new < old) & (shapely.distance(paving, at) < 6)      # left by laying the pieces one by one
    new = np.where((off < 1e-6) | pit, old, new)
    new = np.where(in_paving, np.where(edge >= 1.2, top - 0.25, QUAY_BED_M), new)
    cut = np.minimum(new, QUAY_BED_M + 0.6 * off)
    new = np.where(beside & ~behind, cut, new)
    foot = ~in_paving & (shapely.distance(paving, at) < 1.5) & (off < 1e-6)
    new = np.where(foot, QUAY_BED_M, new)
    changed = np.zeros(whole.shape, bool)
    changed[y0:y1, x0:x1] = in_paving | (np.abs(new - whole[y0:y1, x0:x1]) > 1e-6)
    whole[y0:y1, x0:x1] = new
    lake[changed] = whole[changed] < 0
    gone = [t for t in trees if changed[min(round(float(t["Y"]) / 100), whole.shape[0] - 1), min(round(float(t["X"]) / 100), whole.shape[1] - 1)]]
    trees[:] = [t for t in trees if t not in gone]
    print("quay side:", int(changed.sum()), "m2 shaped,", len(gone), "trees gone")
    return changed


def new_shoreline(lake, p3):
    line = read("shoreline.geojson")
    _, simple, _ = shoreline(lake, p3)
    f = line["features"][0]
    f["geometry"]["coordinates"] = np.round(simple, 2).tolist()
    f["properties"]["points"] = len(simple) - 1
    write("shoreline.geojson", line)


def room_of(b):
    return b["ground"] if b.get("wide") else b["shape"]


def largest(g):
    return max(getattr(g, "geoms", [g]), key=lambda q: q.area)


def here_back(g, off):
    return shapely.transform(g, lambda q: q + off)


def end_at_walls(town, built):
    d = read(f"towns/{town}.json")
    for kind in ("lanes", "stairs"):
        out = []
        for k in d[kind]:
            line = np.array(k["points_unreal_cm"], float) / 100
            g = LineString(line[:, :2])
            if g.length < 0.1 or not g.intersects(built):
                out.append(k)
                continue
            s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(line[:, :2], axis=0).T))])
            for part in lines_of(g.difference(built)):
                if part.length > 1.2:
                    q = np.asarray(part.coords)[:, :2]
                    z = np.interp([g.project(Point(v)) for v in q], s, line[:, 2])
                    out.append({**k, "points_unreal_cm": cm(q, z), **({"rise_m": round(float(np.ptp(z)), 2)} if "rise_m" in k else {})})
        d[kind] = out
    write(f"towns/{town}.json", d, 1)


def standing(names):
    """What earlier stages built, in game metres: level floors, stone walls, lanes and steps."""
    floors, walls, lanes = [], [], []
    for n in names:
        d = read(f"towns/{n}.json")
        floors += [Polygon(np.array(f["corners_unreal_cm"])[:, :2] / 100).buffer(0) for b in d["buildings"] if b["type"] not in ("open square", "small") for f in b.get("floors", [])]
        walls += [LineString(np.array(w["bottom_unreal_cm"])[:, :2] / 100) for w in d["lane_walls"]]
        lanes += [(flat(k), k["width_m"], f"{d['town']}: {k['name']}") for k in d["lanes"] + d["stairs"] if LineString(flat(k)).length > 0.1]
    return floors, walls, lanes


def crop(g, box, off):
    return [np.asarray(p.coords)[:, :2] - off for p in lines_of(LineString(g).intersection(box)) if p.length > 1]


def streets_of(layout, off):
    return [(np.array(k["points_game_m"], float) - off, k["width_m"], k["name"]) for k in layout["streets"]]


LINE = {"plots": "outline_unreal_cm", "walls": "points_unreal_cm", "lanes": "points_unreal_cm", "features": "at_unreal_cm"}


def reach_of(entry, key):
    """The box round one entry of a field file, kept with it: only what is near a building needs a closer look."""
    if "_box" not in entry:
        q = np.atleast_2d(np.asarray(entry[key], float))[:, :2] / 100
        entry["_box"] = (*q.min(0), *q.max(0)) if q.size else (-1, -1, -1, -1)
    return entry["_box"]


def nearby(entries, key, box):
    """(entries that touch the box, the others)."""
    near, rest = [], []
    for q in entries:
        x0, y0, x1, y1 = reach_of(q, key)
        (near if x0 <= box[2] and x1 >= box[0] and y0 <= box[3] and y1 >= box[1] else rest).append(q)
    return near, rest


def title_of(name):
    return "".join(w.capitalize() for w in name.split("_"))


def split(layout, room):
    """A list spread over the whole map, as the groups that stand near each other."""
    path_of = {}
    for p in layout["paths"]:
        k = min((b for b in layout["buildings"] if b["gates"]), key=lambda b: math.dist(b["way_in_game_m"], p["from"]))["code"]
        path_of.setdefault(k, []).append(p)
    round_ = [unary_union([b["plot"]] + [LineString([p["from"], p["to"]]) for p in path_of.get(b["code"], [])]).buffer(room) for b in layout["buildings"]]
    groups = unary_union(round_)
    for g in getattr(groups, "geoms", [groups]):
        inside = [b for b, r in zip(layout["buildings"], round_) if g.intersects(r.centroid)]
        yield {**layout, "buildings": inside, "streets": [k for k in layout["streets"] if g.intersects(LineString(k["points_game_m"]))], "paths": [p for b in inside for p in path_of.get(b["code"], [])]}


def shape_area(name, layout, whole, lake, water, all_files, ids, farm, trees, mask, holes, names, params, draw):
    """Fit the land to one list. Changes `whole` and the field files, returns the town file and a report."""
    cfg, cfg17 = params["stage20"], params["stage17"]
    cfg = {**cfg, "set_floor_m": {b["code"]: b["floor_m"] for b in layout["buildings"] if "floor_m" in b} | cfg["set_floor_m"].get(name, {})}
    c18 = {**params["stage18"], **cfg["ground"]}
    title = title_of(name)
    buildings = [b for b in layout["buildings"] if b["kind"] != "none"]
    floors, town_walls, town_lanes = standing(names)
    all_of_it = unary_union([b["plot"] for b in buildings])
    x0, y0, x1, y1 = (int(v) for v in unary_union([all_of_it] + [LineString([p["from"], p["to"]]) for p in layout["paths"]]).buffer(cfg["margin_m"]).bounds)
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, whole.shape[1]), min(y1, whole.shape[0])
    files, others_ = {}, {}
    for n, key in LINE.items():
        near, others_[n] = nearby(all_files[n][n], key, (x0 - 5, y0 - 5, x1 + 5, y1 + 5))
        files[n] = {n: near}
    off, box = np.array([x0, y0]), shapely.box(x0 + 3, y0 + 3, x1 - 3, y1 - 3)
    here = lambda g: shapely.transform(g, lambda q: q - off)  # noqa: E731
    h = whole[y0:y1, x0:x1].copy()
    for q in cfg["slivers"].get(name, []):                             # thin leftovers of hillside between two cuts come away
        cells = raster([shapely.transform(Polygon(q["outline_game_m"]), lambda p: p - off)], h.shape)
        h[cells] = np.minimum(h[cells], q["to_m"])
    before, wet = h.copy(), (lake | water)[y0:y1, x0:x1]
    for b in layout["buildings"]:
        move(b, -off)
        b["moved"][:] = 0
        for q in b["openings"]:
            q["at"] = q["at"] - off
    floors, town_walls = [here(g) for g in floors if g.intersects(box)], [here(g) for g in town_walls if g.intersects(box)]
    roads = [(g, r["width_m"], r["name"], r["kind"]) for r in read("roads.json")["roads"] for g in crop(flat(r), box, off)]
    old_town = [(g, w, n) for l, w, n in town_lanes for g in crop(l, box, off)]
    entries = files["lanes"]["lanes"]
    field_lanes = [(g, 2.0) for q in entries if len(q["points_unreal_cm"]) > 1 for g in crop(flat(q), box, off)]

    # 1. What stands too near something steps aside
    hard = lambda room: unary_union([g.buffer(room) for g in floors] + [g.buffer(WALL_M / 2 + min(room, 1.2) - 0.05) for g in town_walls])  # noqa: E731
    main_ways = unary_union([LineString(g).buffer(w / 2 + 0.1) for g, w, *_ in roads + old_town] + [LineString(g).buffer(w / 2 + 0.1) for g, w, _ in streets_of(layout, off)])
    streets = unary_union([main_ways] + [LineString(g).buffer(w / 2) for g, w in field_lanes])
    gates = [b for b in buildings if b["code"] in cfg["across_a_road"].get(name, [])]
    small = [b for b in buildings if b["kind"] == "small"]
    field_gates = [b for b in buildings if b["kind"] == "gate"]
    big = [b for b in buildings if b["kind"] not in ("small", "gate")]
    in_lake = [b for b in big if b["kind"] == "shore" and wet[cells := raster([b["ground"]], h.shape)].mean() > 0.6]
    big = [b for b in big if all(b is not q for q in in_lake)]
    no_room, still_near = [], []
    rooms = [r for r in (3.4, 2.4, 1.5, 0.4)]
    banks_of_lake = unary_union([Polygon(q["coordinates"][0]).buffer(0) for q, v in rio.shapes(wet.astype(np.uint8), transform=(1, 0, -0.5, 0, 1, -0.5)) if v]).buffer(1.6)
    around_all = {r: hard(r) for r in rooms} | {0.0: unary_union([g.buffer(-0.2) for g in floors])}
    # Big ones first. A row of shops steps aside as one.
    rows = [[b for b in big if b["code"] in codes] for codes in cfg["rows"].get(name, [])]
    in_row = [id(b) for r in rows for b in r]
    upstairs = {b["over"]: b for b in big if "over" in b}
    singles = [[b] + [upstairs[c] for c in [b["code"]] if c in upstairs] for b in (sorted(big, key=lambda b: -b["shape"].area) if any("floor_m" in b for b in big) else big) + small if id(b) not in in_row and "over" not in b]
    done = []
    for group in rows + singles:
        b = group[0]
        shape = unary_union([room_of(q) for q in group])
        if b["code"] in cfg["shift_m"].get(name, {}):
            for q in group:
                move(q, np.array(cfg["shift_m"][name][b["code"]], float))
                done.append(q)
            continue
        if b["kind"] in ("shore", "slope") or b["code"] in cfg["stay_put"].get(name, []):
            continue
        near = big if b["kind"] == "small" else done
        touches = lambda q: b["kind"] != "small" and room_of(q).distance(shape) <= 0.6 and room_of(q).intersection(shape).buffer(-0.3).is_empty  # noqa: E731
        others = [room_of(q).buffer(0.3) for q in near if not touches(q)]
        touching = [room_of(q).buffer(-0.2) for q in near if touches(q)]
        done += group
        set_ = "floor_m" in b
        # A plot may touch the edge of a street if it must. A field lane gives way before a building has no room
        tries = [(0.0, main_ways)] if set_ else [(r, main_ways) for r in rooms] if b.get("marked_before") else [(r, streets) for r in rooms[:-1]] + [(r, main_ways) for r in rooms]
        if cfg.get("homes"):                                           # plotted to fit: they only make way where something is really touched
            tries = [(r, k) for r in (1.5, 0.4) for k in (streets, main_ways)] + [(0.0, main_ways)]
            if all(not unary_union([around_all[0.4], main_ways.buffer(-0.05)] + others).intersects(room_of(q).buffer(0.05)) for q in group):
                tries = []
                by = np.zeros(2)
        for r, keep_off in tries:
            by = step_aside(shape, unary_union([around_all[r], keep_off if r > 0.5 or b["kind"] == "small" else keep_off.buffer(-0.6)] + ([] if set_ else [banks_of_lake]) + others), cfg["step_aside_far_m"].get(name, cfg["step_aside_m"]), touching)
            if by is not None:
                break
        if by is None:
            no_room.append(b["code"])
            continue
        for q in group:
            move(q, by)
            if tries and r < 1.5 and not set_:
                still_near.append(q["code"])
    stands = hard(0.15)
    ready = [b for b in big if "floor_m" in b]
    if ready:                                                          # a path of the town ends at the new walls
        end_at_walls(cfg["town_of"][name], unary_union([here_back(b["ground"].buffer(0.2), off) for b in ready if b["kind"] == "walled"]))
        old_town = [(g, w, n) for l, w, n in standing(names)[2] for g in crop(l, box, off)]
        layout["paths"] = layout["paths"] + [{"name": b["who"], "from": b["way_in_game_m"], "to": b["way_in_game_m"], "width_m": cfg["town_path_m"]} for b in ready if b["gates"] and not b["model"].startswith("empty")]
        cfg["path_room_m"], cfg["easy_grade"] = cfg["town_path_room_m"], cfg["town_easy_grade"]      # short, with steps

    # 2. Streets and paths, then the old field lanes that a plot cuts
    solid_big = [b for b in big if b["kind"] != "shore"]
    pads = unary_union([b["ground"].buffer(c18["pad_m"]) for b in solid_big] or [Point(-99, -99)])
    fixed_ways = [(g, w) for g, w, *_ in roads + old_town]
    level_road = []                                                    # the road through a gate is laid again, level inside it
    for b in gates:
        for g, w, *_ in roads:
            for part in lines_of(LineString(g).intersection(b["plot"].centroid.buffer(cfg["road_through_m"]))):
                if part.distance(b["plot"].centroid) < 6:
                    level_road.append((np.asarray(part.coords), w, b))
    laid = []
    there_already = unary_union([LineString(g).buffer(0.3 if ready else 1.5) for g, _ in fixed_ways] or [Point(-99, -99)])
    wanted = streets_of(layout, off)
    for g, w, n in wanted:
        others = [LineString(q) for q, *_ in fixed_ways] + [LineString(q) for q, _, m in wanted if m != n]
        for end, inner in ((0, 1), (-1, -2)):
            if end == -1 and n in cfg["ends_at_a_door"]:
                continue
            near = min(others, key=lambda q: q.distance(Point(g[end])), default=None)
            if near is not None and 0.3 < near.distance(Point(g[end])) < cfg["street_reach_m"]:
                to = np.array(near.interpolate(near.project(Point(g[end]))).coords[0])
                g = np.vstack([to, g]) if end == 0 else np.vstack([g, to])
        for part in lines_of(LineString(g).difference(there_already)):
            if part.length > 4:
                part = np.asarray(part.coords)
                laid.append((smooth_lane(part, 1.0, unary_union([stands] + [b["ground"] for b in solid_big]), cfg["round_m"]), w, n, None))
    paths, lost = draw_paths(before, layout, fixed_ways + [(g, w) for g, w, *_ in laid] + [(np.asarray(q.coords), w) for g, w in field_lanes for q in lines_of(LineString(g).difference(pads.buffer(0.3))) if q.length > 2], stands, floors, wet, off, cfg)
    new = laid + paths
    there = [i for i, q in enumerate(entries) if len(q["points_unreal_cm"]) > 1 and (here(LineString(flat(q))).distance(pads) < 3 or any(here(LineString(flat(q))).distance(LineString(g)) < w / 2 + 1.5 for g, w, *_ in laid))]
    local_entries = [{**entries[i], "points_unreal_cm": [[p[0] - 100 * x0, p[1] - 100 * y0, p[2]] for p in entries[i]["points_unreal_cm"]]} for i in there]
    keep_old, touched = clear_old_lanes(local_entries, [(np.column_stack([g, g[:, 0]]), w / 2) for g, w, *_ in new] or [(np.array([[-99., -99, 0], [-98, -99, 0]]), 1)], pads, unary_union([b["ground"] for b in solid_big] or [Point(-99, -99)]))
    walled = unary_union([b["ground"] for b in solid_big if b["kind"] == "walled"])
    touched = [(k, np.asarray(p.coords)) for k, g in touched for p in lines_of(LineString(g[:, :2]).difference(walled.buffer(1.2))) if p.length > 3]
    dead = unary_union([Point(np.array(q) - off).buffer(2) for q in cfg["dead_ends"].get(name, [])] or [Point(-99, -99)])
    touched = [(k, g) for k, g in touched if not LineString(g).intersects(dead)]       # a stub that now ends at a wall
    info = [(n, w) for _, w, n, _ in new] + [("old lane", 2.0) for _ in touched]
    every = [g for g, *_ in new] + [g for _, g in touched]

    road_lines = []
    for g, w, *_ in roads + old_town:
        r = dense(np.column_stack([g, np.zeros(len(g))]))
        r[:, 2] = sample(h, r[:, :2])
        road_lines.append((LineString(r[:, :2]), w / 2, r))
    shaped = []
    if every:
        pts = np.vstack([dense(np.column_stack([g, np.zeros(len(g))]))[:, :2] for g in every])
        fixed_z = np.full(len(pts), np.nan)
        for _, half, r in road_lines + [(None, 1.0, np.column_stack([q[:, :2], sample(h, q[:, :2])])) for q in (dense(np.column_stack([g, np.zeros(len(g))])) for g, _ in field_lanes if LineString(g).distance(pads) > 3)]:
            d, k = cKDTree(r[:, :2]).query(pts, distance_upper_bound=half + 0.3)
            fixed_z[np.isfinite(d)] = r[k[np.isfinite(d)], 2]
        for held in cfg["street_height_m"].get(name, []):              # a street held level with the houses along it
            held = np.array(held, float)
            line = LineString(held[:, :2] - off)
            near = shapely.distance(line, shapely.points(pts)) < 0.5
            at = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(held[:, :2], axis=0).T))])
            fixed_z[near] = np.interp(shapely.line_locate_point(line, shapely.points(pts[near])), at, held[:, 2])
        shaped = heights(every, h, fixed_z, {**cfg17, "deepest_m": c18["lane_deepest_m"], "max_grade": c18["lane_grade"]})
    new_ways = [(LineString(g[:, :2]), w / 2, g) for g, (_, w) in zip(shaped, info)]

    # Floors
    relaid = []
    for g, w, b in level_road:
        q = dense(np.column_stack([g, np.zeros(len(g))]))
        q[:, 2] = ndimage.gaussian_filter1d(sample(before, q[:, :2]), 2, mode="nearest")
        middle = np.array(b["plot"].centroid.coords[0])
        away = np.hypot(*(q[:, :2] - middle).T)
        k = int(away.argmin())
        half = max(LineString(q[:, :2]).intersection(b["plot"]).length / 2, 2) + 1
        give = cfg["road_grade"] * np.maximum(away - half, 0)
        cfg["set_floor_m"][b["code"]] = float(q[k, 2])
        q[:, 2] = np.clip(q[:, 2], q[k, 2] - give, q[k, 2] + give)
        relaid.append((q, w))
    path_of = {c: g for g, (*_, c) in zip(shaped, new)}
    links = []
    for b in in_lake:
        b.update(floor=-b["water"], lane_z=-b["water"])
    for b in big:
        if "over" in b:
            continue
        if b.get("water") is not None:                                 # made for a waterline: the lake sets its floor
            b.update(floor=-b["water"], start=b["door"], at=b["door"], lane_z=-b["water"], half=1.0)
            continue
        ways = [q for q in road_lines + new_ways if q[0].distance(b["ground"]) < 14]
        if cfg.get("homes") and not ways:                              # a farm opens on its field lane
            ways = [(LineString(g), 1.0, np.column_stack([g, sample(h, g)])) for g in (dense(np.column_stack([g, np.zeros(len(g))]))[:, :2] for g, _ in field_lanes) if LineString(g).distance(b["ground"]) < 14]
        if b["code"] in cfg["set_floor_m"] or ways:
            level, start, at, lane_z, half = floor_level(before, b, ways or [(LineString([b["door"], b["door"] + b["out"]]), 1.0, np.column_stack([[b["door"], b["door"] + b["out"]], sample(h, [b["door"]] * 2)]))], {**c18, "set_floor_m": cfg["set_floor_m"], "open_courts": []})
        else:
            cells = raster([b["ground"]], h.shape)
            level, start, at, lane_z, half = float(np.median(before[cells])), b["door"], b["door"], float(np.median(before[cells])), 1.0
        b.update(floor=level, start=start, at=at, lane_z=lane_z, half=half)
    for group in cfg["one_level"].get(name, []):                       # pieces of one building
        level = float(np.mean([b["floor"] for b in big if b["code"] in group]))
        for b in big:
            if b["code"] in group:
                b["floor"] = level
    share_steps([b for b in big if "over" not in b and b.get("water") is None and b["code"] not in cfg["set_floor_m"]], c18)
    for b in big:
        if "over" in b:                                                # the rooms above stand a storey higher
            low = next(q for q in big if q["code"] == b["over"])
            b.update(floor=low["floor"] + b["upper_floor_above_lower_m"], start=b["door"], at=b["door"], lane_z=low["floor"] + b["upper_floor_above_lower_m"], half=1.0)
            continue
        if b["code"] in path_of:                                       # its own path climbs evenly to its level
            g = path_of[b["code"]]
            s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(g[:, :2], axis=0).T))])
            needed = abs(b["floor"] - g[-1, 2]) / max(s[-1] - 2.2, 1)          # a short path to a high door climbs all along, not in one leap at its foot
            give = max(c18["lane_grade"], min(needed, cfg["steepest_steps"])) * np.maximum(s - 1.6, 0)
            g[:, 2] = np.clip(g[:, 2], b["floor"] - give, b["floor"] + give)
            b["lane_z"] = float(g[np.hypot(*(g[:, :2] - b["at"]).T).argmin(), 2])
        far = np.hypot(*(b["at"] - b["start"]))
        through = LineString([b["start"], b["at"]]) if far > 0.1 else Point(b["at"])
        if any(through.intersection(q["shape"]).length > 0.8 for q in big if q["kind"] == "walled" and not (cfg.get("homes") and q is b)):
            continue                                                   # its door opens on a square, not on that way
        if b.get("water") is None and not b["model"].startswith("empty") and far - b["half"] >= 0.3 and far <= 14 and b["code"] not in path_of:
            s = np.linspace(0, 1, max(int(far / 0.25), 3))[:, None]
            edge = 1 - b["half"] / far
            t = np.clip((s[:, 0] * far - 0.3) / max(far * edge - 0.3, 0.2), 0, 1)
            links.append((np.column_stack([b["start"] + (b["at"] - b["start"]) * s, b["floor"] + (b["lane_z"] - b["floor"]) * t]), 0.8, b))
    for b in big:                                                      # its shop, store and work doors reach the same street
        for q in b["more_ways_in"]:
            start = q["at"]
            ahead = LineString([start, start + q["out"] * 7])
            met = [(g.intersection(ahead), half, line) for g, half, line in road_lines + new_ways if g.intersects(ahead)]
            if not met:
                continue
            cut, half, line = min(met, key=lambda k: k[0].distance(Point(start)))
            at = np.array(min(getattr(cut, "geoms", [cut]), key=lambda k: k.distance(Point(start))).coords[0])
            far = float(np.hypot(*(at - start)))
            lane_z = float(line[np.hypot(*(line[:, :2] - at).T).argmin(), 2])
            if far - half < 0.3 or abs(lane_z - b["floor"]) < 0.15 or any(LineString([start + q["out"] * 0.5, at]).intersects(k["shape"]) for k in big):
                continue
            s = np.linspace(0, 1, max(int(far / 0.25), 3))[:, None]
            t = np.clip((s[:, 0] * far - 0.5) / max(far - half - 0.5, 0.2), 0, 1)
            links.append((np.column_stack([start + (at - start) * s, b["floor"] + (lane_z - b["floor"]) * t]), max(0.8, q["width_m"] / 2 + 0.2), {**b, "lane_z": lane_z, "half": half}))
    for b in big:
        if b.get("leans"):
            along = np.array([math.cos(b["turn"]), math.sin(b["turn"])])
            middle = np.array(b["shape"].centroid.coords[0])
            low, high = sample(before, [middle - along * 2.5, middle + along * 2.5])
            b["fall"], b["floor"] = float(high - low) / 5, float(low + high) / 2
            b["lie"] = lambda x, y, m=middle, u=along, f=b["fall"]: ((x - m[0]) * u[0] + (y - m[1]) * u[1]) * f
    # 3. Ground
    stays = unary_union([g.buffer(cfg["leave_round_buildings_m"]) for g in floors] + [g.buffer(1.2) for g in town_walls])
    never = unary_union([g.buffer(1.0) for g in floors] + [g.buffer(0.8) for g in town_walls])
    mine = unary_union([b["ground"].buffer(1.0) for b in solid_big] + [LineString(g[:, :2]).buffer(w / 2 + 0.6) for g, (_, w) in zip(shaped, info)])
    fixed = ndimage.binary_dilation(wet, iterations=1) | raster([LineString(g).buffer(w / 2 + 0.5) for g, w, *_ in roads + old_town] + [stays.difference(mine), never], h.shape)
    lanes = [(g, w / 2) for g, (_, w) in zip(shaped, info)] + [(q, w / 2) for q, w in relaid]
    if relaid:
        fixed &= ~raster([LineString(q[:, :2]).buffer(w / 2 + 0.6) for q, w in relaid] + [b["plot"].buffer(1) for b in gates], h.shape)
    fit18 = {**c18, "shore": {}, "bank_follows_hill": True, **({"reach_m": cfg["town_reach_m"]} if ready else {})}
    h, _ = lay_ground(h, big, lanes, [(g, w) for g, w, _ in links], fixed, fit18)
    if ready:                                                          # where two terraces meet, the lower one keeps its floor
        ways_there = raster([g.buffer(0.3) for g in floors] + [LineString(g).buffer(w / 2 - 0.1) for g, w, *_ in roads + old_town], h.shape)
        for b in sorted(solid_big, key=lambda b: -b["floor"]):
            cells = raster([b["shape"]], h.shape) & ~ways_there
            h[cells] = np.minimum(h[cells], b["floor"])
    for b in big:
        if "rock" in b:
            into_the_hill(h, before, b, lanes)
    house_pads = raster([b["ground"].buffer(c18["pad_m"]) for b in solid_big], h.shape)
    kinds = params["stage8"]["kinds"]
    around = [(g, w, kinds[k]["max_grade"]) for g, w, _, k in roads] + [(g[:, :2], w, 9) for g, (_, w) in zip(shaped, info)] + [(g, w, 9) for g, w in field_lanes if LineString(g).distance(pads) < 7 or any(LineString(g).distance(q[0]) < 1.5 for q in new_ways[:len(new)]) if not (cfg.get("homes") and LineString(g).intersects(dead))]
    held = raster([LineString(np.array(q, float)[:, :2] - off).buffer(0.9) for q in cfg["street_height_m"].get(name, [])], h.shape)
    if around:
        mend(h, around, fixed | house_pads | held, house_pads.astype(float), cfg17)
    level_small = []
    for b in small:
        z = sample(h, np.array(b["shape"].segmentize(0.4).exterior.coords))
        b["floor"], b["lane_z"] = float(z.min() + min(np.ptp(z) / 2, 0.08)), float(z.min())
        if np.ptp(z) > cfg["small_level_m"]:
            b["floor"] = float(z.mean())
            level_small.append(b)

    for b in field_gates:
        b["floor"] = b["lane_z"] = float(sample(h, [b["door"]])[0])
    spots = raster([b["shape"].buffer(1.0) for b in level_small], h.shape)
    h, _ = lay_ground(h, level_small, [], [], (fixed & ~spots) | raster([never] + [b["ground"].buffer(1) for b in solid_big] + [LineString(g).buffer(w / 2) for g, w, *_ in roads + old_town] + [LineString(g[:, :2]).buffer(w / 2) for g, (_, w) in zip(shaped, info)], h.shape), {**fit18, "pad_m": 0.4, "reach_m": 4, "house_wall_m": 0.5})
    if around:
        solid_spots = spots | house_pads
        mend(h, around, fixed | solid_spots | held, solid_spots.astype(float), cfg17)
    for q in cfg["street_height_m"].get(name, []):                     # the whole width of a held street is its own, up to the walls
        q = np.array(q, float)
        line = LineString(q[:, :2] - off)
        at = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(q[:, :2], axis=0).T))])
        cells = raster([line.buffer(1.2)], h.shape) & ~raster([b["shape"].buffer(0.3) for b in solid_big] + [g.buffer(0.8) for g in floors] + [LineString(g).buffer(w / 2 + 1.1) for g, w, *_ in roads + old_town], h.shape)
        yy, xx = np.nonzero(cells)
        h[yy, xx] = np.interp(shapely.line_locate_point(line, shapely.points(xx, yy)), at, q[:, 2])
    ny, nx = h.shape
    ease = np.minimum(np.minimum(np.arange(nx), nx - 1 - np.arange(nx))[None, :], np.minimum(np.arange(ny), ny - 1 - np.arange(ny))[:, None])
    h = np.where(ease < 3, before, h)
    old_whole = whole.copy()
    whole[y0:y1, x0:x1] = h

    # Walls and earth
    ways = lanes + [(g, w) for g, w, _ in links] + [(np.column_stack([g, np.zeros(len(g))]), w / 2) for g, w, *_ in roads + old_town] + [(np.column_stack([g, np.zeros(len(g))]), w / 2) for g, w in field_lanes if not LineString(g).intersects(pads)]
    down = downhill(before, solid_big)
    open_plots = [b["code"] for b in big if b["kind"] == "yard"]
    walls = house_walls(h, solid_big, ways, down, [b["code"] for b in solid_big if b["kind"] == "slope"], (), open_plots)
    banks = earth_banks(h, [{**b, "ground": b["shape"]} if b["wide"] else b for b in big if b["kind"] == "walled"], ways, {**fit18, "no_earth": [], "earth_at_wall_m": c18["earth_at_unlisted_m"]})
    if new:
        street = lane_walls(h, [{"corners": np.asarray(b["ground"].exterior.coords), "kind": "public"} for b in solid_big] + [{"corners": np.asarray(g.exterior.coords), "kind": "public"} for g in floors],
                            [{"name": n, "width_m": w, "points": g[:, :2]} for g, (n, w) in zip(shaped, info) if n != "old lane"], [],
                            [{"points_game_m": np.column_stack([g, np.zeros(len(g))]), "width_m": w} for g, w, *_ in roads + old_town])
        side_paths = {n for *_, n, c in new if c is not None}
        street = [w for w in street if w["lane"] not in side_paths or w["tallest_m"] >= cfg["path_wall_from_m"]]
        walls += one_wall(street, walls, links)
    walls = [w for w in walls if not LineString(w["points"]).buffer(0.2).intersects(unary_union(town_walls)) or LineString(w["points"]).length > 4]

    for b in solid_big:
        clear_inside(h, b, cfg.get("homes", False))
    hidden, patches = open_land(h, big, cfg)
    mask[y0:y1, x0:x1][hidden] = 255
    for q in patches:
        b = next(b for b in big if b["code"] == q["code"])
        holes.append({"name": f"{layout['area']}: {b['who']}", "building": b["model"], "list": f"towns/{name}.json", "code": b["code"], "covered_by": f"SM_{title}_Earth_{b['code']}",
                      "opening_unreal_cm": [[round(float(v) * 100) for v in p + off] for p in np.asarray(q["opening"].convex_hull.exterior.coords)[:-1]],
                      "grid_points": [[int(x + x0), int(y + y0)] for x, y in q["hidden"]]})

    # 4. Clearing
    marked = [np.array(b["plot"].centroid.coords[0]) - b["moved"] + off for b in layout["buildings"] if b.get("marked_before")]
    if marked:
        marks = cKDTree(np.array(marked))
        files["features"]["features"] = [q for q in files["features"]["features"] if q["kind"] == "terrace_steps" or marks.query(np.array(q["at_unreal_cm"][:2]) / 100)[0] > 5]
    back = lambda g: np.column_stack([g[:, :2] + off, g[:, 2:]])  # noqa: E731
    if shaped:                                                         # no heap of field stones on a way that was laid again
        laid_out = unary_union([LineString(g[:, :2] + off).buffer(w / 2 + 0.3) for g, (_, w) in zip(shaped, info)])
        files["features"]["features"] = [q for q in files["features"]["features"] if q["kind"] != "stone_heap" or laid_out.distance(Point(np.array(q["at_unreal_cm"][:2]) / 100)) > q.get("radius_m", 1)]
    taken = shapely.transform(unary_union([b["ground"].buffer(1.0) for b in big] + [b["rock"].buffer(-0.5) for b in big if "rock" in b] + [b["shape"].buffer(0.3) for b in small] or [Point(-99, -99)]), lambda q: q + off)
    cleared = [back(dense(g)) for g, _ in lanes]
    if cleared:
        count, _ = clear_fields(files, old_whole, taken, cleared, [w for _, w in lanes], ids, params["stage17"])
    else:
        count, _ = clear_fields(files, old_whole, taken, [np.array([[-99., -99, 0], [-98, -99, 0]])], [0.1], ids, params["stage17"])
    farm[raster(list(getattr(taken, "geoms", [taken])), farm.shape)] = 0
    xy = np.array([[float(t["X"]), float(t["Y"])] for t in trees]) / 100
    if cleared:
        pts = np.vstack([g[:, :2] for g in cleared])
        room = np.concatenate([np.full(len(g), w) for g, (_, w) in zip(cleared, lanes)])
        xy, _ = push_off(xy, cKDTree(pts), pts, room + params["stage17"]["tree_gap_m"])
    keep = shapely.distance(taken, shapely.points(xy)) > 1.5
    count["trees_gone"] = int((~keep).sum())
    for t, (x, y) in zip(trees, xy):
        t["X"], t["Y"] = round(x * 100), round(y * 100)
    trees[:] = [t for t, k in zip(trees, keep) if k]
    kept = {i for i, q in zip(there, keep_old_flags(there, entries, keep_old, off)) if q and not (cfg.get("homes") and here(LineString(flat(entries[i]))).intersects(dead))}
    fresh = [{"kind": k, "length_m": round(LineString(g[:, :2]).length, 1), "points_unreal_cm": cm(simple(back(g)), sample(whole, simple(back(g))))}
             for (k, _), g in zip(touched, shaped[len(new):])]
    files["lanes"]["lanes"] = [q for i, q in enumerate(entries) if i not in there or i in kept] + fresh

    for n in LINE:
        all_files[n][n] = others_[n] + files[n][n]

    # The file for this part of the map
    rows = []
    above = {b["over"]: b for b in layout["buildings"] if "over" in b}
    for b in layout["buildings"]:
        if "over" in b:
            continue
        o = b["origin"] + off
        if b["kind"] == "none":                                        # stands on ground that is ready
            b["floor"] = float(sample(whole, [Point(b["plot"].centroid).coords[0] + off])[0])
        ring = np.asarray(b["shape"].simplify(0.05).exterior.coords)[:-1] + off
        rows.append({"code": b["code"], "name": b["who"], "type": {"walled": "building", "cave": "building", "yard": "open plot", "small": "small", "none": "later", "shore": "shore", "slope": "building", "gate": "gate"}["gate" if any(b is q for q in gates) else b["kind"]], "model": b["model"], "title": b["title"], "when": b["when"],
                     "location_unreal_cm": [round(float(o[0]) * 100, 1), round(float(o[1]) * 100, 1), round(b["floor"] * 100, 1)], "yaw_deg": b["yaw_ue_deg"],
                     "street_door_unreal_cm": [round(float(v) * 100) for v in b["door"] + off] + [round(b["floor"] * 100)], "mirrored": b["mirrored"], **({"leans_along_its_length_deg": round(math.degrees(math.atan(b["fall"])), 2)} if b.get("leans") else {}), "ground_is_level": b["kind"] in ("walled", "yard") and not b.get("leans"),
                     "floors": [{"corners_unreal_cm": cm(ring, np.full(len(ring), b["floor"])), "floor_z_cm": round(b["floor"] * 100),
                                 **({"foundation_bottom_z_cm": round(100 * min(float(sample(whole, np.array(b["shape"].segmentize(0.5).exterior.coords) + off).min()), b["floor"]) - 50)} if "floor_m" in b else {})}] if b["kind"] != "none" else []})
        if b["release"]:
            rows[-1]["release"] = b["release"]
        if "model_upper" in b and b["code"] not in above:              # only a room upstairs
            rows[-1].update(model_upper=b["model_upper"], upper_location_unreal_cm=[*rows[-1]["location_unreal_cm"][:2], round((b["floor"] + b["upper_floor_above_lower_m"]) * 100, 1)])
        if b["code"] in above:
            up = above[b["code"]]
            ring = np.asarray(up["shape"].simplify(0.05).exterior.coords)[:-1] + off
            rows[-1]["floors"].append({"corners_unreal_cm": cm(ring, np.full(len(ring), up["floor"])), "floor_z_cm": round(up["floor"] * 100)})
            rows[-1].update(model_upper=b["model_upper"], upper_location_unreal_cm=[*rows[-1]["location_unreal_cm"][:2], round(up["floor"] * 100, 1)])
    stairs = []
    for g, w, b in links:
        far = np.hypot(*(g[-1, :2] - g[0, :2]))
        q = np.array([g[0, :2], g[0, :2] + (g[-1, :2] - g[0, :2]) * max(far - b["half"], 0.4) / far]) + off
        if abs(b["floor"] - b["lane_z"]) > 0.2:
            stairs.append({"name": f"{b['code']} steps", "width_m": 2 * w, "rise_m": round(b["floor"] - b["lane_z"], 2), "points_unreal_cm": cm(q, [b["floor"], b["lane_z"]])})
    built = house_pads.astype(float)
    lanes_out = []
    for g, (n, w) in zip(shaped, info):
        if n == "old lane":
            continue
        q, steps = steep_parts(g, h, w, cfg["steps_from_grade"], built)
        for a, b in steps:
            a, b = max(a - 1, 0), min(b + 1, len(q) - 1)
            z = sample(whole, q[[a, b]] + off)
            stairs.append({"name": f"{n} steps", "width_m": w, "rise_m": round(abs(float(z[1] - z[0])), 2), "points_unreal_cm": cm(q[[a, (a + b) // 2, b]] + off, sample(whole, q[[a, (a + b) // 2, b]] + off))})
        cuts = [0] + [v for a, b in steps for v in (max(a - 1, 0), min(b + 1, len(q) - 1))] + [len(q) - 1]
        for a, b in zip(cuts[::2], cuts[1::2]):
            if b - a >= 2:
                lanes_out.append({"name": n, "width_m": w, "points_unreal_cm": cm(simple(q[a:b + 1] + off), sample(whole, simple(q[a:b + 1] + off)))})
    too_steep = {}
    for q in stairs:
        g = np.array(q["points_unreal_cm"], float) / 100
        rise, run = np.ptp(g[:, 2]), np.hypot(*np.diff(g[:, :2], axis=0).T).sum()
        if rise > 1 and rise > cfg["steepest_steps"] * 1.05 * run:
            too_steep[q["name"]] = [round(float(rise), 1), round(float(run), 1)]
    town = {"town": layout["area"], "units": "Unreal centimetres unless a name says metres. X = east, Y = south, yaw 0 = +X, turning toward +Y", "buildings": rows,
            "lanes": lanes_out, "stairs": stairs, "lane_walls_thick_m": WALL_M,
            "lane_walls": [{"lane": w["lane"], "holds_up": w["holds_up"], "tallest_m": w["tallest_m"], "bottom_unreal_cm": cm(w["points"] + off, w["bottom_z"]), "top_unreal_cm": cm(w["points"] + off, w["top_z"])} for w in walls]}

    # 5. Checks
    uneven, bare = {}, {}
    for b in big + small:
        if "lie" in b:
            continue
        z = sample(whole, np.array(room_of(b).segmentize(0.5).exterior.coords) + off)
        if "rock" in b:
            z = sample(whole, np.array((largest(b["ground"].buffer(-0.9)) if b["ground"].buffer(-0.9).area > 1 else b["ground"].centroid.buffer(0.3)).segmentize(0.5).exterior.coords) + off)
        most = float(np.abs(z - b["floor"]).max())
        if cfg.get("homes") and "lower_level_game_m" not in b:         # earth may lie against a wall, where no door is
            q = np.array(room_of(b).segmentize(0.5).exterior.coords)
            doors = [d["at"] for d in b["openings"] if d["bottom_m"] < 0.3 and d["kind"] == "door"] + [b["door"]]
            at_door = np.min([np.hypot(*(q - d).T) for d in doors], axis=0) < 1.2
            most = float(np.where(at_door, np.abs(z - b["floor"]), b["floor"] - z).max())
        if "lower_level_game_m" in b:                                  # the step between its levels lies hidden behind the lower rooms
            mine = b["ground"].difference(next(q for q in big if q["code"] == b["over"])["ground"].buffer(1.7)) if "over" in b else b["land"]
            most = float(np.abs(h[raster([mine], h.shape)] - b["floor"]).max())
        if b.get("opened") is not None:
            pts = np.array(b["shape"].buffer(-0.25).segmentize(0.5).exterior.coords)
            pts = pts[shapely.distance(b["opened"], shapely.points(pts)) > 0.05]
            most = float((sample(whole, pts + off) - b["floor"]).max()) if len(pts) else 0.0
        elif "floor_m" in b:                                             # on a terrace of the hill towns a foundation wall fills the low side
            most = float(sample(whole, np.array(b["shape"].buffer(-0.6).segmentize(0.5).exterior.coords) + off).max() - b["floor"])
        if most > (0.2 if b["kind"] == "walled" else 0.3):
            uneven[b["code"]] = round(most, 2)
        if "over" in b:                                                # the street-level model's side walls reach the ground along the whole house
            low = next(q for q in big if q["code"] == b["over"])
            under = float((low["floor"] - sample(h, np.array(unary_union([b["ground"], low["ground"]]).buffer(0.1).exterior.segmentize(0.3).coords))).max())
            if under > 0.14:
                bare[b["over"]] = round(under, 2)
    report = {"placed": len(rows), "moved_m": {b["code"]: [round(float(v), 2) for v in b["moved"]] for b in big + small if np.hypot(*b["moved"]) > 0}, "no_room": no_room, "steps_too_steep": too_steep, "very_near": still_near, "in_the_lake": [b["code"] for b in in_lake], "no_path_found": lost,
              "not_level": uneven, "side_walls_in_the_air": bare, "paths_m": {n: round(LineString(g[:, :2]).length) for g, (n, _) in zip(shaped, info) if n != "old lane"}, "stone_walls": len(walls), "tallest_wall_m": max([w["tallest_m"] for w in walls], default=0),
              "earth_banks": len(banks), "earth_in_the_way": check_earth(banks, big, h, ways), **count,
              "floors": {b["code"]: [round(b["floor"], 2), round(float((before[c := raster([b["ground"]], h.shape)] - b["floor"]).max()), 1), round(float((b["floor"] - before[c]).max()), 1)] for b in big}}
    report["on_a_road"] = [b["code"] for b in big + small if all(b is not q for q in gates) and any(LineString(g).buffer(w / 2).intersection(room_of(b)).area > 1 for g, w, *_ in roads)]
    report["ok"] = not report["steps_too_steep"] and not (report["on_a_road"] or no_room or lost or uneven or bare or report["earth_in_the_way"])
    if draw:
        render(draw, layout, h, wet, roads + old_town, town, banks, floors, off)
    banks = [{**q, "rows": q["rows"] + [*off, 0]} for q in banks]
    patches = [{**q, "points": q["points"] + [*off, 0]} for q in patches]
    return report, town, banks, patches


def cut_line(points, away, more):
    """What is left of a wall once `away` is taken out, as (points, more): `more` are values along it, like the height of its top."""
    line = np.array(points, float) / 100
    g = LineString(line[:, :2])
    if g.length < 0.1 or not g.intersects(away):
        return None
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(line[:, :2], axis=0).T))])
    out = []
    for part in lines_of(g.difference(away)):
        if part.length > 1:
            q = np.asarray(part.coords)[:, :2]
            u = [g.project(Point(v)) for v in q]
            out.append((cm(q, np.interp(u, s, line[:, 2])), np.interp(u, s, more)))
    return out


def open_walls(names, towns, files):
    """Earlier walls, along a street or round a field, open where a new home stands or has its way in."""
    ways = [LineString(flat(k)) for n in towns + names for k in read(f"towns/{n}.json")["lanes"] if len(k["points_unreal_cm"]) > 1]
    ways += [LineString(flat(r)) for r in read("roads.json")["roads"]] + [LineString(flat(k)) for k in files["lanes"]["lanes"] if len(k["points_unreal_cm"]) > 1]
    away = []
    for n in names:
        for b in read(f"towns/{n}.json")["buildings"]:
            door = Point(np.array(b["street_door_unreal_cm"][:2]) / 100)
            near = min(ways, key=lambda g: g.distance(door))
            away += [LineString([door, near.interpolate(near.project(door))]).buffer(1.1, cap_style="flat")]
            away += [Polygon(np.array(f["corners_unreal_cm"])[:, :2] / 100).buffer(0.2) for f in b["floors"]]
    away = unary_union(away)
    shapely.prepare(away)
    count = 0
    for n in towns:
        d, kept = read(f"towns/{n}.json"), []
        was = count
        for w in d["lane_walls"]:
            left = cut_line(w["bottom_unreal_cm"], away, np.array(w["top_unreal_cm"], float)[:, 2] / 100) if len(w["bottom_unreal_cm"]) > 1 else None
            if left is None:
                kept.append(w)
                continue
            count += 1
            kept += [{**w, "bottom_unreal_cm": q, "top_unreal_cm": cm(np.array(q)[:, :2] / 100, top)} for q, top in left]
        if count > was:
            d["lane_walls"] = kept
            write(f"towns/{n}.json", d, 1)
    kept = []
    for w in files["walls"]["walls"]:
        top = w.get("top_unreal_z_cm")
        left = cut_line(w["points_unreal_cm"], away, top if top else np.zeros(len(w["points_unreal_cm"]))) if len(w["points_unreal_cm"]) > 1 else None
        if left is None:
            kept.append(w)
            continue
        count += 1
        kept += [{**{k: v for k, v in w.items() if k != "_box"}, "points_unreal_cm": q, **({"length_m": round(LineString(np.array(q)[:, :2] / 100).length, 1)} if "length_m" in w else {}), **({"top_unreal_z_cm": [round(float(v)) for v in z]} if top else {})} for q, z in left]
    files["walls"]["walls"] = kept
    return count


def put_together(name, layout, parts):
    """One file and one report for the whole list."""
    reports, towns, banks, patches = zip(*parts)
    town = {**towns[0], **{k: [v for t in towns for v in t[k]] for k in ("buildings", "lanes", "stairs", "lane_walls")}}
    banks, patches = sum(banks, []), sum(patches, [])
    if banks or patches:
        centre = [round(float(v) / 100) * 100 for v in unary_union([b["plot"] for b in layout["buildings"]]).centroid.coords[0]]
        made = write_earth(OUTPUT / f"towns/{name}_earth.glb", banks, (0, 0), centre, title_of(name), patches)
        town["earth"] = {"file": f"{name}_earth.glb", "location_unreal_cm": [100 * v for v in centre] + [0], "meshes": [f"SM_{title_of(name)}_Earth_{n}" for n in made]}
    write(f"towns/{name}.json", town, 1)
    out = dict(reports[0])
    for r in reports[1:]:
        for k, v in r.items():
            out[k] = out[k] and v if k == "ok" else max(out[k], v) if k == "tallest_wall_m" else {**out[k], **v} if isinstance(v, dict) else out[k] + v
    return out


# --- Run ----------------------------------------------------------------------

README_ROW = "| `towns/*_more.json`, `towns/<area>.json` | The other buildings and small things, area by area: model, location, turn, with their paths and walls |"
README_SECTION = """## Buildings placed after the towns

Each file in `towns/` listed under `placed_after` in `import_settings.json` covers one part of the map. Put every part of a `model` at `location_unreal_cm`, turned by `yaw_deg`. The land is already shaped for each one, so shape nothing by hand.

- `when` says if a building only stands for part of the story.
- `type` `small` is a single thing, such as a bench or a trough. `gate` stands across a road or lane.
- `mirrored` true means the mirrored model. `leans_along_its_length_deg` is the slope of a street drain: tilt the model by it.
- `foundation_bottom_z_cm`, in the hill towns, is how far down the stone base under the walls has to reach.
- An `earth` file goes in as described under Capernaum. It also holds the patches of ground that close the edges round every opening.
- Openings for wells, pools and rooms cut in the rock are in `holes_mask.png` and, one by one, in `holes.json`. Where the hill is high enough it stays over a cave; the model's own rock shows in front.
- In Gamla and Arbel village the public buildings are now in `towns/gamla_more.json` and `towns/arbel_more.json`, with their real models. The older files keep the homes.
"""


HOMES_ROW = "| `towns/<area>_homes.json` | The homes of Magdala, Tiberias, Hippos, Chorazin, Bethsaida and the farms round them |"
HOMES_SECTION = """## Homes outside Capernaum

The `towns/*_homes.json` files have the same fields as the other lists above. `release` names the download that holds the model.

- Codes start with `home_`, because some letters and numbers are also used by other buildings in the same town.
- A home with `model_upper` has an upper floor as a second model. Put the second one at `upper_location_unreal_cm` with the same turn.
- Cut the opening in `holes_mask.png` under Shealtiel's house at Magdala (`home_N3`) for the ritual bath.
- Shop, store and work doors have their own lines in `stairs`, named after the same home.
"""


def add_to_readme(path, README_ROW=README_ROW, README_SECTION=README_SECTION):
    text = path.read_text(encoding="utf-8")
    if README_ROW in text:
        return
    lines = text.split("\n")
    at = next(i for i, q in enumerate(lines) if q.startswith("| `towns/capernaum.json`"))
    lines.insert(at + 1, README_ROW)
    path.write_text("\n".join(lines).rstrip("\n") + "\n\n" + README_SECTION, encoding="utf-8")


def run(stage=20):
    params = load_params()
    if stage > 20:                                                     # a later list on the same rules, with its own settings
        params["earlier"] = params["stage20"]["areas"]
        params["stage20"] = {**params["stage20"], **{k: {} for k in ("stay_put", "across_a_road", "one_level", "set_floor_m", "town_of", "rows", "shift_m", "laid_again", "slivers", "extra_streets", "street_height_m", "dead_ends", "step_aside_far_m")}, **params[f"stage{stage}"]}
    cfg = params["stage20"]
    before_ = BEFORE + tuple(params.get("earlier", []))
    flag = "placed" if stage == 20 else f"placed_{stage}"
    imp = read("import_settings.json")
    scale, loc = imp["scale"]["z"], imp["location_cm"]["z"]
    png = np.asarray(Image.open(OUTPUT / "heightmap.png"))
    start = decode(png, scale, loc).astype(float)
    whole = start.copy()
    lake = np.asarray(Image.open(OUTPUT / "lake_mask.png")) > 127
    water = np.asarray(Image.open(OUTPUT / "river_mask.png")) > 127
    files = {n: read(f"plots/{n}.json") for n in ("plots", "walls", "lanes", "features")}
    if files["lanes"].get(flag):
        raise SystemExit("These buildings are already placed. Run Stage 18 and 19 on a fresh output folder first")
    ids = np.asarray(Image.open(OUTPUT / "plots/plots_mask.png")).copy()
    farm = np.asarray(Image.open(OUTPUT / "farmland_mask.png")).copy()
    with open(OUTPUT / "plots/trees.csv", encoding="utf-8") as f:
        trees = list(csv.DictReader(f))
    mask = np.asarray(Image.open(OUTPUT / "holes_mask.png")).copy()
    wells = read("holes.json")
    names, report = list(before_), {}
    by_quay = np.zeros(whole.shape, bool)
    for name in cfg["areas"]:
        layout = load_layout(name)
        layout["streets"] = layout["streets"] + cfg["extra_streets"].get(name, [])
        if name in cfg["town_of"]:
            make_room(name, layout, cfg["town_of"][name], cfg["laid_again"].get(name, {}))
        groups = list(split(layout, cfg["group_room_m"])) if name in cfg["spread_out"] else [layout]
        parts = [shape_area(name, g, whole, lake, water, files, ids, farm, trees, mask, wells["holes"], names, params, draw=None if stage > 20 and len(groups) > 1 else f"{name}_{i}" if len(groups) > 1 and "STAGE20_DRAW" in os.environ and any(b["kind"] in ("walled", "shore", "slope", "cave") and not b["model"].startswith("tower") for b in g["buildings"]) else name if len(groups) == 1 else None) for i, g in enumerate(groups)]
        report[name] = put_together(name, load_layout(name), parts)
        names.append(name)
        by_quay |= quay_side(load_layout(name)["buildings"], start, whole, lake, trees)
        print(name, json.dumps(report[name]))

    if stage > 20:
        report["walls_opened_for_homes"] = open_walls(list(cfg["areas"]), list(before_), files)

    values = encode(whole, scale, loc)
    values = np.where(np.abs(whole - start) < 0.002, png, values).astype(png.dtype)
    Image.fromarray(values).save(OUTPUT / "heightmap.png", optimize=True)
    values.astype("<u2").tofile(OUTPUT / "heightmap.r16")
    whole = decode(values, scale, loc).astype(float)
    dh = whole - start
    if by_quay.any():
        was = np.asarray(Image.open(OUTPUT / "lake_mask.png")) > 127
        Image.fromarray(lake.astype(np.uint8) * 255).save(OUTPUT / "lake_mask.png")
        new_shoreline(lake, params["stage3"])
        lake_kept = was & ~by_quay
    else:
        lake_kept = lake
    Image.fromarray(mask).save(OUTPUT / "holes_mask.png")
    write("holes.json", wells, 1)
    Image.fromarray(ids).save(OUTPUT / "plots/plots_mask.png")
    Image.fromarray(farm).save(OUTPUT / "farmland_mask.png")
    xy = np.array([[float(t["X"]), float(t["Y"])] for t in trees]) / 100
    for t, z in zip(trees, sample(whole, xy)):
        t["Z"] = round(float(z) * 100)
    with open(OUTPUT / "plots/trees.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(trees[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(trees)
    for n in ("plots", "walls", "features"):
        files[n] = {k: v if k in ("units", "kinds") else shift(v, dh) for k, v in files[n].items()}
    for w in files["walls"]["walls"]:
        if "top_unreal_z_cm" in w:
            w["top_unreal_z_cm"] = [round(max(t + 100 * float(dh[round(p[1] / 100), round(p[0] / 100)]), p[2] + 20)) for t, p in zip(w["top_unreal_z_cm"], w["points_unreal_cm"])]
    files["lanes"] = {**files["lanes"], "lanes": [{**q, "points_unreal_cm": cm(flat(q), sample(whole, flat(q)))} for q in files["lanes"]["lanes"]], flag: True}
    for n, d in files.items():
        for q in d[n]:
            q.pop("_box", None)
        write(f"plots/{n}.json", d)
    roads = read("roads.json")
    for r in roads["roads"]:
        xy = np.asarray(r["points_game_m"])[:, :2]
        z = sample(whole, xy)
        if np.abs(z - np.asarray(r["points_game_m"])[:, 2]).max() > 0.01:
            r["points_game_m"] = [[round(float(x), 2), round(float(y), 2), round(float(v), 3)] for (x, y), v in zip(xy, z)]
            r["points_unreal_cm"] = [[round(float(x) * 100, 1), round(float(y) * 100, 1), round(float(v) * 100, 1)] for (x, y), v in zip(xy, z)]
            r["ground_m"] = [round(float(v), 3) for v in z]
    write("roads.json", roads, 1)
    d = read("locations.json")
    for q in d["places"]:
        z = float(sample(whole, [q["game_x_m"], q["game_y_m"]])[0])
        q["ground_height_m"], q["unreal_z_cm"] = round(z, 3), round(z * 100, 1)
    write("locations.json", d, 2)
    write("farmland.json", shift(read("farmland.json"), dh))
    write("settings.json", shift(read("settings.json"), dh), 1)
    write("import_settings.json", {**imp, "placed_after": imp.get("placed_after", []) * (stage > 20) + [f"towns/{n}.json" for n in cfg["areas"]]}, 2)
    add_to_readme(OUTPUT / "README.md", *([HOMES_ROW, HOMES_SECTION] if stage > 20 else [README_ROW, README_SECTION]))

    # What already stood keeps its ground
    disturbed, relevelled, lifted = [], [], 0
    for n in before_:
        town, deeper = read(f"towns/{n}.json"), False
        for b in town["buildings"]:
            if b["code"] in cfg.get("aside", {}).get(n, {}):           # a heap that stood where a bank now rises is put down beside it
                by = [100 * v for v in cfg["aside"][n][b["code"]]]
                spot = Polygon(np.array(b["floors"][0]["corners_unreal_cm"])[:, :2] / 100 + np.array(by) / 100)
                z = round(100 * float(sample(whole, np.array(spot.exterior.coords)).mean()))
                for k in ("location_unreal_cm", "street_door_unreal_cm"):
                    b[k] = [b[k][0] + by[0], b[k][1] + by[1], z]
                b["floors"] = [{"corners_unreal_cm": cm(np.array(spot.exterior.coords)[:-1], [z / 100] * (len(spot.exterior.coords) - 1)), "floor_z_cm": z}]
                deeper = True
                continue
            if stage > 20 and b["type"] in ("small", "gate"):          # a bench or a heap of wood goes up or down with its ground
                at = Polygon(np.array(b["floors"][0]["corners_unreal_cm"])[:, :2] / 100) if b.get("floors") else None
                lift = sample(dh, np.array(at.exterior.coords)) if at is not None else np.zeros(1)
                if 0.02 < np.abs(lift).max() and np.ptp(lift) < 0.1:
                    up = round(100 * float(lift.mean()), 1)
                    b["location_unreal_cm"][2] = round(b["location_unreal_cm"][2] + up, 1)
                    b["street_door_unreal_cm"][2] = round(b["street_door_unreal_cm"][2] + up)
                    for f in b["floors"]:
                        f["floor_z_cm"] = round(f["floor_z_cm"] + up)
                        f["corners_unreal_cm"] = [[*q[:2], round(q[2] + up)] for q in f["corners_unreal_cm"]]
                    lifted, deeper = lifted + 1, True
                    continue
            for f in b.get("floors", []):
                ring = np.array(f["corners_unreal_cm"])[:, :2] / 100
                if "foundation_bottom_z_cm" in f:                      # its stone base goes down with the ground at its foot
                    edge = Polygon(ring)
                    base = round(100 * float(sample(whole, np.array(edge.exterior.segmentize(0.5).coords)).min())) - 50
                    if base < f["foundation_bottom_z_cm"] and np.abs(sample(dh, np.array(edge.exterior.segmentize(0.5).coords))).max() > 0.03:
                        f["foundation_bottom_z_cm"], deeper = base, True
                    inside = edge.buffer(-0.8)
                    most = max(float(sample(dh, ring).max()), float(np.abs(sample(dh, np.array(inside.exterior.segmentize(0.5).coords))).max()) if inside.area > 1 else 0.0)
                else:
                    most = float(np.abs(sample(dh, ring)).max())
                if most > 0.03:
                    disturbed.append([n, b["code"], round(most, 2)])
        if deeper:
            write(f"towns/{n}.json", town, 1)
    for r in read("roads.json")["roads"]:
        most = float(np.abs(sample(dh, flat(r))).max())
        if most > 0.02:
            (relevelled if r["name"] in cfg["roads_relaid"] else disturbed).append(["road", r["name"], round(most, 2)])
    report["disturbed"], report["roads_relaid"], report["small_things_lifted"] = disturbed, relevelled, lifted
    report["changed_lake"] = bool((np.abs(dh) > 0.001)[lake_kept].any())
    report["ground_changed_m2"] = int((np.abs(dh) > 0.02).sum())
    report["walk"] = check(whole, lake | water, params["stage17"], params, before_ + tuple(cfg["areas"]))
    report["ok"] = report["walk"]["ok"] and not disturbed and not report["changed_lake"] and all(report[n]["ok"] for n in cfg["areas"])
    with open(RENDERS / f"stage{stage}_report.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=1)
    print(json.dumps({k: v for k, v in report.items() if k not in cfg["areas"]}, indent=1))
    if not report["ok"]:
        raise SystemExit(f"Stage {stage} check failed: see renders/stage{stage}_report.json")


def render(name, layout, h, wet, ways, town, banks, floors, off):
    shade = LightSource(315, 40).hillshade(h, vert_exag=1.5)
    rgb = np.array([0.93, 0.89, 0.78]) * (0.4 + 0.6 * shade)[..., None]
    rgb[wet] = [0.62, 0.77, 0.87]
    size = max(h.shape)
    fig, ax = plt.subplots(figsize=(18 * h.shape[1] / size + 1, 18 * h.shape[0] / size + 1), dpi=110)
    x0, y0 = off
    ax.imshow(rgb, extent=[x0 - 0.5, x0 + h.shape[1] - 0.5, y0 + h.shape[0] - 0.5, y0 - 0.5])
    for g in floors:
        ax.fill(*(np.asarray(g.exterior.coords) + off).T, color="#999999", alpha=0.5, lw=0)
    for g, w, *_ in ways:
        ax.plot(*(g + off).T, color="#a67c52", lw=1.6)
    for k in town["lanes"]:
        ax.plot(*flat(k).T, color="#5b3a8c", lw=1.8)
    for k in town["stairs"]:
        ax.plot(*flat(k).T, color="#d81b60", lw=2.5)
    for w in town["lane_walls"]:
        ax.plot(*(np.array(w["bottom_unreal_cm"])[:, :2] / 100).T, color="#333333", lw=1.4)
    for q in banks:
        ax.fill(*(np.vstack([q["rows"][0][:, :2], q["rows"][-1][::-1, :2]]) + off).T, color="#8d9a4a", alpha=0.8, lw=0)
    for b in layout["buildings"]:
        ax.fill(*(np.asarray(b["shape"].exterior.coords) + off).T, color={"walled": "#d9985f", "cave": "#b98a5f", "yard": "#e6c15a", "small": "#3f7fbf", "none": "#bbbbbb", "gate": "#3f7fbf", "shore": "#6d7fa8", "slope": "#b98a5f"}[b["kind"]], alpha=0.6, lw=0)
        c = b["shape"].centroid
        ax.text(c.x + x0, c.y + y0, b["code"], fontsize=7, ha="center", va="center")
    ax.set(title=f"{layout['area']}: buildings (orange), open plots (yellow), small things (blue), new paths (purple), walls (black)", aspect="equal")
    fig.tight_layout()
    fig.savefig(RENDERS / f"stage{21 if name.endswith('_homes') else 20}_{name}.png")
    plt.close(fig)
