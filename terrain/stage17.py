"""Stage 17: walk every way.

The field lanes come out of Stages 12 and 14 in thousands of short pieces, some
side by side, some a step apart, lying on whatever ground is there. This stage
makes them into ways a person can walk, then walks all of them, with the roads
and the town paths, and fails if anything is still wrong.

1. Lanes: strands that run together become one line, pieces are joined end to
   end, corners rounded, and loose ends within reach carried on to the next way.
2. Ground: a level bed under every lane and town footpath, with the bumps taken
   out and the climb evened out. Where the hill is too steep even so, the way
   becomes a flight of steps.
3. Clearing: walls, trees, stones and field edges move back off every way. A
   wall that crosses one gets an opening.
4. Checks: slope, bumps, sideways lean, water, things in the way, loose ends,
   and whether all of it is one network.

Outputs: changes heightmap.png and .r16, roads.json, plots/*, towns/*.json and
the heights in every file that places things on the ground.
Checks: renders/stage17_report.json and renders/stage17_*.png.
"""

import csv
import json

import numpy as np
import rasterio.features as rio
import shapely
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LightSource
from PIL import Image
from scipy import ndimage, sparse
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import substring
from skimage.measure import label
from skimage.morphology import skeletonize

from .common import OUTPUT, RENDERS, load_params
from .edges import load_playable
from .stage12 import lines_of
from .stage13 import along, dense, even_out, read, sample, soften, write
from .stage5 import decode, encode

HILL_TOWNS = ("gamla", "arbel_village")
FINE = 0.5                                                             # metres per pixel when strands are merged


# --- 1. One clean line for every lane -----------------------------------------

def trace(thin):
    """Split a one-pixel skeleton into lines that run from junction to junction."""
    ys, xs = np.nonzero(thin)
    number = np.full(np.add(thin.shape, 2), -1, np.int32)
    number[ys + 1, xs + 1] = np.arange(len(ys))
    beside = [[] for _ in ys]
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
        n = number[ys + 1 + dy, xs + 1 + dx]
        if dy and dx:                                                  # no shortcut across a corner that is already joined
            n = np.where((number[ys + 1 + dy, xs + 1] >= 0) | (number[ys + 1, xs + 1 + dx] >= 0), -1, n)
        for i in np.flatnonzero(n >= 0):
            beside[i].append(int(n[i]))
    at = np.column_stack([xs, ys]) * FINE
    done, lines = set(), []

    def follow(a, b):
        way = [a, b]
        done.add((a, b))
        while len(beside[way[-1]]) == 2:
            nxt = [q for q in beside[way[-1]] if q != way[-2]]
            if not nxt or way[-1] == a:
                break
            way.append(nxt[0])
        done.add((way[-1], way[-2]))
        lines.append(way)

    for a in range(len(ys)):
        if len(beside[a]) != 2:
            for b in beside[a]:
                if (a, b) not in done:
                    follow(a, b)
    seen = {q for w in lines for q in w}
    for a in range(len(ys)):                                           # closed rings with no junction
        if a not in seen and len(beside[a]) == 2:
            follow(a, beside[a][0])
            seen.update(lines[-1])
    return [at[w] for w in lines]


def joined(lines):
    """Merge lines end to end wherever only two meet."""
    whole = shapely.line_merge(shapely.MultiLineString([LineString(g) for g in lines if len(g) > 1]))
    return [np.asarray(g.coords) for g in getattr(whole, "geoms", [whole])]


def ends_of(lines):
    """How many lines meet at each end point."""
    count = {}
    for g in lines:
        for p in (g[0], g[-1]):
            k = (round(float(p[0]), 2), round(float(p[1]), 2))
            count[k] = count.get(k, 0) + 1
    return lambda p: count.get((round(float(p[0]), 2), round(float(p[1]), 2)), 0)


def clean_lanes(old, fixed, walls, shape, cfg):
    """One line per lane. `fixed` are the roads and town paths: (line, width)."""
    strands = shapely.union_all([g.buffer(cfg["merge_m"]) for g in old])
    beds = shapely.union_all([g.buffer(w / 2) for g, w in fixed])
    img = rio.rasterize([(strands, 1)], out_shape=(shape[0] * 2, shape[1] * 2), transform=(FINE, 0, -FINE / 2, 0, FINE, -FINE / 2)).astype(bool)
    holes = label(~img, connectivity=1)
    size = np.bincount(holes.ravel())
    size[0] = size.max()
    img |= size[holes] < cfg["smallest_loop_m2"] / FINE ** 2           # two strands with a sliver between them are one lane
    img &= ~rio.rasterize([(beds, 1)], out_shape=img.shape, transform=(FINE, 0, -FINE / 2, 0, FINE, -FINE / 2)).astype(bool)
    lines = trace(skeletonize(img))

    # short whiskers are left over from the thinning, not lanes
    for _ in range(3):
        n = ends_of(lines)
        lines = joined([g for g in lines if not ((n(g[0]) == 1) != (n(g[-1]) == 1) and LineString(g).length < cfg["whisker_m"])])

    n = ends_of(lines)
    rounded = []
    for g in lines:
        q = soften(dense(np.column_stack([g, np.zeros(len(g))]))[:, :2], cfg["round_m"])
        rounded.append(q)
    lines = rounded

    # Thinning stops short of the real end. Carry loose ends back out to it, and on to any way within reach
    old_ends = np.array([p for g in old for p in (g.coords[0], g.coords[-1])])
    ways = [g for g, _ in fixed]
    road_tree = shapely.STRtree(ways)
    lane_shapes = [LineString(g) for g in lines]
    lane_tree = shapely.STRtree(lane_shapes)
    wall_tree = shapely.STRtree(walls)
    end_tree = cKDTree(old_ends)
    links = 0
    for i, g in enumerate(lines):
        for end in (0, -1):
            if n(g[end]) != 1 and len(g) > 1:
                continue
            p = Point(g[end])
            j = road_tree.nearest(p)
            gap, w = ways[j].distance(p), fixed[j][1]
            to = None
            if gap < w / 2 + cfg["reach_m"]:
                to = np.array(shapely.shortest_line(ways[j], p).coords[0])
            else:
                cand = [(lane_shapes[k].distance(p), k) for k in lane_tree.query(p.buffer(cfg["reach_m"])) if k != i]
                if cand and 0 < min(cand)[0] < cfg["reach_m"]:
                    to = np.array(shapely.shortest_line(lane_shapes[min(cand)[1]], p).coords[0])
            if to is not None:
                link = LineString([to, p])
                if gap > w / 2 + 2 and len(wall_tree.query(link, "crosses")):
                    to = None
                else:
                    links += 1
            if to is None:
                d, k = end_tree.query(g[end])
                if 0.3 < d < cfg["merge_m"] + 1:
                    to = old_ends[k]
            if to is not None and np.hypot(*(to - g[end])) > 0.05:
                g = np.vstack([to, g]) if end == 0 else np.vstack([g, to])
        lines[i] = g
    return [g for g in lines if LineString(g).length > 1], links


def network(lines, widths, slack=0.4):
    """Which connected part each line belongs to."""
    shapes = [LineString(g) for g in lines]
    tree = shapely.STRtree(shapes)
    a, b = tree.query([s.buffer(w / 2 + 2) for s, w in zip(shapes, widths)])
    ok = [i < j and shapes[i].distance(shapes[j]) <= max(widths[i], widths[j]) / 2 + slack for i, j in zip(a, b)]
    a, b = a[ok], b[ok]
    return connected_components(sparse.coo_matrix((np.ones(len(a)), (a, b)), shape=(len(shapes),) * 2), directed=False)[1]


def join_parts(lines, fixed):
    """Link any part of the network that stands alone to the nearest way."""
    added = 0
    while True:
        every = [np.asarray(g.coords)[:, :2] for g, _ in fixed] + lines
        part = network(every, [w for _, w in fixed] + [2.0] * len(lines))
        rest = np.flatnonzero(part != part[0])
        if not len(rest):
            return lines, added
        mine = part == part[rest[0]]
        link = shapely.shortest_line(shapely.MultiLineString([LineString(every[i]) for i in np.flatnonzero(mine)]),
                                     shapely.MultiLineString([LineString(every[i]) for i in np.flatnonzero(~mine)]))
        lines.append(np.asarray(shapely.segmentize(link, 0.5).coords))
        added += 1


def stop_at_edge(lines, fixed, belt):
    """End the lanes where the boulders and thorn close the map, and drop what lies beyond."""
    belt_tree = shapely.STRtree(belt)
    whole, cut = [], []
    for g in lines:
        near = belt_tree.query(LineString(g), "intersects")
        if len(near):
            rest = LineString(g).difference(shapely.union_all([belt[i] for i in near]))
            cut += [np.asarray(q.coords) for q in getattr(rest, "geoms", [rest]) if q.length > 1]
        else:
            whole.append(g)
    every = [np.asarray(g.coords)[:, :2] for g, _ in fixed] + whole + cut
    part = network(every, [w for _, w in fixed] + [2.0] * (len(whole) + len(cut)))
    first = len(fixed) + len(whole)
    return whole + [g for g, k in zip(cut, part[first:]) if k == part[0]]


def drop_doubles(lines, fixed, cfg):
    """Leave out short lanes that only run beside another way and that nothing depends on."""
    lines = sorted(lines, key=lambda g: -LineString(g).length)
    widths = [w for _, w in fixed]
    roads = [np.asarray(g.coords)[:, :2] for g, _ in fixed]
    parts = len(set(network(roads + lines, widths + [2.0] * len(lines))))
    for i in range(len(lines) - 1, -1, -1):
        g = LineString(lines[i])
        if g.length > cfg["double_m"]:
            break
        rest = lines[:i] + lines[i + 1:]
        others = shapely.union_all([o for o, _ in fixed if o.distance(g) < 5] + [LineString(o) for o in rest if LineString(o).distance(g) < 5])
        if others.is_empty or max(others.distance(Point(p)) for p in lines[i]) > cfg["beside_m"]:
            continue
        if len(set(network(roads + rest, widths + [2.0] * len(rest)))) <= parts:
            lines = rest
    return lines


# --- 2. The ground under them -------------------------------------------------

def heights(lines, h, fixed_z, cfg):
    """Even, joined-up surface heights for every lane, as [x, y, z] lines."""
    lines = [dense(np.column_stack([g, np.zeros(len(g))])) for g in lines]
    first = np.concatenate([[0], np.cumsum([len(g) for g in lines])])
    xy = np.vstack(lines)[:, :2]
    raw = np.concatenate([soften(sample(h, g[:, :2]), cfg["even_m"]) for g in lines])
    on_road = np.isfinite(fixed_z)
    raw[on_road] = fixed_z[on_road]

    # points along each line, plus a link wherever two lanes meet
    n = len(xy)
    here = np.setdiff1d(np.arange(n), first[1:] - 1)
    a, b = here, here + 1
    d = np.maximum(np.hypot(*(xy[a] - xy[b]).T), 1e-3)
    ends = np.concatenate([first[:-1], first[1:] - 1])
    tree = cKDTree(xy)
    ma, mb = [], []
    for e, close in zip(ends, tree.query_ball_point(xy[ends], 0.6)):
        for q in close:
            if abs(q - e) > 3:
                ma.append(e)
                mb.append(q)
    a, b, d = np.concatenate([a, ma]).astype(int), np.concatenate([b, mb]).astype(int), np.concatenate([d, np.full(len(ma), 1e-3)])

    def envelope(z, keep):
        """The highest line under z that never climbs faster than the grade."""
        low = z[keep].min() - 1
        k = np.flatnonzero(keep)
        g = sparse.csr_matrix((np.concatenate([d * cfg["max_grade"], z[k] - low]), (np.concatenate([a, np.full(len(k), n)]), np.concatenate([b, k]))), shape=(n + 1,) * 2)
        g = g.maximum(g.T)
        return dijkstra(g, directed=False, indices=n)[:n] + low

    every = np.ones(n, bool)
    z = (envelope(raw, every) - envelope(-raw, every)) / 2
    if on_road.any():                                                  # the roads keep their own height
        z = np.clip(z, -envelope(-raw, on_road), envelope(raw, on_road))
    ground = sample(h, xy)
    z = np.where(on_road, raw, np.clip(z, ground - cfg["deepest_m"], ground + cfg["deepest_m"]))
    out = [np.column_stack([xy[p:q], z[p:q]]) for p, q in zip(first[:-1], first[1:])]
    for g, p, q in zip(out, first[:-1], first[1:]):
        free = ~on_road[p:q]
        g[free, 2] = soften(g[:, 2], 1.0)[free]
    return out


def beds(h, lines, half, keep, cfg):
    """Lay all the lanes at once. Where two are close, the nearer one counts."""
    pts = np.vstack(lines)
    rows, cols = np.rint(pts[:, 1]).astype(int), np.rint(pts[:, 0]).astype(int)
    mark = np.ones(h.shape, bool)
    ok = (rows >= 0) & (rows < h.shape[0]) & (cols >= 0) & (cols < h.shape[1])
    mark[rows[ok], cols[ok]] = False
    r, c = np.nonzero((ndimage.distance_transform_edt(mark) <= half + cfg["verge_m"] + 1) & ~keep)
    d, k = cKDTree(pts[:, :2]).query(np.column_stack([c, r]), k=4)
    w = 1 / (d + 0.05) ** 4                                            # blend the heights of the points beside each cell
    z = (pts[k, 2] * w).sum(1) / w.sum(1)
    out = d[:, 0] - half
    old = h[r, c]
    t = np.clip((out - cfg["flat_m"]) / (cfg["verge_m"] - cfg["flat_m"]), 0, 1)
    new = z + (old - z) * t * t * (3 - 2 * t)
    h[r, c] = np.where(out <= cfg["verge_m"], new, old)


def faulty(h, g, w, limit, built, cfg):
    """Where a walker on one way climbs too steeply, stumbles or leans."""
    q, climb, bump, lean = walk(h, np.column_stack([g, np.zeros(len(g))]), w, built)
    return (climb > limit + 0.02) | (bump > cfg["bump_m"]) | (lean > cfg["lean"])


def mend(h, ways, fixed, built, cfg):
    """Smooth the ground across a way wherever a walker would still lean, stumble or climb too
    steeply, mostly where two ways of different heights meet. `ways` are (line, width, steepest climb)."""
    bed = strips([dense(np.column_stack([g, np.zeros(len(g))])) for g, _, _ in ways], [w / 2 for _, w, _ in ways], 0.5)
    bed = rio.rasterize([(b, 1) for b in bed], out_shape=h.shape, transform=(1, 0, -0.5, 0, 1, -0.5)).astype(bool) & ~fixed
    sound = [LineString(g).buffer(w / 2 + 0.5) for g, w, limit in ways if limit < 1 and not faulty(h, g, w, limit, built, cfg).any()]
    free = bed & ~rio.rasterize([(b, 1) for b in sound], out_shape=h.shape, transform=(1, 0, -0.5, 0, 1, -0.5)).astype(bool)    # a road with nothing wrong stays as it is
    for turn in range(cfg["mend_turns"]):
        bad, set_to = [], []
        for g, w, limit in ways:
            if len(dense(np.column_stack([g, np.zeros(len(g))]))) < 4:
                continue
            q, climb, bump, lean = walk(h, np.column_stack([g, np.zeros(len(g))]), w, built)
            if turn % 5 == 4 and (climb > limit).any():                # share a climb that is still too steep out along the way
                line = np.column_stack([q, sample(h, q)])
                evened = even_out(line.copy(), 0.95 * limit)
                set_to.append(evened[np.abs(evened[:, 2] - line[:, 2]) > 0.02])
            bad.append(q[(climb > limit) | (bump > 0.9 * cfg["bump_m"]) | (lean > 0.9 * cfg["lean"])])
        bad = np.rint(np.vstack(bad)).astype(int)
        if not len(bad):
            break
        spot = np.zeros(h.shape, bool)
        spot[bad[:, 1].clip(0, h.shape[0] - 1), bad[:, 0].clip(0, h.shape[1] - 1)] = True
        far = ndimage.distance_transform_edt(~spot)
        weight = ndimage.gaussian_filter(bed.astype(float), 1.2)
        level = ndimage.gaussian_filter(np.where(bed, h, 0), 1.2) / np.maximum(weight, 1e-6)
        share = np.clip(1 - (far - 3) / 3, 0, 1) * free
        h += (level - h) * share
        set_to = np.vstack(set_to) if set_to else np.empty((0, 3))
        if len(set_to):
            r, c = np.nonzero(free & (far < 8))
            d, k = cKDTree(set_to[:, :2]).query(np.column_stack([c, r]))
            h[r, c] += (set_to[k, 2] - h[r, c]) * np.clip(1.6 - d / 2, 0, 1)
    return turn


# --- 3. Everything else gives way ---------------------------------------------

def push_off(xy, tree, near_xy, room):
    """Move points straight back from the nearest way until they stand `room` metres off it."""
    d, k = tree.query(xy)
    out = xy.astype(float).copy()
    need = d < room[k]
    away = xy[need] - near_xy[k[need]]
    out[need] = near_xy[k[need]] + away / np.maximum(d[need], 1e-6)[:, None] * room[k[need]][:, None]
    return out, need & (d > 0.05)


def strips(ways, half, extra, chunk=40):
    """The ground each way takes up, in short pieces, which are quick to cut with."""
    return np.array([LineString(g[i:i + chunk + 1, :2]).buffer(w + extra, quad_segs=3)
                     for g, w in zip(ways, half) for i in range(0, len(g) - 1, chunk)], object)


def clear_walls(walls, ways, half, cfg):
    """Fences step back from the ways, and every wall that crosses one is opened."""
    parts = strips(ways, half, cfg["wall_gap_m"] - 0.1)
    tree = shapely.STRtree(parts)
    pts = np.vstack([g[:, :2] for g in ways])
    room = np.concatenate([np.full(len(g), w + cfg["wall_gap_m"]) for g, w in zip(ways, half)])
    at = cKDTree(pts)
    out, moved, opened = [], 0, 0
    for w in walls:
        line = np.asarray(w["points_unreal_cm"], float) / 100
        g = LineString(line[:, :2])
        near_ = tree.query(g, "intersects")
        if not len(near_):
            out.append(w)
            continue
        tops = np.asarray(w["top_unreal_z_cm"], float) / 100 if "top_unreal_z_cm" in w else np.zeros(len(line))
        full = np.column_stack([line, tops])
        s = along(full)
        t = np.unique(np.concatenate([s, np.arange(0, s[-1], 1.0)]))
        full = np.column_stack([np.interp(t, s, full[:, i]) for i in range(4)])
        if w["kind"] != "terrace_wall":
            full[:, :2], _ = push_off(full[:, :2], at, pts, room)
        g = LineString(full[:, :2])
        s = along(full)
        near_ = tree.query(g, "intersects")                            # it may have stepped back onto another way
        left = shapely.difference(g, shapely.union_all(parts[near_]))
        pieces = [p for p in lines_of(left) if p.length > 1] if not left.is_empty else []
        if len(pieces) == 1 and pieces[0].length > g.length - 0.3:
            moved += 1
        else:
            opened += 1
        for p in pieces:
            q = np.asarray(shapely.simplify(p, 0.05).coords)
            u = np.array([g.project(Point(v)) for v in q])
            z, top = np.interp(u, s, full[:, 2]), np.interp(u, s, full[:, 3])
            new = {**w, "points_unreal_cm": [[round(x * 100), round(y * 100), round(v * 100)] for (x, y), v in zip(q, z)]}
            if "top_unreal_z_cm" in w:
                new["top_unreal_z_cm"] = [round(v * 100) for v in top]
            out.append(new)
    return out, moved, opened


def shift(node, dh, points=False):
    """Add the change in the ground to the Z of every [x, y, z] kept under a key that ends in unreal_cm."""
    if isinstance(node, dict):
        return {k: shift(v, dh, k.endswith("unreal_cm")) for k, v in node.items()}
    if isinstance(node, list):
        if points and len(node) == 3 and all(isinstance(v, (int, float)) for v in node):
            z = node[2] + 100 * float(dh[min(max(round(node[1] / 100), 0), dh.shape[0] - 1), min(max(round(node[0] / 100), 0), dh.shape[1] - 1)])
            return [node[0], node[1], round(z) if isinstance(node[2], int) else round(z, 1)]
        return [shift(v, dh, points) for v in node]
    return node


# --- 4. The walk --------------------------------------------------------------

def walk(h, line, width, built=None):
    """What a walker meets every half metre: climb, bump and sideways lean. `built` marks town floors and the walls beside them."""
    q = dense(line)[:, :2]
    z = sample(h, q)
    d = np.gradient(q, axis=0)
    d /= np.maximum(np.hypot(*d.T), 1e-9)[:, None]
    side = np.column_stack([-d[:, 1], d[:, 0]])
    k = min(4, len(z) - 1)
    climb = np.zeros(len(z))
    a = np.abs(z[k:] - z[:-k]) / (k * FINE)
    climb[k // 2:k // 2 + len(a)] = a
    w = max(width / 2 - 0.4, 0.4)
    lean = np.abs(sample(h, q + side * w) - sample(h, q - side * w)) / (2 * w)
    lean[:5] = lean[-5:] = 0                                           # the last steps are on the way it joins, which has its own climb
    a = np.clip(np.arange(len(q)) - 4, 0, None)
    b = np.clip(np.arange(len(q)) + 4, None, len(q) - 1)
    lean[(d[a] * d[b]).sum(1) < 0.7] *= 0.6                            # the inside of a climbing bend is always steeper than the outside
    if built is not None:                                              # a house or its wall fills the ground there
        lean[(sample(built, q + side * w) > 0) | (sample(built, q - side * w) > 0)] = 0
    bump = np.abs(z - soften(z, 1.5))
    return q, climb, bump, lean


def town_floors(shape, towns=HILL_TOWNS):
    """1 where a building of the hill towns stands, with a metre round it for its walls."""
    floors = [Polygon(np.array(f["corners_unreal_cm"])[:, :2] / 100).buffer(1) for t in towns
              for b in read(f"towns/{t}.json")["buildings"] if b["ground_is_level"] and b["type"] not in ("open square", "water") for f in b["floors"]]
    return rio.rasterize([(f, 1) for f in floors], out_shape=shape, transform=(1, 0, -0.5, 0, 1, -0.5)).astype(float)


def simple(line):
    """Fewer points for the file: at most 5 m apart, and never more than 5 cm off the line."""
    g = shapely.segmentize(shapely.simplify(LineString(line[:, :2]), 0.05), 5)
    return np.asarray(g.coords)


def cm(xy, z):
    return [[round(float(x) * 100), round(float(y) * 100), round(float(v) * 100)] for (x, y), v in zip(xy, z)]


def run():
    params = load_params()
    cfg = params["stage17"]
    imp = read("import_settings.json")
    scale, loc = imp["scale"]["z"], imp["location_cm"]["z"]
    before = decode(np.asarray(Image.open(OUTPUT / "heightmap.png")), scale, loc).astype(float)
    h = before.copy()
    lake = np.asarray(Image.open(OUTPUT / "lake_mask.png")) > 127
    water = np.asarray(Image.open(OUTPUT / "river_mask.png")) > 127
    roads = read("roads.json")
    files = {n: read(f"plots/{n}.json") for n in ("plots", "walls", "lanes", "features")}
    if files["lanes"].get("walked"):
        raise SystemExit("The lanes are already done. Run Stages 12 to 16 first to start again")
    towns = {n: read(f"towns/{n}.json") for n in ("gamla", "arbel_village")}
    flat = lambda q: np.asarray(q["points_unreal_cm"], float)[:, :2] / 100  # noqa: E731

    road_ways = [(r["name"], flat(r), r["width_m"], r["kind"]) for r in roads["roads"]]
    streets, stairs, footpaths = [], [], []
    for n, t in towns.items():
        for k in t["lanes"]:
            (footpaths if k["name"] in cfg["footpaths"] else streets).append((k["name"], flat(k), k["width_m"], k, n))
        stairs += [(k["name"], flat(k), k["width_m"], k, n) for k in t["stairs"]]

    # 1. Lanes
    old = [LineString(flat(q)) for q in files["lanes"]["lanes"] if q["length_m"] > 0.05]
    fixed = [(LineString(g), w) for _, g, w, *_ in road_ways + streets + footpaths + stairs]
    walls = [LineString(flat(w)) for w in files["walls"]["walls"] if w["kind"] == "terrace_wall"]
    lines, links = clean_lanes(old, fixed, walls, h.shape, cfg)
    with open(OUTPUT / "edge/obstacles.csv", encoding="utf-8") as f:
        belt = [Point(float(q["X"]) / 100, float(q["Y"]) / 100).buffer(float(q["Radius"]) / 100 + 1.5) for q in csv.DictReader(f) if q["Core"] == "1"]
    lines = stop_at_edge(lines, fixed, belt)
    belt_tree = shapely.STRtree(belt)
    # a gate that opens on a lane needs one within a step or two
    near_by = [*map(LineString, lines), *(g for g, _ in fixed)]
    tree = shapely.STRtree(near_by)
    for p in files["plots"]["plots"]:
        if p["gate_opens_to"] == "lane":
            gate = Point(np.array(p["gate_unreal_cm"][:2]) / 100)
            i = tree.nearest(gate)
            link = shapely.shortest_line(gate, near_by[i])
            if link.length > cfg["gate_reach_m"] and not len(belt_tree.query(link, "intersects")):
                lines.append(np.asarray(link.coords))
    lines, parts = join_parts(lines, fixed)
    lines = joined(drop_doubles(lines, fixed, cfg))

    # 2. Ground. Nothing here may touch water, a road, a floor, or the slopes that close the east edge
    keep = ndimage.binary_dilation(lake | water, iterations=1)
    keep |= rio.rasterize([(LineString(g).buffer(w / 2), 1) for _, g, w, *_ in road_ways + streets], out_shape=h.shape, transform=(1, 0, -0.5, 0, 1, -0.5)).astype(bool)
    floors = [Polygon(np.array(f["corners_unreal_cm"])[:, :2] / 100) for t in towns.values() for b in t["buildings"] if b["ground_is_level"] for f in b["floors"]]
    keep |= rio.rasterize([(f.buffer(1), 1) for f in floors], out_shape=h.shape, transform=(1, 0, -0.5, 0, 1, -0.5)).astype(bool)
    rim = ndimage.distance_transform_edt(load_playable()) < cfg["stay_inside_m"]
    rim[:, :params["stage7"]["playable"]["search_from_x_m"]] = False   # only the east edge rests on the shape of the ground
    keep |= rim

    lanes = lines + [g for _, g, *_ in footpaths]
    every = [dense(np.column_stack([g, np.zeros(len(g))]))[:, :2] for g in lanes]
    pts = np.vstack(every)
    fixed_z = np.full(len(pts), np.nan)
    for _, g, w, *_ in road_ways + streets:                             # inside a road's width the lane is the road
        r = dense(np.column_stack([g, np.zeros(len(g))]))[:, :2]
        d, k = cKDTree(r).query(pts, distance_upper_bound=w / 2 + 0.3)
        hit = np.isfinite(d)
        fixed_z[hit] = sample(h, r[k[hit]])
    shaped = heights(lanes, h, fixed_z, cfg)
    beds(h, shaped, cfg["width_m"] / 2, keep, cfg)
    grade = {k: v["max_grade"] for k, v in params["stage8"]["kinds"].items()}
    built = town_floors(h.shape)
    fixed_ground = lake | water | rim | (built > 0)
    turns = mend(h, [(g, w, grade[k]) for _, g, w, k in road_ways] + [(g, w, 9) for _, g, w, *_ in streets] + [(g[:, :2], cfg["width_m"], 9) for g in shaped], fixed_ground, built, cfg)
    print(f"{len(old)} pieces made into {len(lines)} lanes, {links} ends joined up, {parts} parts linked in")

    values = encode(h, scale, loc)
    Image.fromarray(values).save(OUTPUT / "heightmap.png", optimize=True)
    values.astype("<u2").tofile(OUTPUT / "heightmap.r16")
    h = decode(np.asarray(Image.open(OUTPUT / "heightmap.png")), scale, loc).astype(float)
    dh = h - before

    # Where the hill is too steep even so, build steps
    flights, plain = [], []
    for i, g in enumerate(shaped):
        q, climb, _, _ = walk(h, g, cfg["width_m"])
        steep = ndimage.binary_closing(np.pad(climb > cfg["steps_from_grade"], 8), iterations=6)[8:-8]
        steep = ndimage.binary_dilation(steep, iterations=2)
        cut = np.flatnonzero(np.diff(np.r_[False, steep, False].astype(int)))
        flights += [(i, q[a:b]) for a, b in zip(cut[::2], cut[1::2]) if b - a > 2]
        cut = np.flatnonzero(np.diff(np.r_[False, ~steep, False].astype(int)))
        plain += [(i, q[max(a - 1, 0):b + 1]) for a, b in zip(cut[::2], cut[1::2]) if min(b + 1, len(q)) - max(a - 1, 0) > 1]

    # 3. Clear the way
    ways = [dense(np.column_stack([g, np.zeros(len(g))])) for _, g, _, _ in road_ways] + shaped
    half = [w / 2 for _, _, w, _ in road_ways] + [cfg["width_m"] / 2] * len(shaped)
    files["walls"]["walls"], moved, opened = clear_walls(files["walls"]["walls"], ways, half, cfg)
    pts = np.vstack([g[:, :2] for g in ways])
    halves = np.concatenate([np.full(len(g), w) for g, w in zip(ways, half)])
    tree = cKDTree(pts)

    with open(OUTPUT / "plots/trees.csv", encoding="utf-8") as f:
        trees = list(csv.DictReader(f))
    xy = np.array([[float(t["X"]), float(t["Y"])] for t in trees]) / 100
    new, hit = push_off(xy, tree, pts, halves + cfg["tree_gap_m"])
    for i in np.flatnonzero(hit):
        trees[i]["X"], trees[i]["Y"] = round(new[i, 0] * 100), round(new[i, 1] * 100)
    for t, z in zip(trees, sample(h, new)):
        t["Z"] = round(float(z) * 100)
    with open(OUTPUT / "plots/trees.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(trees[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(trees)
    trees_moved = int(hit.sum())

    works_moved = len(files["features"]["features"])
    files["features"]["features"] = [q for q in files["features"]["features"] if q["kind"] != "stone_heap" or tree.query(np.array(q["at_unreal_cm"][:2]) / 100)[0] > 1]
    works_moved -= len(files["features"]["features"])                  # heaps in the middle of a lane are left out
    for q in files["features"]["features"]:
        if q["kind"] == "terrace_steps":
            continue
        at = np.array([q["at_unreal_cm"][:2]], float) / 100
        there, hit = push_off(at, tree, pts, halves + q["radius_m"] + 0.4)
        if hit[0]:
            works_moved += 1
            q["at_unreal_cm"] = cm(there, sample(before, there))[0]

    bed = strips(ways, half, 0.1)
    bed_tree = shapely.STRtree(bed)
    trimmed = 0
    ids = np.asarray(Image.open(OUTPUT / "plots/plots_mask.png")).copy()
    for i, p in enumerate(files["plots"]["plots"]):
        ring = np.asarray(p["outline_unreal_cm"], float)[:, :2] / 100
        shape = Polygon(ring, [np.asarray(r, float)[:, :2] / 100 for r in p.get("holes_unreal_cm", [])]).buffer(0)
        hits = bed_tree.query(shape, "intersects")
        if not len(hits):
            continue
        left = shape.difference(shapely.union_all([bed[j] for j in hits])).buffer(-0.2).buffer(0.2)
        left = max(getattr(left, "geoms", [left]), key=lambda g: g.area)
        if left.is_empty or shape.area - left.area < 0.5:
            continue
        trimmed += 1
        left = shapely.simplify(left, 0.05)
        ring = np.asarray(left.exterior.coords)[:-1]
        p["outline_unreal_cm"] = cm(ring, sample(before, ring))
        p.pop("holes_unreal_cm", None)
        if left.interiors:
            p["holes_unreal_cm"] = [cm(np.asarray(r.coords)[:-1], sample(before, np.asarray(r.coords)[:-1])) for r in left.interiors]
        p["size_m2"] = round(left.area)
        gate = np.array(p["gate_unreal_cm"][:2]) / 100
        gate = np.array(left.exterior.interpolate(left.exterior.project(Point(gate))).coords)
        p["gate_unreal_cm"] = cm(gate, sample(before, gate))[0]
    ids[rio.rasterize([(b, 1) for b in bed], out_shape=h.shape, transform=(1, 0, -0.5, 0, 1, -0.5)).astype(bool)] = 0
    Image.fromarray(ids).save(OUTPUT / "plots/plots_mask.png")

    # Write it all, at the new heights
    for n in ("plots", "walls", "features"):
        files[n] = {k: v if k in ("units", "kinds") else shift(v, dh) for k, v in files[n].items()}
    for w in files["walls"]["walls"]:
        if "top_unreal_z_cm" in w:
            w["top_unreal_z_cm"] = [round(max(t + 100 * float(dh[round(p[1] / 100), round(p[0] / 100)]), p[2] + 20)) for t, p in zip(w["top_unreal_z_cm"], w["points_unreal_cm"])]
    entry = lambda kind, g: {"kind": kind, "length_m": round(LineString(g).length, 1), "points_unreal_cm": cm(simple(g), sample(h, simple(g)))}  # noqa: E731
    files["lanes"]["lanes"] = [entry("lane", g) for i, g in plain if i < len(lines)] + [entry("steps", g) for i, g in flights if i < len(lines)]
    files["lanes"]["kinds"] = {"lane": "Beaten earth, level from side to side", "steps": "A flight of rough stone steps, as wide as the lane, where the hill is too steep for a path"}
    files["lanes"]["walked"] = True
    for n, d in files.items():
        write(f"plots/{n}.json", d)
    for t in towns.values():
        t["lanes"] = [k for k in t["lanes"] if k["name"] not in cfg["footpaths"]]
    for steps, group in ((False, plain), (True, flights)):
        for i, g in group:
            if i >= len(lines):
                name, _, _, k, town = footpaths[i - len(lines)]
                towns[town]["stairs" if steps else "lanes"].append({"name": name + (" steps" if steps else ""), "width_m": k["width_m"], "points_unreal_cm": cm(simple(g), sample(h, simple(g)))})
    for n, t in towns.items():
        t["lane_walls"] = [shift(w, dh) for w in t["lane_walls"]]
        write(f"towns/{n}.json", t, 1)
    for r in roads["roads"]:
        xy = np.asarray(r["points_game_m"])[:, :2]
        z = sample(h, xy)
        r["points_game_m"] = [[round(float(x), 2), round(float(y), 2), round(float(v), 3)] for (x, y), v in zip(xy, z)]
        r["points_unreal_cm"] = [[round(float(x) * 100, 1), round(float(y) * 100, 1), round(float(v) * 100, 1)] for (x, y), v in zip(xy, z)]
        r["ground_m"] = [round(float(v), 3) for v in z]
    write("roads.json", roads, 1)
    d = read("locations.json")
    for q in d["places"]:
        z = float(sample(h, [q["game_x_m"], q["game_y_m"]])[0])
        q["ground_height_m"], q["unreal_z_cm"] = round(z, 3), round(z * 100, 1)
    write("locations.json", d, 2)
    write("farmland.json", shift(read("farmland.json"), dh))
    write("settings.json", shift(read("settings.json"), dh), 1)
    with open(OUTPUT / "edge/obstacles.csv", encoding="utf-8") as f:
        edge = list(csv.DictReader(f))
    xy = np.array([[float(q["X"]), float(q["Y"])] for q in edge]) / 100
    radius = np.array([float(q["Radius"]) / 100 for q in edge])
    d, k = tree.query(xy)
    loose = np.array([q["Core"] == "0" for q in edge])
    slide = np.hypot(*(xy - road_ways[[r[0] for r in road_ways].index("Gorge road")][1][-1]).T) < 40
    drop = loose & ~slide & (d < halves[k] + radius + 0.2)             # loose stones on a way; the ones that close a gap stay
    for q, z in zip(edge, sample(h, xy)):
        q["Z"] = round(float(z) * 100)
    edge = [q for q, gone in zip(edge, drop) if not gone]
    with open(OUTPUT / "edge/obstacles.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(edge[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(edge)

    report = {"lane_pieces_before": len(old), "lanes_now": len(files["lanes"]["lanes"]), "ends_joined_up": links, "parts_linked_in": parts,
              "walls_moved_back": moved, "walls_opened": opened, "trees_moved": trees_moved, "farm_works_moved": works_moved, "plots_trimmed": trimmed,
              "mending_rounds": turns, "ground_changed_m2": int((np.abs(dh) > 0.02).sum()), "most_cut_m": round(float(-dh.min()), 2), "most_filled_m": round(float(dh.max()), 2)}
    report["walk"] = check(h, lake | water, cfg, params)
    report["ok"] = report["walk"]["ok"]
    with open(RENDERS / "stage17_report.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))
    render(h, lake, dh)
    if not report["ok"]:
        raise SystemExit("Stage 17 check failed: see renders/stage17_report.json")


def every_way(towns=HILL_TOWNS):
    """Every way in the finished files: name, kind, width, line in game metres."""
    flat = lambda q: np.asarray(q["points_unreal_cm"], float)[:, :2] / 100  # noqa: E731
    out = [(r["name"], r["kind"], r["width_m"], flat(r)) for r in read("roads.json")["roads"]]
    for t in towns:
        d = read(f"towns/{t}.json")
        out += [(f"{d['town']}: {k['name']}", "town path", k["width_m"], flat(k)) for k in d["lanes"]]
        out += [(f"{d['town']}: {k['name']}", "steps", k["width_m"], flat(k)) for k in d["stairs"]]
    return out + [(f"Lane {i}", "steps" if k["kind"] == "steps" else "lane", 2.0, flat(k)) for i, k in enumerate(read("plots/lanes.json")["lanes"], 1)]


def check(h, wet, cfg, params, towns=HILL_TOWNS):
    """Walk all of it, from the finished files."""
    ways = every_way(towns)
    limit = {k: v["max_grade"] for k, v in params["stage8"]["kinds"].items()} | {"lane": cfg["steps_from_grade"], "town path": cfg["steps_from_grade"], "steps": 9}
    fords = [np.array(x["at_game_m"]) for v in read("rivers.json")["rivers"] for x in v["crossings"]]
    total, faults, built = {}, [], town_floors(h.shape, towns)
    for name, kind, width, g in ways:
        if LineString(g).length < 1.5:
            total.setdefault(kind, {"ways": 0, "length_m": 0})["ways"] += 1
            continue
        q, climb, bump, lean = walk(h, np.column_stack([g, np.zeros(len(g))]), width, built)
        t = total.setdefault(kind, {"ways": 0, "length_m": 0})
        t["ways"] += 1
        t["length_m"] += len(q) * FINE
        cells = np.clip(np.rint(q).astype(int), 0, [h.shape[1] - 1, h.shape[0] - 1])
        in_water = wet[cells[:, 1], cells[:, 0]]
        for f in fords:
            in_water &= np.hypot(*(q - f).T) > 20
        for what, bad in (("too steep", climb > limit[kind] + 0.02), ("bump", (bump > cfg["bump_m"]) & (kind != "steps")), ("leans", (lean > cfg["lean"]) & (kind != "steps")), ("in water", in_water)):
            t[what + "_m"] = t.get(what + "_m", 0) + bad.sum() * FINE
            if bad.sum() * FINE >= 2:
                value = {"too steep": climb, "bump": bump, "leans": lean, "in water": in_water}[what]
                i = int(np.where(bad, value, -1).argmax())
                faults.append([what, name, [round(float(v)) for v in q[i]], round(float(value[i]), 2)])
    # things standing on a way
    shapes = [LineString(g) for *_, g in ways]
    widths = [w for _, _, w, _ in ways]
    tree = shapely.STRtree(shapes)
    things = []
    with open(OUTPUT / "plots/trees.csv", encoding="utf-8") as f:
        things += [("tree", Point(float(t["X"]) / 100, float(t["Y"]) / 100).buffer(0.3)) for t in csv.DictReader(f)]
    with open(OUTPUT / "edge/obstacles.csv", encoding="utf-8") as f:
        things += [("boulder or thorn", Point(float(t["X"]) / 100, float(t["Y"]) / 100).buffer(float(t["Radius"]) / 100)) for t in csv.DictReader(f)]
    things += [(q["kind"], Point(np.array(q["at_unreal_cm"][:2]) / 100).buffer(q["radius_m"])) for q in read("plots/features.json")["features"] if q["kind"] != "terrace_steps"]
    things += [(w["kind"], LineString(np.array(w["points_unreal_cm"])[:, :2] / 100).buffer(0.35)) for w in read("plots/walls.json")["walls"]]
    for t in towns:
        things += [("building " + b["code"] + " in " + t, Polygon(np.array(f["corners_unreal_cm"])[:, :2] / 100)) for b in read(f"towns/{t}.json")["buildings"] if b["type"] not in ("open square", "water", "shore", "camp", "gate") for f in b["floors"]]
    doors = {"building " + b["code"] + " in " + t: Point(np.array(b["street_door_unreal_cm"][:2]) / 100) for t in towns for b in read(f"towns/{t}.json")["buildings"] if "street_door_unreal_cm" in b}
    a, b = tree.query([s for _, s in things], "dwithin", 3)
    blocked = {}
    for i, j in zip(a, b):
        if ways[j][0] == "Gorge road" and things[i][0] == "boulder or thorn":
            continue                                                   # the rockslide is meant to be there
        way = shapes[j]
        if things[i][0].startswith("building ") and ways[j][0].endswith(f": {things[i][0].split()[1]} steps"):
            continue                                                   # its own steps go up on to it
        if things[i][0] in doors:                                      # a path may run up to the door it leads to
            last = [doors[things[i][0]].distance(Point(way.coords[end])) < 4 for end in (0, -1)]
            if way.length <= 1.2 + last[0] + last[1] and any(last):
                continue
            way = substring(way, float(last[0]), way.length - last[1])
        depth = widths[j] / 2 - way.distance(things[i][1])
        if depth > (0.6 if things[i][0].startswith("building") else 0.15):    # a house corner may stand on the edge of a street
            blocked[things[i][0], ways[j][1]] = blocked.get((things[i][0], ways[j][1]), 0) + 1
            at = things[i][1].centroid
            faults.append(["blocked by " + things[i][0], ways[j][0], [round(at.x), round(at.y)], round(depth, 2)])
    yards = [np.array(f["corners_unreal_cm"] + f["corners_unreal_cm"][:1])[:, :2] / 100 for t in towns for b in read(f"towns/{t}.json")["buildings"] if b["type"] == "open plot" for f in b["floors"]]
    part = network([g for *_, g in ways] + yards, widths + [2.0] * len(yards), 0.6)[:len(ways)]      # you can walk across a threshing floor
    apart = np.flatnonzero(part != part[0])
    faults += [["not joined to the rest", ways[i][0], [round(float(v)) for v in ways[i][3][0]], 0] for i in apart]
    return {"ways": {k: {a: round(float(b)) for a, b in v.items()} for k, v in total.items()}, "total_km": round(sum(v["length_m"] for v in total.values()) / 1000, 1),
            "faults": faults[:400], "fault_count": len(faults), "ok": not faults}


def render(h, lake, dh):
    colours = {"main": "#b03a2e", "road": "#c0561f", "track": "#8e5a2a", "lane": "#7a6a3a", "town path": "#5b3a8c", "steps": "#d81b60"}
    ways = every_way()
    shade = LightSource(315, 40).hillshade(h[::2, ::2], vert_exag=1.2, dx=2, dy=2)
    rgb = np.array([0.93, 0.89, 0.78]) * (0.45 + 0.55 * shade)[..., None]
    rgb[lake[::2, ::2]] = [0.62, 0.77, 0.87]
    fig, ax = plt.subplots(figsize=(18, 15.4), dpi=130)
    ax.imshow(rgb, extent=[0, h.shape[1], h.shape[0], 0])
    for k, c in colours.items():
        mine = [g for _, kind, _, g in ways if kind == k]
        ax.add_collection(LineCollection(mine, colors=c, lw={"main": 3, "road": 2.4, "track": 1.8, "lane": 0.7}.get(k, 1.4), label=f"{k} ({sum(LineString(g).length for g in mine) / 1000:.1f} km)"))
    ax.legend(loc="lower right", fontsize=13)
    ax.set(xlim=(0, h.shape[1]), ylim=(h.shape[0], 0), title="Every road, lane, path and flight of steps", xlabel="game metres east", ylabel="game metres south")
    fig.tight_layout()
    fig.savefig(RENDERS / "stage17_every_way.png")
    plt.close(fig)
