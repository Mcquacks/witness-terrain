"""Stage 14: real terraces.

Re-plots every steep farm hillside as hill terraces and steps the ground to
match. Run it after Stage 13, on the heightmap Stage 13 wrote. A hillside is
the plots of one farm area that Stage 12 found steep enough to need terrace
walls, joined together. The plots on gentler ground stay as they were.

1. Paths. A few footpaths climb the hill by the easiest way, joining the
   lanes that reach it from outside, in place of lanes along plot edges.
   Paths and holdings are worked out from the ground, except on the first
   hill (C5), where they were drawn by hand.
2. Holdings. The hill is split into a few farmers' strips running down the
   slope, between boundary walls or paths. Each has its own spacing, so walls do not line up from one strip to
   the next.
3. Walls. Each wall keeps to one height round the hill, wandering a little.
   The spacing is by height, so terraces are narrow where the hill is steep
   and wide where it is gentle. Where the ground is nearly flat, or meets a
   path or the edge of the grove, the step fades away and the wall ends.
4. Ground. Between two walls the ground is nearly level, with a slight fall
   outward. Half the soil is cut from the uphill side and half is fill.
5. Walls, steps up between terraces, plots and trees are written into
   output/plots/ in place of the ones Stage 12 made for these areas.

Checks: renders/stage14_report.json and renders/stage14_*.png.
"""

import csv
import heapq
import json
import multiprocessing

import contourpy
import numpy as np
import shapely
from matplotlib import pyplot as plt
from matplotlib.colors import LightSource
from PIL import Image
from rasterio import features as rio
from scipy import ndimage
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, Polygon, shape as to_shape

from .common import OUTPUT, RENDERS, load_params
from .stage12 import lines_of, smooth
from .stage13 import read, sample, write
from .stage5 import decode, encode
from .stage8 import load_heights


def easiest_way(ground, start, end, used, grade, box, home=None, cell=2):
    """The way from start to end that avoids steep climbs and prefers paths already made."""
    x0, y0 = box[0], box[1]
    g = ground[box[1]:box[3]:cell, box[0]:box[2]:cell]
    away = None if home is None else ~home[box[1]:box[3]:cell, box[0]:box[2]:cell]
    a = tuple(int(round((start[i] - (x0, y0)[i]) / cell)) for i in (1, 0))
    b = tuple(int(round((end[i] - (x0, y0)[i]) / cell)) for i in (1, 0))
    moves = [(i, j) for i in range(-2, 3) for j in range(-2, 3) if (i or j) and max(abs(i), abs(j)) != 0 and not (i % 2 == 0 and j % 2 == 0)]
    best, came, heap = {a: 0.0}, {}, [(0.0, a)]
    while heap:
        d, q = heapq.heappop(heap)
        if q == b:
            break
        if d > best[q]:
            continue
        for i, j in moves:
            n = (q[0] + i, q[1] + j)
            if not (0 <= n[0] < g.shape[0] and 0 <= n[1] < g.shape[1]):
                continue
            run = cell * np.hypot(i, j)
            c = run * (1 + (abs(g[n] - g[q]) / run / grade) ** 2) * (0.3 if n in used and q in used else 1)
            if away is not None and away[n]:
                c *= 8                                          # stay off the neighbours' land
            if d + c < best.get(n, np.inf):
                best[n], came[n] = d + c, q
                heapq.heappush(heap, (d + c, n))
    way = [b]
    while way[-1] != a:
        way.append(came[way[-1]])
    used.update(way)
    return [(x0 + q[1] * cell, y0 + q[0] * cell) for q in way[::-1]]


def soft_noise(shape, scale, rng):
    """Gentle bumps about `scale` cells across, with a spread of 1."""
    n = ndimage.gaussian_filter(rng.standard_normal(shape), scale / 2.5)
    return n / n.std()


def fade(d, start, end):
    t = np.clip((d - start) / (end - start), 0, 1)
    return t * t * (3 - 2 * t)


def find_hills(plots, farm, cfg):
    """The steep hillsides: (area, outline, ids of the plots on it), and a name for each."""
    hills = []
    for name, area in farm.items():
        mine = [p for p in plots if p["area"] == name]
        by_hand = cfg["by_hand"].get(name)
        steep = [p for p in mine if by_hand or p["slope_pct"] >= cfg["steep_pct"]]
        if not steep:
            continue
        shapes = [Polygon(np.array(p["outline_unreal_cm"])[:, :2] / 100).buffer(0) for p in steep]
        whole = shapely.union_all([s.buffer(1.6) for s in shapes]).buffer(-1.6).buffer(-3).buffer(3)
        if by_hand:
            whole = shapely.union_all([Polygon(np.array(p["outer"]) / 100, [np.array(q) / 100 for q in p["holes"]]) for p in area["patches_unreal_cm"]])
            hills.append((name, whole, [p["id"] for p in mine]))
            continue
        tree = shapely.STRtree(shapes)
        for g in sorted(getattr(whole, "geoms", [whole]), key=lambda g: -g.area):
            if g.is_empty or g.area < cfg["smallest_hill_m2"]:
                continue
            g = Polygon(g.exterior, [r for r in g.interiors if Polygon(r).area > 60])
            on = [steep[i]["id"] for i in tree.query(g) if shapes[i].intersection(g).area > 0.5 * shapes[i].area]
            hills.append((name, g, on))
    return hills


def plan_paths(outline, calm, lanes, roads, cfg, box):
    """Paths from every place the lanes outside touch the hill, branching to all parts of it."""
    near = outline.buffer(4)
    lines = [LineString(np.asarray(q["points_unreal_cm"])[:, :2] / 100) for q in lanes] + [LineString(np.asarray(r["points_game_m"])[:, :2]) for r in roads]
    lines = [g for g in lines if g.length]
    touching = shapely.union_all([shapely.difference(g, outline.buffer(-1)) for g in lines if g.intersects(near)])
    contact = shapely.intersection(touching, near)
    inner = outline.buffer(-4)
    inner = outline.buffer(-1) if inner.is_empty else inner
    spots = []
    if contact.is_empty:
        spots.append(shapely.shortest_line(outline.exterior, shapely.union_all(lines)).interpolate(0))
    else:
        for g in getattr(contact, "geoms", [contact]):
            q = shapely.shortest_line(outline.exterior, g).interpolate(0)
            if all(q.distance(o) > cfg["entry_gap_m"] for o in spots):
                spots.append(q)
    x0, y0, x1, y1 = box
    grid = shapely.points(*(v.ravel() for v in np.meshgrid(np.arange(x0, x1, 8.0), np.arange(y0, y1, 8.0))))
    grid = list(grid[shapely.contains(inner, grid)])
    home = rio.rasterize([(outline.buffer(1), 1)], out_shape=calm.shape, transform=(1, 0, -0.5, 0, 1, -0.5)).astype(bool)
    used, paths = set(), []

    def go(end):
        way = easiest_way(calm, (spots[0].x, spots[0].y), (end.x, end.y), used, cfg["path_grade"], box, home)
        way[0], way[-1] = (spots[0].x, spots[0].y), (end.x, end.y)
        if len(way) > 2:
            paths.append(smooth(LineString(way), 4, 2.2))
    for q in spots[1:]:
        go(q)
    while grid:                                                 # then whatever is still far from a path
        have = shapely.union_all(paths) if paths else spots[0]
        d = shapely.distance(np.array(grid, object), have)
        if d.max() < cfg["path_reach_m"]:
            break
        go(grid[int(d.argmax())])
    net = shapely.union_all(paths)                              # each stretch once
    return [g for g in lines_of(net) if g.length > 2] if paths else []


def plan_holdings(outline, base, cfg, rng, box):
    """Boundaries between holdings, running straight up and down the slope."""
    soft = ndimage.gaussian_filter(base[box[1]:box[3], box[0]:box[2]], 7)
    gy, gx = np.gradient(soft)
    room = outline.buffer(-5)
    x0, y0, x1, y1 = box
    lines = []
    for _ in range(int(outline.area / 60) + 20):
        p = np.array([rng.uniform(x0, x1), rng.uniform(y0, y1)])
        if not room.contains(Point(p)) or any(g.distance(Point(p)) < cfg["holding_m"] for g in lines):
            continue
        ends = []
        for way in (1, -1):
            q, part = p.copy(), []
            for _ in range(200):
                i, j = min(max(int(q[1]) - y0, 0), soft.shape[0] - 1), min(max(int(q[0]) - x0, 0), soft.shape[1] - 1)
                g = np.array([gx[i, j], gy[i, j]])
                if np.hypot(*g) < 0.03:
                    break
                q = q + way * 2 * g / np.hypot(*g)
                if not outline.contains(Point(q)) or any(o.distance(Point(q)) < cfg["holding_m"] * 0.35 for o in lines):
                    break
                part.append(q)
            ends.append(part)
        line = [*ends[0][::-1], p, *ends[1]]
        if len(line) > 12:
            lines.append(LineString(line))
    return [g.simplify(1.5) for g in lines]


def terrace(name, outline, cfg, base, ground, lanes, roads, rng):
    """Everything for one hill. Heights are worked out on a grid `fine` times finer than the map."""
    fine = cfg["fine"]
    x0, y0, x1, y1 = (int(v) for v in shapely.bounds(outline.buffer(12)))
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, base.shape[1] - 1), min(y1, base.shape[0] - 1)
    own = cfg["by_hand"].get(name)

    # 1. Paths
    calm = ndimage.gaussian_filter(base, 3)
    gone = set()
    for i, lane in enumerate(lanes):
        g = LineString(np.asarray(lane["points_unreal_cm"])[:, :2] / 100)
        if g.length and g.intersects(outline) and g.intersection(outline.buffer(3)).length > 0.5 * g.length:
            gone.add(i)
    if own:
        used, paths = set(), []
        for start, end in own["paths"]:
            way = easiest_way(calm, start, end, used, cfg["path_grade"], (x0, y0, x1, y1))
            way[0], way[-1] = tuple(start), tuple(end)
            paths.append(smooth(LineString(way), 4, 2.2))
    else:
        paths = plan_paths(outline, calm, [q for i, q in enumerate(lanes) if i not in gone], roads, cfg, (x0, y0, x1, y1))
    ways = shapely.union_all([*paths, *([] if own else [
        shapely.intersection(LineString(np.asarray(q["points_unreal_cm"])[:, :2] / 100), outline)
        for i, q in enumerate(lanes) if i not in gone and LineString(np.asarray(q["points_unreal_cm"])[:, :2] / 100).intersects(outline)])])
    if ways.is_empty:                                            # a small hill worked from the nearest lane or road
        beside = [LineString(np.asarray(q["points_unreal_cm"])[:, :2] / 100) for i, q in enumerate(lanes) if i not in gone] + [LineString(np.asarray(r["points_game_m"])[:, :2]) for r in roads]
        ways = min((g for g in beside if g.length), key=outline.distance)
    room = shapely.union_all([LineString(np.asarray(r["points_game_m"])[:, :2]).buffer(r["width_m"] / 2 + 1) for r in roads])

    # Grid over the hill, cell centres
    step = 1 / fine
    gx = np.arange(x0 - 0.5 + step / 2, x1 + 0.5, step)
    gy = np.arange(y0 - 0.5 + step / 2, y1 + 0.5, step)
    transform = (step, 0, x0 - 0.5, 0, step, y0 - 0.5)
    mesh = np.meshgrid(gy, gx, indexing="ij")
    old = ndimage.map_coordinates(ground, mesh, order=1)
    body = ndimage.map_coordinates(ndimage.gaussian_filter(base, cfg["calm_m"]), mesh, order=1)
    down_y, down_x = np.gradient(ndimage.gaussian_filter(base, 6))
    slope = ndimage.map_coordinates(np.hypot(down_x, down_y) * 100, mesh, order=1)

    def burn(shape_, touched=False):
        return rio.rasterize([(shape_, 1)], out_shape=old.shape, transform=transform, all_touched=touched).astype(bool)

    def distance(mask):
        return ndimage.distance_transform_edt(mask) * step

    inside = burn(shapely.difference(outline, room))
    in_path = burn(ways.buffer(cfg["path_width_m"] / 2))
    to_edge, to_path = distance(inside), distance(~in_path)

    # 2. Holdings: strips down the slope, measured along the contour
    cuts = [smooth(LineString(c), 5, 1.5) for c in (own["holding_lines"] if own else [g.coords for g in plan_holdings(outline, base, cfg, rng, (x0, y0, x1, y1))])]
    cut_area = shapely.union_all([c.buffer(0.3) for c in [*cuts, *paths]])
    holding, count = ndimage.label(inside & ~burn(cut_area, True))
    sizes = ndimage.sum(np.ones_like(old), holding, range(1, count + 1))
    nearest = ndimage.distance_transform_edt(~np.isin(holding, 1 + np.nonzero(sizes > 400 * fine ** 2)[0]), return_distances=False, return_indices=True)
    holding = np.where(inside, holding[tuple(nearest)], 0)

    # 3. Which terrace every cell is on
    wander = cfg["wander_m"] * soft_noise(old.shape, 28 * fine, rng) + 0.25 * cfg["wander_m"] * soft_noise(old.shape, 7 * fine, rng)
    level = body + wander
    band = np.zeros(old.shape, np.int32)
    middle = np.zeros(old.shape)
    rise_here = np.zeros(old.shape)
    part = np.zeros(old.shape)                    # 0 at the lip of a terrace, 1 at the foot of the next wall
    lines = []
    offset = 0
    for k in np.unique(holding[holding > 0]):
        mine = holding == k
        lo, hi = level[mine].min(), level[mine].max()
        gaps = rng.uniform(*cfg["rise_m"], int((hi - lo) / cfg["rise_m"][0]) + 3)
        edges = lo - rng.uniform(0.2, 1) * gaps[0] + np.concatenate([[0], np.cumsum(gaps)])
        i = np.clip(np.searchsorted(edges, level, side="right") - 1, 0, len(edges) - 2)
        band[mine] = i[mine] + 1 + offset
        middle[mine] = ((edges[i] + edges[i + 1]) / 2)[mine]
        rise_here[mine] = (edges[i + 1] - edges[i])[mine]
        part[mine] = ((level - edges[i]) / (edges[i + 1] - edges[i]))[mine]
        offset += len(edges)
        patch = np.where(ndimage.binary_dilation(mine, iterations=2), level, np.nan)
        for e in edges[1:-1]:
            for q in contourpy.contour_generator(gx, gy, patch).lines(e):
                if len(q) > 6:
                    lines.append(LineString(q))

    # 4. The ground
    strength = fade(slope, *cfg["slope_fade_pct"]) * fade(to_edge, 0.5, cfg["edge_fade_m"]) * fade(to_path, 0.3, cfg["path_fade_m"])
    tread = middle - wander + (level - middle) * cfg["tread_fall"]
    new = np.where(inside, old + strength * (tread + cfg["keep_bumps"] * (old - body) - old), old)

    def block(a):
        return a.reshape(len(gy) // fine, fine, len(gx) // fine, fine).mean((1, 3))

    # The map has one point a metre, so a step takes about a metre. Setting it back
    # hides most of that under the wall, not as loose soil at its foot.
    grow = np.maximum(np.hypot(down_x, down_y), 1e-6)
    back = [m - cfg["step_back_m"] * ndimage.map_coordinates(d / grow, mesh, order=1) for m, d in zip(mesh, (down_y, down_x))]
    moved = ndimage.map_coordinates(new - old, [(back[0] - gy[0]) * fine, (back[1] - gx[0]) * fine], order=1, mode="nearest")
    out = ground.copy()
    out[y0:y1 + 1, x0:x1 + 1] += block(np.where(inside, moved, 0))

    # 5. Walls, with the height of the step at every point
    fine_z = lambda xy: ndimage.map_coordinates(new, [(xy[:, 1] - gy[0]) * fine, (xy[:, 0] - gx[0]) * fine], order=0, mode="nearest")  # noqa: E731
    field = shapely.difference(outline, shapely.union_all([room, ways.buffer(cfg["path_width_m"] / 2 + 0.3)]))
    walls = []
    for g in lines:
        for q in lines_of(shapely.intersection(g.simplify(0.15), field)):
            if q.length < 3:
                continue
            t = np.linspace(0, q.length, max(int(q.length / 1.5), 2) + 1)
            xy = shapely.get_coordinates(shapely.line_interpolate_point(q, t))
            xy[1:-1] = (xy[:-2] + 2 * xy[1:-1] + xy[2:]) / 4
            d = np.gradient(xy, axis=0)
            side = np.column_stack([-d[:, 1], d[:, 0]]) / np.maximum(np.hypot(*d.T), 1e-9)[:, None]
            one, two = fine_z(xy + side * 0.45), fine_z(xy - side * 0.45)
            low, high = np.minimum(one, two), np.maximum(one, two)
            uphill = np.sign(np.median(one - two)) or 1
            tall = high - low >= cfg["lowest_wall_m"]
            runs, n = ndimage.label(tall)
            for r in range(1, n + 1):
                w = np.nonzero(runs == r)[0]
                if len(w) >= 4:
                    walls.append({"xy": xy[w], "low": low[w], "high": high[w], "uphill": side[w] * uphill})
    dividers = []
    for c in cuts:
        for q in lines_of(shapely.intersection(c, field)):
            if q.length > 4:
                dividers.append(q)

    # Plots: one per terrace in each holding, cut by the paths
    plots = []
    grid = np.where(inside & ~in_path, band, 0).astype(np.int32)
    parts = {}
    for g, v in rio.shapes(grid, mask=grid > 0, connectivity=4, transform=transform):
        parts.setdefault(int(v), []).append(to_shape(g))
    found = [g for v in parts.values() for g in v if g.area >= cfg["smallest_plot_m2"]]
    found = shapely.coverage_simplify(np.array(found, object), 0.8)
    plots = [g for g in found if g.geom_type == "Polygon"]
    plots.sort(key=lambda g: (round(g.centroid.y / 12), g.centroid.x))

    # Trees: down the middle of each terrace, where roots have the deepest soil
    wall_points = np.concatenate([w["xy"] for w in walls])
    fr = (part > 0.2) & (part < 0.72) & inside & (to_path > 1.8) & (to_edge > 2)
    ys, xs = np.nonzero(fr)
    pick = rng.permutation(len(ys))[:60000]
    xy = np.column_stack([gx[xs[pick]], gy[ys[pick]]])
    order = np.argsort(np.abs(part[ys[pick], xs[pick]] - 0.42) + rng.uniform(0, 0.18, len(pick)))
    xy = xy[order]
    xy = xy[cKDTree(wall_points).query(xy)[0] > cfg["tree_from_wall_m"]]
    placed, cells, gap = [], {}, cfg["tree_gap_m"]
    for q in xy:
        c = tuple((q // gap).astype(int))
        if all(np.hypot(*(q - w)) >= gap for i in (-1, 0, 1) for j in (-1, 0, 1) for w in cells.get((c[0] + i, c[1] + j), ())):
            cells.setdefault(c, []).append(q)
            if rng.random() > 0.05:
                placed.append(q)

    # Steps: stones set in a wall, so people can climb from one terrace to the next
    steps = []
    for w in walls:
        s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(w["xy"], axis=0).T))])
        for t in np.arange(rng.uniform(8, 20), s[-1] - 5, cfg["steps_every_m"]):
            i = int(np.searchsorted(s, t))
            if w["high"][i] - w["low"][i] >= 0.6:
                steps.append((w["xy"][i], w["low"][i], w["high"][i], w["uphill"][i]))
    return {"part": out[y0:y1 + 1, x0:x1 + 1] - ground[y0:y1 + 1, x0:x1 + 1], "outline": outline, "paths": paths, "gone": gone, "walls": walls, "dividers": dividers,
            "plots": plots, "trees": np.array(placed), "steps": steps, "box": (x0, y0, x1, y1), "slope": slope, "to_path": ways, "strength": strength}


# output/README.md: what Stage 12 says about terraces, and what is true once this stage has run
NO_STEPS = "The heightmap has no steps cut in it, so let the wall mesh hide the slope behind it."
WITH_STEPS = ("The steps are cut into the heightmap. `points_unreal_cm` is the foot of the wall and `top_unreal_z_cm` its top at each point; build it 0.8 m thick, "
              "so it covers the short slope behind it. `terrace_steps` in `features.json` are stone steps to set into a wall, climbing toward `uphill_deg`.")

SHARED = {}


def one_hill(k):
    """Work out hill number k, in a process of its own."""
    name, outline, _ = SHARED["hills"][k]
    rng = np.random.default_rng(SHARED["cfg"]["seed"] if name in SHARED["cfg"]["by_hand"] else [SHARED["cfg"]["seed"], k])
    box = shapely.box(*outline.bounds).buffer(30)
    roads = [r for r in SHARED["roads"] if LineString(np.asarray(r["points_game_m"])[:, :2]).intersects(box)] or SHARED["roads"]
    keep = [i for i, g in enumerate(SHARED["lane_lines"]) if g.intersects(box)]
    t = terrace(name, outline, SHARED["cfg"], SHARED["base"], SHARED["ground"], [SHARED["lanes"][i] for i in keep], roads, rng)
    t["gone"] = {keep[i] for i in t["gone"]}
    return t


def cm(x, y, z):
    return [round(float(x) * 100), round(float(y) * 100), round(float(z) * 100)]


def flat(points):
    return LineString(np.asarray(points)[:, :2] / 100)


def mend(files, roads, ground, last_gate_m=4.5):
    """Join up lanes that the new terraces cut, and give every field that lost its lane a way in again."""
    lanes, walls, features = files["lanes"]["lanes"], files["walls"]["walls"], files["features"]["features"]
    plots = files["plots"]["plots"]
    road_lines = [LineString(np.asarray(r["points_game_m"])[:, :2]) for r in roads]

    near = [(w, flat(w["points_unreal_cm"])) for w in walls if w["kind"] != "terrace_wall"]
    fences = shapely.STRtree([g for _, g in near])

    def opening(line):
        """Break any fence the line goes through."""
        room, out = line.buffer(1), []
        hit = {id(near[i][0]) for i in fences.query(line, "intersects")}
        for w in walls:
            if id(w) not in hit:
                out.append(w)
                continue
            g = flat(w["points_unreal_cm"])
            for part in lines_of(shapely.difference(g, room)):
                if part.length > 1:
                    xy = np.asarray(part.coords)
                    out.append({**w, "points_unreal_cm": [cm(x, y, z) for (x, y), z in zip(xy, sample(ground, xy))]})
        walls[:] = out

    links = 0
    while True:
        net = shapely.union_all([flat(q["points_unreal_cm"]).buffer(2.5) for q in lanes] + [g.buffer(2.5) for g in road_lines])
        pieces = sorted(getattr(net, "geoms", [net]), key=lambda g: -g.area)
        if len(pieces) == 1:
            break
        ways = [flat(q["points_unreal_cm"]) for q in lanes] + road_lines
        mine = shapely.union_all([g for g in ways if g.intersects(pieces[-1])])
        rest = shapely.union_all([g for g in ways if not g.intersects(pieces[-1])])
        link = shapely.shortest_line(mine, rest)
        xy = np.asarray(shapely.segmentize(link, 5).coords)
        lanes.append({"kind": "lane", "length_m": round(link.length, 1), "points_unreal_cm": [cm(x, y, z) for (x, y), z in zip(xy, sample(ground, xy))]})
        opening(link)
        for w in walls:                                          # and steps where it meets a terrace wall
            g = flat(w["points_unreal_cm"])
            if w["kind"] == "terrace_wall" and g.intersects(link):
                at = g.intersection(link).centroid
                i = int(np.hypot(*(np.asarray(g.coords) - (at.x, at.y)).T).argmin())
                t = np.asarray(g.interpolate(g.project(at) + 0.5).coords[0]) - np.asarray(g.interpolate(g.project(at) - 0.5).coords[0])
                up = np.array([-t[1], t[0]]) / np.hypot(*t)
                if sample(ground, np.array([at.x, at.y]) + up)[0] < sample(ground, np.array([at.x, at.y]) - up)[0]:
                    up = -up
                low = w["points_unreal_cm"][i][2] / 100
                features.append({"kind": "terrace_steps", "area": w["plots"][0].split("-")[0], "radius_m": 0.8, "at_unreal_cm": cm(at.x, at.y, low),
                                 "climb_m": round(w["height_m"], 2), "uphill_deg": round(float(np.degrees(np.arctan2(up[1], up[0])) % 360))})
        links += 1

    ways = shapely.union_all([flat(q["points_unreal_cm"]) for q in lanes] + road_lines)
    names = {p["id"] for p in plots}
    shapes = [Polygon(np.asarray(p["outline_unreal_cm"])[:, :2] / 100).buffer(0) for p in plots]
    lost = {i for i, p in enumerate(plots) if (p["gate_opens_to"] == "lane" and ways.distance(Point(np.array(p["gate_unreal_cm"][:2]) / 100)) > last_gate_m)
            or ("-" in p["gate_opens_to"] and p["gate_opens_to"] not in names)}
    found, tree = len(lost), shapely.STRtree(shapes)
    while lost:
        change = False
        for i in sorted(lost):
            direct = shapely.shortest_line(shapes[i], ways)
            beside = [j for j in tree.query(shapes[i].buffer(3)) if j != i and j not in lost and shapes[j].distance(shapes[i]) < 3]
            if direct.length < last_gate_m:
                gate, to = direct.interpolate(0), "lane"
            elif beside:                                         # through the neighbour's field with the longest shared side
                j = max(beside, key=lambda j: shapes[i].boundary.intersection(shapes[j].buffer(3)).length)
                shared = shapes[i].boundary.intersection(shapes[j].buffer(3))
                gate, to = shapes[i].boundary.interpolate(shapes[i].boundary.project(shared.centroid)), plots[j]["id"]
            else:
                continue
            opening(LineString([(gate.x - 0.7, gate.y), (gate.x + 0.7, gate.y)]))
            opening(LineString([(gate.x, gate.y - 0.7), (gate.x, gate.y + 0.7)]))
            plots[i].update(gate_unreal_cm=cm(gate.x, gate.y, sample(ground, [gate.x, gate.y])[0]), gate_opens_to=to)
            lost.discard(i)
            change = True
        if not change:                                           # nothing beside it: a short lane of its own
            i = min(lost)
            xy = np.asarray(shapely.segmentize(shapely.shortest_line(shapes[i], ways), 5).coords)
            lanes.append({"kind": "lane", "length_m": round(LineString(xy).length, 1), "points_unreal_cm": [cm(x, y, z) for (x, y), z in zip(xy, sample(ground, xy))]})
            opening(LineString(xy))
            ways = shapely.union_all([ways, LineString(xy)])
    return {"lanes_joined_up": links, "fields_given_a_new_gate": found}


def run():
    params = load_params()
    cfg = params["stage14"]
    base = load_heights().astype(float)
    imp = read("import_settings.json")
    scale, loc = imp["scale"]["z"], imp["location_cm"]["z"]
    with open(RENDERS / "stage13_report.json", encoding="utf-8") as f:
        if not json.load(f)["ok"]:
            raise SystemExit("Stage 13 has to pass first")
    ground = decode(np.asarray(Image.open(OUTPUT / "heightmap.png")), scale, loc).astype(float)
    lake = np.asarray(Image.open(OUTPUT / "lake_mask.png")) == 255
    roads = read("roads.json")["roads"]
    farm = {a["id"]: a for a in read("farmland.json")["areas"]}
    files = {n: read(f"plots/{n}.json") for n in ("plots", "walls", "lanes", "features")}
    if any(q["kind"] == "terrace_steps" for q in files["features"]["features"]):
        raise SystemExit("The terraces are already in. Run Stages 12 and 13 first to start again")
    with open(OUTPUT / "plots/trees.csv", encoding="utf-8") as f:
        trees = list(csv.DictReader(f))

    before, report, done = ground.copy(), {}, []
    lanes = files["lanes"]["lanes"]
    hills = find_hills(files["plots"]["plots"], farm, cfg)
    SHARED.update(hills=hills, cfg=cfg, base=base, ground=ground, lanes=lanes, roads=roads,
                  lane_lines=[LineString(np.asarray(q["points_unreal_cm"])[:, :2] / 100) for q in lanes])
    with multiprocessing.get_context("fork").Pool() as pool:
        for k, t in enumerate(pool.imap(one_hill, range(len(hills)))):
            if not t["walls"]:
                continue
            x0, y0, x1, y1 = t["box"]
            ground[y0:y1 + 1, x0:x1 + 1] += t["part"]
            done.append((hills[k][0], hills[k][2], t))
    gone = set().union(*(t["gone"] for _, _, t in done))
    files["lanes"]["lanes"] = [q for i, q in enumerate(lanes) if i not in gone]
    print(f"{len(done)} hills")

    values = encode(ground, scale, loc)
    Image.fromarray(values).save(OUTPUT / "heightmap.png", optimize=True)
    values.astype("<u2").tofile(OUTPUT / "heightmap.r16")
    ground = decode(np.asarray(Image.open(OUTPUT / "heightmap.png")), scale, loc).astype(float)

    kinds = files["walls"]["kinds"]
    kinds["terrace_wall"] = "Dry stone wall holding up the ground on its uphill side"
    files["features"]["kinds"]["terrace_steps"] = "Four to six long stones set into a terrace wall as steps, 1 m wide"
    now_slope, old_slope = np.hypot(*np.gradient(ground)), np.hypot(*np.gradient(before))
    every_hill = rio.rasterize([(t["outline"], 1) for _, _, t in done], out_shape=ground.shape, transform=(1, 0, -0.5, 0, 1, -0.5)).astype(bool)
    field_slope = np.hypot(*np.gradient(ndimage.gaussian_filter(base, 4))) * 100
    steps_rng = np.random.default_rng(cfg["seed"] + 1)
    old_plots = {p["id"]: p for p in files["plots"]["plots"]}
    all_gone = {q for _, ids, _ in done for q in ids}
    files["plots"]["plots"] = [p for p in files["plots"]["plots"] if p["id"] not in all_gone]
    files["walls"]["walls"] = [w for w in files["walls"]["walls"] if not all(q in all_gone for q in w["plots"])]
    last = {}
    for q in old_plots:
        last[q.split("-")[0]] = max(last.get(q.split("-")[0], 0), int(q.split("-")[1]))
    for name, mine, t in done:
        mine = set(mine)
        first = last[name] + 1 if name not in cfg["by_hand"] else 1
        last[name] = first + len(t["plots"]) - 1
        was = [old_plots[q] for q in mine]
        was_at = cKDTree([np.mean(np.array(p["outline_unreal_cm"])[:, :2], axis=0) / 100 for p in was])
        for i, g in enumerate(t["plots"], first):
            c = g.representative_point()
            ring = np.asarray(g.exterior.coords)[:-1]
            way = shapely.shortest_line(g.exterior, t["to_path"])
            gate = way.interpolate(0)
            long = np.asarray(g.minimum_rotated_rectangle.exterior.coords)
            sides = np.diff(long[:3], axis=0)
            s = sides[np.hypot(*sides.T).argmax()]
            files["plots"]["plots"].append({
                "id": f"{name}-{i:03}", "area": name, "crop": farm[name]["crop"], "use": was[was_at.query([c.x, c.y])[1]]["use"], "size_m2": round(g.area),
                "slope_pct": round(float(sample(field_slope, [c.x, c.y])[0]), 1),
                "row_direction_deg": round(float(np.degrees(np.arctan2(s[1], s[0])) % 180)),
                "gate_unreal_cm": cm(gate.x, gate.y, sample(ground, [gate.x, gate.y])[0]),
                "gate_opens_to": "lane" if way.length < 2.5 else "terrace steps",
                "outline_unreal_cm": [cm(x, y, z) for (x, y), z in zip(ring, sample(ground, ring))],
                **({"holes_unreal_cm": [[cm(x, y, z) for (x, y), z in zip(np.asarray(r.coords)[:-1], sample(ground, np.asarray(r.coords)[:-1]))] for r in g.interiors]} if g.interiors else {})})
        tree = shapely.STRtree(t["plots"])
        label = lambda xy: f"{name}-{int(tree.nearest(Point(xy))) + first:03}"  # noqa: E731
        for w in t["walls"]:
            m = len(w["xy"]) // 2
            ids = sorted({label(w["xy"][m] + s * w["uphill"][m]) for s in (-1, 1)})
            tall = w["high"] - w["low"]
            files["walls"]["walls"].append({
                "kind": "terrace_wall", "height_m": round(float(np.median(tall)) + cfg["coping_m"], 2), "plots": ids,
                "points_unreal_cm": [cm(x, y, z) for (x, y), z in zip(w["xy"], w["low"])],
                "top_unreal_z_cm": [round(float(z + cfg["coping_m"]) * 100) for z in w["high"]]})
        for g in t["dividers"]:
            xy = np.asarray(shapely.segmentize(g, 2).coords)
            files["walls"]["walls"].append({"kind": "stone_fence", "height_m": 0.9, "plots": [label(xy[len(xy) // 2])],
                                            "points_unreal_cm": [cm(x, y, z) for (x, y), z in zip(xy, sample(ground, xy))]})
        for g in t["paths"]:
            xy = np.asarray(shapely.segmentize(g, 5).coords)
            files["lanes"]["lanes"].append({"kind": "lane", "length_m": round(g.length, 1), "points_unreal_cm": [cm(x, y, z) for (x, y), z in zip(xy, sample(ground, xy))]})
        near_wall = cKDTree(np.concatenate([w["xy"] for w in t["walls"]]))
        path_near = t["to_path"]
        near_hill = t["outline"].buffer(2)
        shapely.prepare(near_hill)
        files["features"]["features"] = [q for q in files["features"]["features"] if q["area"] != name or not near_hill.contains(Point(np.array(q["at_unreal_cm"][:2]) / 100)) or (
            near_wall.query(np.array(q["at_unreal_cm"][:2]) / 100)[0] > q["radius_m"] + 0.8 and path_near.distance(Point(np.array(q["at_unreal_cm"][:2]) / 100)) > q["radius_m"] + 1.2)]
        for xy, low, high, up in t["steps"]:
            files["features"]["features"].append({"kind": "terrace_steps", "area": name, "radius_m": 0.8, "at_unreal_cm": cm(*xy, low),
                                                  "climb_m": round(float(high - low), 2), "uphill_deg": round(float(np.degrees(np.arctan2(up[1], up[0])) % 360))})
        if farm[name]["crop"] == "olive":
            heaps = [q for q in files["features"]["features"] if q["area"] == name and q["kind"] != "terrace_steps"]
            t["trees"] = np.array([q for q in t["trees"] if all(np.hypot(*(q - np.array(s["at_unreal_cm"][:2]) / 100)) > s["radius_m"] + 2 for s in heaps)]).reshape(-1, 2)
            trees = [r for r in trees if r["Plot"] not in mine]
            for q in t["trees"]:
                trees.append({"Name": "", "Kind": "fig" if steps_rng.random() < 0.06 else "olive", "X": round(q[0] * 100), "Y": round(q[1] * 100), "Z": "",
                              "Scale": round(float(np.clip(steps_rng.normal(1, 0.18), 0.6, 1.5)), 2), "Yaw": round(float(steps_rng.uniform(0, 360))), "Plot": label(q)})
        else:                                                   # other crops keep the few trees they had, clear of the new walls and paths
            keep, spots = [], []
            for r in trees:
                if r["Plot"] in mine:
                    q = np.array([float(r["X"]), float(r["Y"])]) / 100
                    if near_wall.query(q)[0] < cfg["tree_from_wall_m"] or path_near.distance(Point(q)) < 1.8:
                        continue
                    r["Plot"], r["Z"] = label(q), ""
                    spots.append(q)
                keep.append(r)
            trees, t["trees"] = keep, np.array(spots).reshape(-1, 2)

        # Checks on the ground as written
        x0, y0, x1, y1 = t["box"]
        box = np.s_[max(y0 - 2, 0):y1 + 3, max(x0 - 2, 0):x1 + 3]
        change = (ground - before)[box]
        others = every_hill[box]
        hill = rio.rasterize([(t["outline"], 1)], out_shape=change.shape, transform=(1, 0, box[1].start - 0.5, 0, 1, box[0].start - 0.5)).astype(bool)
        steps_on_map = []
        for w in t["walls"]:
            up = sample(ground, w["xy"] + 1.0 * w["uphill"]) - sample(ground, w["xy"] - 1.0 * w["uphill"])
            steps_on_map.append(np.median(up) / np.median(w["high"] - w["low"]))
        tall = np.concatenate([w["high"] - w["low"] for w in t["walls"]])
        grade = [abs(np.diff(sample(ground, np.asarray(shapely.segmentize(g, 4).coords)))) / 4 * 100 for g in t["paths"]]
        tread = now_slope[box][hill] * 100
        tree_steep = now_slope[np.rint(t["trees"][:, 1]).astype(int), np.rint(t["trees"][:, 0]).astype(int)] * 100
        key = name if name not in report else f"{name} ({sum(k.split(' ')[0] == name for k in report) + 1})"
        report[key] = {
            "size_m2": round(t["outline"].area),
            "plots": len(t["plots"]), "walls": len(t["walls"]), "wall_length_m": round(sum(LineString(w["xy"]).length for w in t["walls"])),
            "wall_height_m": {k: round(float(np.percentile(tall, q)), 2) for k, q in (("low", 5), ("middle", 50), ("high", 95), ("highest", 100))},
            "steps": len(t["steps"]), "trees": len(t["trees"]), "most_cut_m": round(float(-change[hill].min()), 2), "most_filled_m": round(float(change[hill].max()), 2),
            "soil_moved_net_m3": round(float(change[hill].sum())), "changed_outside_the_hill_m2": int((np.abs(change) > 0.02)[~hill & ~others].sum()),
            "middle_slope_before_pct": round(float(np.median(old_slope[box][hill]) * 100), 1), "middle_slope_now_pct": round(float(np.median(tread)), 1),
            "slope_under_trees_pct": round(float(np.median(tree_steep)), 1) if len(tree_steep) else None, "share_of_step_kept_within_1_m": round(float(np.median(steps_on_map)), 2),
            "path_steepness_pct_p95": round(float(np.percentile(np.concatenate(grade), 95)), 1) if grade else None, "lanes_replaced": len(t["gone"])}
        t["change_ok"] = bool((change[lake[box]] == 0).all()) and report[key]["changed_outside_the_hill_m2"] < 300
    report["mended"] = mend(files, roads, ground)
    for i, r in enumerate(trees, 1):
        r["Name"] = f"Tree_{i:05}"
        if r["Z"] == "":
            r["Z"] = round(float(sample(ground, [int(r["X"]) / 100, int(r["Y"]) / 100])[0]) * 100)
    for n, d in files.items():
        write(f"plots/{n}.json", d)
    with open(OUTPUT / "plots/trees.csv", "w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, list(trees[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(trees)
    ids = rio.rasterize([(Polygon(np.array(p["outline_unreal_cm"])[:, :2] / 100, [np.array(q)[:, :2] / 100 for q in p.get("holes_unreal_cm", [])]), i)
                         for i, p in enumerate(files["plots"]["plots"], 1)], out_shape=ground.shape, transform=(1, 0, -0.5, 0, 1, -0.5), fill=0, dtype="uint16")
    Image.fromarray(ids).save(OUTPUT / "plots/plots_mask.png")
    readme = OUTPUT / "README.md"
    text = readme.read_text(encoding="utf-8")
    readme.write_text(text.replace(NO_STEPS, WITH_STEPS), encoding="utf-8")
    report["ok"] = all(t["change_ok"] for _, _, t in done)
    with open(RENDERS / "stage14_report.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))
    for name, _, t in done:
        if name in cfg["pictures"]:
            render(name, farm[name]["name"], t, before, ground, roads)
            cfg["pictures"].remove(name)
    render_all(done, ground, lake, roads)
    if not report["ok"]:
        raise SystemExit("Stage 14 check failed: see renders/stage14_report.json")


def render_all(done, ground, lake, roads):
    """Every terraced hillside on one map."""
    fig, ax = plt.subplots(figsize=(13, 18), dpi=120)
    part = np.s_[:, :2400]
    shade = LightSource(315, 40).hillshade(ground[part], vert_exag=1.5)
    rgb = np.array([0.86, 0.81, 0.68]) * (0.4 + 0.6 * shade)[..., None]
    rgb[lake[part]] = [0.62, 0.77, 0.87]
    ax.imshow(rgb)
    for _, _, t in done:
        for w in t["walls"]:
            ax.plot(*w["xy"].T, color="#7a2e1d", lw=0.5)
    for r in roads:
        ax.plot(*np.asarray(r["points_game_m"])[:, :2].T, color="#6b4a2f", lw=1.6)
    ax.set(xlim=(0, 2400), ylim=(ground.shape[0], 0), title="Terrace walls (red) on every steep farm hillside", xlabel="game metres east", ylabel="game metres south")
    fig.savefig(RENDERS / "stage14_terraces.png", bbox_inches="tight")
    plt.close(fig)


def render(name, title, t, before, ground, roads):
    x0, y0, x1, y1 = t["box"]
    box = np.s_[y0:y1, x0:x1]
    fig, axes = plt.subplots(1, 2, figsize=(17, 8.2 * (y1 - y0) / (x1 - x0) + 1.4), dpi=110)
    for ax, h, label in zip(axes, (before, ground), ("before", "after")):
        shade = LightSource(315, 40).hillshade(h[box], vert_exag=1.5)
        ax.imshow(np.array([0.86, 0.81, 0.68]) * (0.4 + 0.6 * shade)[..., None], extent=[x0, x1, y1, y0], interpolation="bilinear")
        for r in roads:
            ax.plot(*np.asarray(r["points_game_m"])[:, :2].T, color="#6b4a2f", lw=5)
        ax.set(xlim=(x0, x1), ylim=(y1, y0), title=label, xlabel="game metres east", ylabel="game metres south")
    ax = axes[1]
    for w in t["walls"]:
        ax.plot(*w["xy"].T, color="#2f2f2f", lw=1.6)
    for g in t["dividers"]:
        ax.plot(*np.asarray(g.coords).T, color="#8a4b2d", lw=1.4)
    for g in t["paths"]:
        ax.plot(*np.asarray(g.coords).T, color="#fff3d6", lw=3)
    ax.scatter(*t["trees"].T, s=26, color="#5f7a34", zorder=3)
    ax.scatter(*np.array([s[0] for s in t["steps"]]).T, s=14, marker="s", color="#c0392b", zorder=4)
    fig.suptitle(f"{title}: walls (black), field boundaries (brown), paths (cream), steps (red), trees (green)", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(RENDERS / f"stage14_{name}.png")
    plt.close(fig)
