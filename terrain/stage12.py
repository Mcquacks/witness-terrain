"""Stage 12: every field plotted.

Divides Stage 9's farm areas into plots, with the walls, terraces, lanes,
gates, trees and farm works that go with them, all at fixed positions, so
that nothing is left to lay out in Unreal. Nothing in the heightmap changes.

1. Each area is packed with plots of the size its crop and slope call for.
   They are long and lie along the contour. The steeper the ground, the
   narrower the plot, so that on steep ground each plot is one terrace.
2. Plots are gathered into groups of a few, with a lane round each group.
   Scraps too small to farm join the neighbour they share most edge with.
3. Every separate net of lanes is joined to the nearest road by the easiest
   way over the ground, along plot edges where it has to cross a field.
4. Every edge gets a wall that fits: a terrace wall where the ground steps
   down, a stone fence where animals or thieves are a worry, a low line of
   cleared stones between grain plots on stony ground, or an earth bank on
   the plains.
5. Every plot gets a way in: a gate on a lane if it touches one, otherwise a
   gap in the wall it shares with a neighbour.
6. Threshing floors, winepresses, watchtowers and stone heaps are placed, and
   every orchard and olive tree gets a position.

Outputs (output/plots/; Unreal cm = game m * 100, Z from the heightmap):
plots.json, walls.json, lanes.json, features.json, trees.csv, plots_mask.png
"""

import csv
import json
from collections import defaultdict

import numpy as np
import shapely
from PIL import Image
from rasterio import features as rio
from scipy import ndimage, sparse
from scipy.sparse.csgraph import connected_components, dijkstra
from shapely import STRtree
from shapely.geometry import LineString, Point, Polygon, shape as to_shape
from shapely.ops import linemerge, unary_union

from .common import OUTPUT, RENDERS, load_params
from .stage8 import load_heights
from .stage9 import near_lines

FOLDER = OUTPUT / "plots"


def pack(cells, angle, size, rng, rounds=5):
    """Split a True/False patch into plots. `size` gives (length, width) at a point.

    Each plot starts from a point and takes the ground nearest to it, measured
    along and across the contour. A few rounds of moving every point to the
    middle of its plot evens them out."""
    ys, xs = np.nonzero(cells)
    where = np.column_stack([xs, ys]).astype(float)
    length, width = size
    want = 1 / (length[ys, xs] * width[ys, xs])
    n = max(1, round(want.sum()))
    pts = where[rng.choice(len(where), n, replace=False, p=want / want.sum())]
    label = np.zeros(cells.shape, np.int32)
    for _ in range(rounds):
        best = np.full(cells.shape, np.inf, np.float32)
        label[:] = 0
        for i, (px, py) in enumerate(pts, 1):
            iy, ix = int(round(py)), int(round(px))
            iy, ix = min(max(iy, 0), cells.shape[0] - 1), min(max(ix, 0), cells.shape[1] - 1)
            a, b, t = length[iy, ix], width[iy, ix], angle[iy, ix]
            r = int(a * 1.8) + 3
            sy, sx = slice(max(iy - r, 0), iy + r + 1), slice(max(ix - r, 0), ix + r + 1)
            yy, xx = np.meshgrid(np.arange(sy.start, min(sy.stop, cells.shape[0])), np.arange(sx.start, min(sx.stop, cells.shape[1])), indexing="ij")
            u = ((xx - px) * np.cos(t) + (yy - py) * np.sin(t)) / a
            v = (-(xx - px) * np.sin(t) + (yy - py) * np.cos(t)) / b
            d = (np.abs(u) ** 5 + np.abs(v) ** 5).astype(np.float32)
            old = best[yy[0, 0]:yy[-1, 0] + 1, xx[0, 0]:xx[0, -1] + 1]
            lab = label[yy[0, 0]:yy[-1, 0] + 1, xx[0, 0]:xx[0, -1] + 1]
            closer = d < old
            old[closer] = d[closer]
            lab[closer] = i
        label[~cells] = 0
        gone = cells & (label == 0)
        if gone.any():
            iy, ix = ndimage.distance_transform_edt(label == 0, return_distances=False, return_indices=True)
            label[gone] = label[iy[gone], ix[gone]]
        flat = label[ys, xs]
        count = np.bincount(flat, minlength=n + 1)
        cx, cy = np.bincount(flat, xs, n + 1), np.bincount(flat, ys, n + 1)
        ok = count[1:] > 0
        pts = np.column_stack([cx[1:][ok] / count[1:][ok], cy[1:][ok] / count[1:][ok]])
        n = len(pts)
    return label


def join_scraps(label, smallest):
    """Make every plot one piece, and give pieces below their smallest size to a neighbour."""
    out, n = np.zeros(label.shape, np.int32), 0
    for i, box in enumerate(ndimage.find_objects(label), 1):
        if box is None:
            continue
        pieces, k = ndimage.label(label[box] == i)
        out[box][pieces > 0] = pieces[pieces > 0] + n
        n += k
    for _ in range(6):
        size = np.bincount(out.ravel())
        floor = np.zeros(len(size))
        floor[out.ravel()] = smallest.ravel()
        small = (size > 0) & (size < floor)
        small[0] = False
        if not small.any():
            break
        pairs = []
        for a, b in ((out[1:], out[:-1]), (out[:, 1:], out[:, :-1])):
            touch = (a != b) & (a > 0) & (b > 0)
            pairs += [np.column_stack([a[touch], b[touch]]), np.column_stack([b[touch], a[touch]])]
        pairs = np.vstack(pairs)
        pairs = pairs[small[pairs[:, 0]]]
        if not len(pairs):
            break
        both, times = np.unique(pairs, axis=0, return_counts=True)
        target = np.arange(len(size))
        for (a, b), _ in sorted(zip(map(tuple, both), times), key=lambda p: p[1]):
            target[a] = b
        for a in np.nonzero(small)[0]:                 # two scraps may not swap places
            if target[target[a]] == a:
                target[max(a, target[a])] = max(a, target[a])
        out = target[out]
    return out


def lines_of(geometry):
    """The separate lines in any geometry, joined end to end where possible."""
    if geometry.is_empty:
        return []
    parts = [g for g in getattr(geometry, "geoms", [geometry]) if g.geom_type in ("LineString", "LinearRing") and g.length > 0]
    if not parts:
        return []
    merged = linemerge(parts) if len(parts) > 1 else parts[0]
    return list(getattr(merged, "geoms", [merged]))


def ways_to_road(h, slope, lake, blocked, edge, inside, starts, roads, cfg, cell=3):
    """The easiest way from each start to a road, as rows of [x, y]. None if there is none."""
    ny, nx = h.shape[0] // cell, h.shape[1] // cell
    cut = (slice(0, ny * cell), slice(0, nx * cell))

    def coarse(m, how):
        return how(m[cut].reshape(ny, cell, nx, cell), axis=(1, 3))
    cost = 1 + (coarse(slope, np.mean) / cfg["lane_slope_pct"]) ** 2
    cost = np.where(coarse(inside, np.mean) > 0.5, cost * np.where(coarse(edge, np.max), 1.6, 9), cost)
    wall = coarse(lake | blocked, np.max)
    cost = np.where(wall, 400, cost)
    index = np.arange(ny * nx).reshape(ny, nx)
    rows, cols, vals = [], [], []
    for dy, dx, far in ((0, 1, 1), (1, 0, 1), (1, 1, 1.414), (1, -1, 1.414)):
        a = (slice(0, ny - dy), slice(max(-dx, 0), nx - max(dx, 0)))
        b = (slice(dy, ny), slice(max(dx, 0), nx + min(dx, 0)))
        rows.append(index[a].ravel())
        cols.append(index[b].ravel())
        vals.append(((cost[a] + cost[b]) / 2 * far * cell).ravel())
    graph = sparse.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(ny * nx,) * 2).tocsr()
    goals = np.unique([index[min(int(y) // cell, ny - 1), min(int(x) // cell, nx - 1)] for x, y in roads])
    dist, back, _ = dijkstra(graph, directed=False, indices=goals, return_predecessors=True, min_only=True)
    out = []
    for points in starts:
        cells = [index[min(max(int(y) // cell, 0), ny - 1), min(max(int(x) // cell, 0), nx - 1)] for x, y in points]
        at = min(cells, key=lambda c: dist[c])
        if not np.isfinite(dist[at]):
            out.append(None)
            continue
        first = points[cells.index(at)]
        way = [first]
        while back[at] >= 0:
            at = back[at]
            way.append(((at % nx + 0.5) * cell, (at // nx + 0.5) * cell))
        out.append(way)
    return out


def smooth(line, step=4, sigma=1.5):
    """A line with its corners eased, ends kept."""
    if line.length < 3 * step:
        return line
    n = int(line.length // step) + 1
    pts = np.array([line.interpolate(t, normalized=True).coords[0] for t in np.linspace(0, 1, n)])
    soft = ndimage.gaussian_filter1d(pts, sigma, axis=0, mode="nearest")
    soft[0], soft[-1] = pts[0], pts[-1]
    return LineString(soft).simplify(0.3)


def run():
    params = load_params()
    cfg = params["stage12"]
    farm = json.loads((OUTPUT / "farmland.json").read_text(encoding="utf-8"))
    roads = json.loads((OUTPUT / "roads.json").read_text(encoding="utf-8"))["roads"]
    rivers = json.loads((OUTPUT / "rivers.json").read_text(encoding="utf-8"))["rivers"]
    rng = np.random.default_rng(cfg["seed"])
    h = load_heights().astype(np.float32)
    lake = np.asarray(Image.open(OUTPUT / "lake_mask.png")) > 127
    setting = np.asarray(Image.open(OUTPUT / "settings_mask.png"))
    gy, gx = np.gradient(ndimage.gaussian_filter(h, 4))
    slope = np.hypot(gx, gy) * 100
    wy, wx = np.gradient(ndimage.gaussian_filter(h, cfg["contour_sigma_m"]))
    along = np.arctan2(wx, -wy).astype(np.float32)     # direction of the contour, in game axes

    def z(x, y):
        return ndimage.map_coordinates(h, [np.atleast_1d(y), np.atleast_1d(x)], order=1, mode="nearest")

    def xyz(line, step=None):
        g = shapely.segmentize(line, step) if step else line
        pts = np.asarray(g.coords)[:, :2]
        return [[round(float(x), 2), round(float(y), 2), round(float(v), 2)] for (x, y), v in zip(pts, z(pts[:, 0], pts[:, 1]))]

    # 1-2. Pack every area, then join the scraps
    areas = [a for a in farm["areas"] if a["crop"] != "pasture"]
    label = np.zeros(h.shape, np.int32)
    area_at = np.zeros(h.shape, np.int16)
    smallest = np.zeros(h.shape, np.float32)
    top = 0
    for k, a in enumerate(areas, 1):
        shapes = [Polygon(p["outer"], p["holes"]).buffer(0) for p in a["patches_game_m"]]
        inside = rio.rasterize([(s, 1) for s in shapes], out_shape=h.shape, transform=(1, 0, -0.5, 0, 1, -0.5), fill=0).astype(bool)
        inside &= (area_at == 0) & ~lake
        area_at[inside] = k
        ys, xs = np.nonzero(inside)
        box = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
        c = cfg["crops"][a["crop"]]
        s = ndimage.gaussian_filter(slope[box], 6)
        width = np.clip(cfg["terrace_step_m"] / np.maximum(s, 1) * 100, c["narrowest_m"], c["width_m"])
        long = np.where(width < c["width_m"] * 0.6, c["length_m"] * 1.15, c["length_m"])
        vary = np.exp(0.18 * ndimage.zoom(rng.standard_normal((s.shape[0] // 40 + 2, s.shape[1] // 40 + 2)), 40, order=1)[:s.shape[0], :s.shape[1]])
        lab = pack(inside[box], along[box], (long * vary, width), rng)
        label[box][lab > 0] = lab[lab > 0] + top
        top += lab.max()
        smallest[box] = np.where(inside[box], np.clip(0.35 * long * width, 25, None), smallest[box])
    label = np.where(area_at > 0, label, 0)
    # areas stay apart: a scrap may only join a plot of its own area
    merged, n0 = np.zeros_like(label), 0
    for k in range(1, len(areas) + 1):
        ys, xs = np.nonzero(area_at == k)
        box = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
        lab = join_scraps(np.where(area_at[box] == k, label[box], 0), smallest[box])
        _, flat = np.unique(lab, return_inverse=True)
        flat = flat.reshape(lab.shape)
        flat = flat if (lab == 0).any() else flat + 1
        merged[box][lab > 0] = flat[lab > 0] + n0
        n0 += flat.max()
    label = merged

    # Outlines without the 1 m stair-steps; neighbours keep exactly the same edge
    found = defaultdict(list)
    for g, v in rio.shapes(label, mask=label > 0, connectivity=4, transform=(1, 0, -0.5, 0, 1, -0.5)):
        found[int(v)].append(to_shape(g))
    ids = sorted(found)
    polys = np.array([max(found[i], key=lambda p: p.area) for i in ids], object)
    polys = shapely.coverage_simplify(polys, cfg["smooth_m"])
    n = len(ids)
    first = np.zeros(label.max() + 1, np.int16)
    first[label.ravel()] = area_at.ravel()
    plot_area = first[ids]
    centres = np.array([p.centroid.coords[0] for p in polys])

    # Groups of plots, with lanes round them
    group = np.zeros(n, int)
    total = 0
    for k, a in enumerate(areas, 1):
        mine = np.nonzero(plot_area == k)[0]
        m = max(1, round(len(mine) / cfg["plots_per_group"]))
        pts = centres[mine]
        size = np.sqrt(sum(polys[i].area for i in mine) / m)
        t = along[np.clip(pts[:, 1].astype(int), 0, h.shape[0] - 1), np.clip(pts[:, 0].astype(int), 0, h.shape[1] - 1)]
        seeds = pts[rng.choice(len(pts), m, replace=False)]
        for _ in range(12):
            d = ((pts[:, None] - seeds[None]) / size)
            near = (d ** 2).sum(-1).argmin(1)
            seeds = np.array([pts[near == j].mean(0) if (near == j).any() else seeds[j] for j in range(m)])
        group[mine] = near + total
        total += m

    tree = STRtree(polys)
    left, right = tree.query(polys, predicate="touches")
    pairs = [(a, b) for a, b in zip(left, right) if a < b and plot_area[a] == plot_area[b]]
    shared = {}
    for a, b in pairs:
        ls = [g for g in lines_of(shapely.intersection(polys[a].boundary, polys[b].boundary)) if g.length >= 1]
        if ls:
            shared[a, b] = ls
    lane_lines = [g for (a, b), ls in shared.items() if group[a] != group[b] for g in ls]
    lanes = lines_of(unary_union(lane_lines)) if lane_lines else []

    # 3. Join every separate net of lanes to a road
    ends = defaultdict(list)
    key = lambda p: (round(p[0], 1), round(p[1], 1))  # noqa: E731
    for i, g in enumerate(lanes):
        for p in (g.coords[0], g.coords[-1]):
            ends[key(p)].append(i)
    r, c = [], []
    for v in ends.values():
        r += v[:-1]
        c += v[1:]
    count, net = connected_components(sparse.coo_matrix((np.ones(len(r)), (r, c)), shape=(len(lanes),) * 2), directed=False) if lanes else (0, [])
    starts = [[p for i in np.nonzero(net == j)[0] for p in lanes[i].coords] for j in range(count)]
    # a patch with no lane inside it starts from its own edge
    touching = defaultdict(set)
    for (a, b), ls in shared.items():
        touching[a].add(b)
        touching[b].add(a)
    adjacency = sparse.coo_matrix((np.ones(len(shared)), tuple(np.array(list(shared)).T)), shape=(n, n))
    patches, patch = connected_components(adjacency, directed=False)
    laned = {patch[a] for (a, b) in shared if group[a] != group[b]}
    for j in range(patches):
        if j not in laned:
            ring = unary_union(list(polys[patch == j])).boundary
            starts.append([tuple(p) for g in lines_of(ring) for p in shapely.segmentize(g, 5).coords])
    edges = rio.rasterize([(p.boundary, 1) for p in polys], out_shape=h.shape, transform=(1, 0, -0.5, 0, 1, -0.5), all_touched=True).astype(bool)
    built = near_lines(h.shape, [([t["at"]], t["radius_m"] - 2) for t in params["stage9"]["keep_out"] if "at" in t]
                       + [([[q[0] / 100, q[1] / 100] for q in v["points_unreal_cm"]], v["width_m"] / 2 + 1) for v in rivers])
    road_points = [q for w in roads for q in shapely.segmentize(LineString([p[:2] for p in w["points_game_m"]]), 2).coords]
    ways = ways_to_road(h, slope, lake, built, edges, area_at > 0, starts, road_points, cfg)
    lost = sum(w is None for w in ways)
    links = [smooth(LineString(w), 3, 1.2) for w in ways if w is not None and len(w) > 1]
    links = [g for g in links if g.length > 1]
    links += [LineString(w["path"]) for w in cfg["works_by_hand"]]
    paths = lines_of(unary_union(links)) if links else []

    # Cut the lanes and paths out of the plots
    half = cfg["lane_width_m"] / 2 + cfg["wall_width_m"] / 2
    ways_all = shapely.union_all(shapely.buffer([*lanes, *links], half, quad_segs=2))   # one by one: the whole net at once needs too much memory
    road_shape = unary_union([LineString([p[:2] for p in w["points_game_m"]]).buffer(w["width_m"] / 2 + 0.5) for w in roads])

    # 6a. Threshing floors, winepresses and towers take their ground before the plots are final
    works, taken = place_works(cfg, areas, polys, plot_area, lanes, links, h, slope, roads, params, rng)
    for w in cfg["works_by_hand"]:                               # places the plan itself fixes
        for x, y in w["at"]:
            taken.append(Point(x, y).buffer(w["radius_m"] + 0.8))
            works.append({"kind": w["kind"], "area": w["area"], "x": x, "y": y, "radius_m": w["radius_m"]})
    cut = shapely.union_all([ways_all, road_shape, *taken])
    shapely.prepare(cut)
    final, keep = [], []
    for i, p in enumerate(polys):
        q = shapely.difference(p, cut) if cut.intersects(p) else p
        parts = [g for g in getattr(q, "geoms", [q]) if g.geom_type == "Polygon" and g.area >= cfg["smallest_plot_m2"]]
        for g in parts:
            final.append(g)
            keep.append(i)
    keep = np.array(keep)

    build_outputs(params, cfg, areas, final, keep, plot_area, lanes, links, works, h, slope, along, setting, rng, xyz, z, roads, lake, lost, shared, cut)


def place_works(cfg, areas, polys, plot_area, lanes, links, h, slope, roads, params, rng):
    """Threshing floors for grain, a press and a tower for vines, a tower for orchards."""
    towns = [Polygon(t["outline"]) for t in params["stage9"]["keep_out"] if "outline" in t]
    near_town = unary_union(towns).buffer(cfg["floor_from_town_m"])
    shapely.prepare(near_town)
    wide = ndimage.gaussian_filter(h, 60, truncate=2.5)
    works, taken = [], []
    all_ways = unary_union([*lanes, *links])
    for k, a in enumerate(areas, 1):
        mine = [polys[i] for i in np.nonzero(plot_area == k)[0]]
        whole = unary_union(mine)
        plan = []
        if a["crop"] == "grain" and a["id"] not in cfg["floor_already_near"]:
            plan += [("threshing_floor", cfg["floor_radius_m"])] * max(1, round(a["size_m2"] / cfg["grain_per_floor_m2"]))
        if a["crop"] == "vine":
            plan += [("winepress", 3.5)] + [("watchtower", 2.5)] * max(1, round(a["size_m2"] / cfg["vines_per_tower_m2"]))
        if a["crop"] == "orchard":
            plan += [("watchtower", 2.5)]
        if not plan:
            continue
        ways = shapely.intersection(all_ways, whole.buffer(12))
        shapely.prepare(whole)
        shapely.prepare(ways)
        rim = whole.boundary
        shapely.prepare(rim)
        spots = [g.interpolate(d) for g in lines_of(ways) for d in np.arange(6, g.length, 8)]
        if not spots:
            spots = [g.interpolate(d) for g in lines_of(whole.boundary) for d in np.arange(6, g.length, 8)]
        used = []
        for kind, radius in plan:
            best = None
            for s in spots:
                for t in (0, 1.57, 3.14, 4.71):
                    x, y = s.x + (radius + 2) * np.cos(t), s.y + (radius + 2) * np.sin(t)
                    p = Point(x, y)
                    iy, ix = int(y), int(x)
                    if not (0 <= iy < h.shape[0] and 0 <= ix < h.shape[1]):
                        continue
                    rise, steep = h[iy, ix] - wide[iy, ix], slope[iy, ix]
                    score = {"threshing_floor": rise - 0.35 * steep, "watchtower": rise - 0.05 * steep, "winepress": -0.5 * rise - 0.1 * steep}[kind]
                    if best is not None and score <= best[0]:
                        continue
                    if not whole.contains(p) or shapely.dwithin(ways, p, radius + 1.2) or shapely.dwithin(rim, p, radius * 0.6):
                        continue
                    if any(u.distance(p) < 90 if kq == kind else u.distance(p) < 25 for kq, u in used):
                        continue
                    if kind == "threshing_floor" and near_town.contains(p):
                        continue
                    best = (score, x, y)
            if best is None:
                print(f"  no room for a {kind} in {a['id']}")
                continue
            p = Point(best[1], best[2])
            used.append((kind, p))
            taken.append(p.buffer(radius + 0.8))
            works.append({"kind": kind, "area": a["id"], "x": best[1], "y": best[2], "radius_m": radius})
    return works, taken


def build_outputs(params, cfg, areas, final, keep, plot_area, lanes, links, works, h, slope, along, setting, rng, xyz, z, roads, lake, lost, packed, cut):
    """Walls, gates, uses and trees for the finished plots, then the files, checks and pictures."""
    n = len(final)
    area_of = plot_area[keep]
    centre = np.array([p.representative_point().coords[0] for p in final])
    iy, ix = np.rint(centre[:, 1]).astype(int), np.rint(centre[:, 0]).astype(int)
    zone, steep, turn = setting[iy, ix], slope[iy, ix], np.degrees(along[iy, ix]) % 180
    stony = np.isin(zone, cfg["stony_settings"])

    # Edges between plots: the edges they shared when packed, less what the lanes and works took
    pieces = defaultdict(list)
    for i, old in enumerate(keep):
        pieces[old].append(i)
    shared = defaultdict(list)
    for (a, b), ls in packed.items():
        for g in ls:
            g = shapely.difference(g, cut) if cut.intersects(g) else g
            for part in lines_of(g):
                if part.length < 1.5:
                    continue
                mid = part.interpolate(0.5, normalized=True)
                one, two = (next((i for i in pieces[q] if final[i].distance(mid) < 0.05), None) for q in (a, b))
                if one is not None and two is not None:
                    shared[one, two].append(part)

    way_line = unary_union([*lanes, *links])
    road_line = unary_union([LineString([p[:2] for p in w["points_game_m"]]) for w in roads])
    half = cfg["lane_width_m"] / 2 + cfg["wall_width_m"] / 2
    on_lane = shapely.union_all(shapely.buffer([*lanes, *links], half + 0.15, quad_segs=2))
    shapely.prepare(on_lane)
    crop_of = [areas[k - 1]["crop"] for k in area_of]

    # Gates: on a lane or road first, then through a neighbour
    gates, reached = {}, set()
    for i, p in enumerate(final):
        side = shapely.intersection(p.exterior, on_lane) if on_lane.intersects(p) else None
        ls = [g for g in lines_of(side) if g.length >= cfg["gate_width_m"] + 1] if side is not None and not side.is_empty else []
        if ls:
            g = max(ls, key=lambda s: s.length)
            gates[i] = (g.interpolate(g.length * rng.uniform(0.3, 0.7)), "lane")
        elif road_line.distance(p) < cfg["road_reach_m"]:
            gates[i] = (shapely.shortest_line(p.exterior, road_line).interpolate(0), "road")
        if i in gates:
            reached.add(i)
    by = defaultdict(list)
    for (a, b), ls in shared.items():
        by[a].append((b, ls))
        by[b].append((a, ls))
    front = sorted(reached)
    while front:
        later = []
        for a in front:
            for b, ls in by[a]:
                g = max(ls, key=lambda s: s.length)
                if b not in reached and g.length >= cfg["gate_width_m"] + 0.5:
                    gates[b] = (g.interpolate(0.5, normalized=True), int(a))
                    reached.add(b)
                    later.append(b)
        front = later
    for i in range(n):                                 # a plot on its own opens toward the nearest way
        if i not in reached:
            gates[i] = (shapely.shortest_line(final[i].exterior, unary_union([way_line, road_line])).interpolate(0), "open ground")
    openings = shapely.union_all([g.buffer(cfg["gate_width_m"] / 2) for g, _ in gates.values()])
    shapely.prepare(openings)

    # Walls
    def kind_of(g, i, j=None):
        """What stands on an edge: a step in the ground first, then what the crop needs."""
        x, y = np.asarray(g.interpolate(0.5, normalized=True).coords[0])
        d = np.asarray(g.coords[-1]) - np.asarray(g.coords[0])
        t = along[min(int(y), h.shape[0] - 1), min(int(x), h.shape[1] - 1)]
        level = abs(np.cos(np.arctan2(d[1], d[0]) - t)) > 0.7
        s = slope[min(int(y), h.shape[0] - 1), min(int(x), h.shape[1] - 1)]
        if s >= cfg["terrace_slope_pct"] and level:
            across = 2 * final[i].area / max(final[i].length, 1) * 1.1
            return "terrace_wall", round(float(np.clip(s / 100 * across * 0.8, 0.5, 1.6)), 2)
        fruit = {"vine", "olive", "orchard", "garden"} & {crop_of[i], crop_of[j] if j is not None else crop_of[i]}
        if fruit and (j is None or crop_of[i] in ("garden", "vine")):
            return "stone_fence", 1.0
        if stony[i] or s >= cfg["terrace_slope_pct"]:
            return ("stone_fence", 1.0) if j is None else ("stone_line", 0.45)
        return "earth_bank", 0.3

    walls = []
    for (a, b), ls in shared.items():
        for g in ls:
            walls.append((g, *kind_of(g, a, b), [a, b]))
    for i, p in enumerate(final):
        rest = p.boundary
        close = [g for _, ls in by[i] for g in ls]
        if close:
            rest = shapely.difference(rest, shapely.union_all(close).buffer(0.06))
        for g in lines_of(rest):
            pieces = [g]
            if g.length > 12:                          # split at corners, so each side gets the right wall
                pts = np.asarray(g.simplify(1.0).coords)
                pieces = [LineString(pts[q:q + 2]) for q in range(len(pts) - 1)]
            run_ = None
            for s in pieces:
                k, tall = kind_of(s, i)
                if run_ and run_[1] == k:
                    run_[0].extend(s.coords[1:])
                    run_[2] = max(run_[2], tall)
                else:
                    if run_:
                        walls.append((LineString(run_[0]), run_[1], run_[2], [i]))
                    run_ = [list(s.coords), k, tall]
            walls.append((LineString(run_[0]), run_[1], run_[2], [i]))
    out_walls = []
    for g, k, tall, who in walls:
        g = shapely.difference(g, openings) if openings.intersects(g) else g
        for part in lines_of(g):
            if part.length >= 1:
                out_walls.append((part, k, tall, who))

    # What each grain plot holds in the year of Act 1
    use = []
    for i in range(n):
        a = areas[area_of[i] - 1]
        if a["crop"] == "grain":
            main = cfg["main_grain"].get(a["id"], cfg["main_grain"]["other"])
            other = "wheat" if main == "barley" else "barley"
            use.append(str(rng.choice(["fallow", main, other, "lentils and chickpeas"], p=cfg["grain_shares"])))
        else:
            use.append({"garden": "vegetable beds", "flax": "flax", "vine": "grapevines", "olive": "olives", "orchard": "fruit trees"}[a["crop"]])

    # Trees in rows along the plot
    trees = []
    works_near = shapely.union_all([Point(w["x"], w["y"]).buffer(w["radius_m"] + 3) for w in works]) if works else Polygon()
    for i, p in enumerate(final):
        a = areas[area_of[i] - 1]
        t = cfg["trees"].get(a["id"]) or cfg["trees"].get(a["crop"])
        if not t:
            continue
        room = p.buffer(-t["from_wall_m"])
        if room.is_empty:
            room = p.buffer(-0.8)
        cx, cy = centre[i]
        ang, gap = np.radians(turn[i]), t["gap_m"]
        reach = p.length / 2
        k = np.arange(-int(reach / gap) - 1, int(reach / gap) + 2)
        u, v = np.meshgrid(k * gap, k * gap)
        u = u + (np.arange(len(k)) % 2)[:, None] * gap / 2
        u, v = u + rng.normal(0, 0.09 * gap, u.shape), v + rng.normal(0, 0.09 * gap, v.shape)
        x, y = cx + u * np.cos(ang) - v * np.sin(ang), cy + u * np.sin(ang) + v * np.cos(ang)
        ok = shapely.contains_xy(room, x, y) & ~shapely.contains_xy(works_near, x, y) & (rng.random(x.shape) > t["missing"])
        pts = np.column_stack([x[ok], y[ok]])
        if not len(pts) and p.area > gap * gap * 0.5:
            pts = np.array([[cx, cy]])
        kinds = rng.choice(list(t["kinds"]), len(pts), p=list(t["kinds"].values()))
        for (x, y), kind in zip(pts, kinds):
            trees.append((kind, x, y, float(np.clip(rng.normal(1, 0.18), 0.6, 1.5)), float(rng.uniform(0, 360)), i))

    # Heaps of stones cleared from the ground, at plot corners
    for i, p in enumerate(final):
        if stony[i] and crop_of[i] in ("grain", "olive") and rng.random() < cfg["heap_share"]:
            r = float(rng.uniform(1, 2.2))
            q = np.asarray(p.buffer(-r - 0.6).exterior.coords) if p.buffer(-r - 0.6).geom_type == "Polygon" and not p.buffer(-r - 0.6).is_empty else []
            if len(q):
                x, y = q[rng.integers(len(q))]
                works.append({"kind": "stone_heap", "area": areas[area_of[i] - 1]["id"], "x": x, "y": y, "radius_m": round(r, 1)})

    # Names: area letter and number, counted from the north-west
    order = sorted(range(n), key=lambda i: (area_of[i], round(centre[i][1] / 40), centre[i][0]))
    name, seen = {}, defaultdict(int)
    for i in order:
        a = areas[area_of[i] - 1]["id"]
        seen[a] += 1
        name[i] = f"{a}-{seen[a]:03}"

    def cm(p):
        return [round(p[0] * 100), round(p[1] * 100), round(p[2] * 100)]

    def at(x, y):
        return cm([x, y, float(z(x, y)[0])])

    FOLDER.mkdir(exist_ok=True)
    note = {"game": "metres, x east, y south, origin NW corner", "unreal": "centimetres: X = game x * 100, Y = game y * 100, Z from the heightmap"}

    def write(file, data):
        with open(FOLDER / file, "w", encoding="utf-8", newline="\n") as f:
            json.dump({"units": note, **data}, f, ensure_ascii=False, separators=(",", ":"))

    plots = []
    for i in order:
        p = final[i]
        g, by_way = gates[i]
        plots.append({"id": name[i], "area": areas[area_of[i] - 1]["id"], "crop": crop_of[i], "use": use[i], "size_m2": round(p.area),
                      "slope_pct": round(float(steep[i]), 1), "row_direction_deg": round(float(turn[i])),
                      "gate_unreal_cm": at(g.x, g.y), "gate_opens_to": name[by_way] if isinstance(by_way, int) else by_way,
                      "outline_unreal_cm": [cm(q) for q in xyz(p.exterior)[:-1]],
                      **({"holes_unreal_cm": [[cm(q) for q in xyz(r)[:-1]] for r in p.interiors]} if p.interiors else {})})
    write("plots.json", {"plots": plots})
    write("walls.json", {"kinds": cfg["walls"], "walls": [
        {"kind": k, "height_m": tall, "plots": [name[w] for w in who], "points_unreal_cm": [cm(q) for q in xyz(g, 5)]} for g, k, tall, who in out_walls]})
    lane_out = [("lane", g) for g in lanes] + [("path to road", g) for g in lines_of(unary_union(links))]
    write("lanes.json", {"width_m": cfg["lane_width_m"], "lanes": [
        {"kind": k, "length_m": round(g.length, 1), "points_unreal_cm": [cm(q) for q in xyz(g, 10)]} for k, g in lane_out]})
    write("features.json", {"kinds": cfg["works"], "features": [
        {"kind": w["kind"], "area": w["area"], "radius_m": w["radius_m"], "at_unreal_cm": at(w["x"], w["y"])} for w in works]})
    with open(FOLDER / "trees.csv", "w", encoding="utf-8", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["Name", "Kind", "X", "Y", "Z", "Scale", "Yaw", "Plot"])
        tz = z(np.array([t[1] for t in trees]), np.array([t[2] for t in trees]))
        for q, (t, v) in enumerate(zip(trees, tz), 1):
            out.writerow([f"Tree_{q:05}", t[0], round(t[1] * 100), round(t[2] * 100), round(float(v) * 100), round(t[3], 2), round(t[4]), name[t[5]]])
    number = {i: q for q, i in enumerate(order, 1)}
    ids = rio.rasterize([(final[i], number[i]) for i in order], out_shape=h.shape, transform=(1, 0, -0.5, 0, 1, -0.5), fill=0, dtype="uint16")
    Image.fromarray(ids).save(FOLDER / "plots_mask.png")
    add_to_readme(OUTPUT / "README.md")

    # Checks
    whole = unary_union(final)
    overlap = sum(p.area for p in final) - whole.area
    wet = int((lake & (ids > 0)).sum())
    farm = np.asarray(Image.open(OUTPUT / "farmland_mask.png"))
    grazing = params["stage9"]["crops"]["pasture"]["value"]
    outside = int(((ids > 0) & ((farm == 0) | (farm == grazing))).sum())
    tilled = int(((farm > 0) & (farm != grazing)).sum())
    way = [g for _, g in lane_out]
    streams = shapely.union_all([LineString([q[:2] for q in v["points_unreal_cm"]]) for v in json.loads((OUTPUT / "rivers.json").read_text(encoding="utf-8"))["rivers"]])
    streams = shapely.transform(streams, lambda q: q / 100)
    crossed = sum(streams.intersects(g) for g in way)
    grades = [abs(b[2] - a[2]) / max(np.hypot(b[0] - a[0], b[1] - a[1]), 1) * 100 for g in way for a, b in zip(xyz(g, 10)[:-1], xyz(g, 10)[1:])]
    sizes = np.array([p.area for p in final])
    kinds = defaultdict(float)
    for g, k, *_ in out_walls:
        kinds[k] += g.length
    counts = defaultdict(int)
    for w in works:
        counts[w["kind"]] += 1
    species = defaultdict(int)
    for t in trees:
        species[t[0]] += 1
    opens = defaultdict(int)
    for _, w in gates.values():
        opens["neighbour" if isinstance(w, int) else w] += 1
    bad_trees = sum(not final[t[5]].contains(Point(t[1], t[2])) for t in trees)
    report = {"plots": n, "size_m2": {k: round(float(np.percentile(sizes, q))) for k, q in (("small", 5), ("middle", 50), ("large", 95), ("largest", 100))},
              "by_crop": {c: {"plots": crop_of.count(c), "middle_m2": round(float(np.median([s for s, d in zip(sizes, crop_of) if d == c])))} for c in dict.fromkeys(crop_of)},
              "walls_km": {k: round(v / 1000, 1) for k, v in kinds.items()}, "lanes_km": round(sum(g.length for g in way) / 1000, 1),
              "gates": dict(opens), "features": dict(counts), "trees": dict(species),
              "checks": {"plots_overlap_m2": round(overlap, 1), "plots_in_lake_m2": wet, "plots_outside_farmland_m2": outside,
                         "share_of_farmland_in_plots": round(int((ids > 0).sum()) / tilled, 3), "trees_outside_their_plot": bad_trees,
                         "lane_nets_with_no_way_to_a_road": lost, "lanes_across_a_river": crossed, "lane_steepness_pct_p95": round(float(np.percentile(grades, 95)), 1)}}
    (RENDERS / "stage12_report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))
    render(params, cfg, h, lake, final, crop_of, use, out_walls, way, works, trees, roads)


README_ROWS = [
    "| `plots/plots.json` | Every plot: its crop, what it holds this year, its outline, gate and row direction |",
    "| `plots/walls.json` | Every wall, terrace, stone line and earth bank as a line of points, with its height. Gates are already left open |",
    "| `plots/lanes.json` | The farm lanes, and the paths that join them to the roads |",
    "| `plots/features.json` | Threshing floors, winepresses, watchtowers and stone heaps |",
    "| `plots/trees.csv` | Every olive and fruit tree: kind, position, scale and turn |",
    "| `plots/plots_mask.png` | 16-bit, same size as the heightmap. Each pixel is a plot's place in `plots.json`, counted from 1, 0 = none |",
]
README_SECTION = """## Plots

`plots/` holds the finished layout of the farmland, so nothing needs laying out by hand. Everything is in Unreal centimetres with the ground height as Z.

- **Walls** are centre lines, meant for a spline mesh. `height_m` is how tall to build each one. A terrace wall holds up the ground on its uphill side. The heightmap has no steps cut in it, so let the wall mesh hide the slope behind it.
- **Lanes** are 2 m wide centre lines, `lane` or `steps`. The ground under a lane is already level from side to side. Where `kind` is `steps` the hill is too steep for a path, so build a flight of rough stone steps along the line. Plots, walls and trees already stand back from both.
- **Trees** can be read as a data table, or by a script that places foliage. X, Y and Z are the foot of the trunk.
- **Rows**: `row_direction_deg` is the way furrows and vines run, measured from east (X) toward south (Y).
- **This year's use** is for the spring of Act 1. Fallow plots are plowed earth or weeds.
"""


def add_to_readme(path):
    """Add the plots to the README that the earlier stages write, once."""
    text = path.read_text(encoding="utf-8")
    if "## Plots" in text:
        return
    text = text.replace(" and `--stage 11` (soft blends)", ", `--stage 11` (soft blends) and `--stage 12` (plots)")
    text = text.replace("but only show where a crop belongs: break them into small plots with stone walls and paths.", "and are divided into finished plots, walls and lanes in `plots/` (see Plots below).")
    lines = text.splitlines()
    last = next(i for i, line in enumerate(lines) if line.startswith("| `blend/wild_*.png`"))
    lines[last + 1:last + 1] = README_ROWS
    path.write_text("\n".join(lines).rstrip("\n") + "\n\n" + README_SECTION, encoding="utf-8")


def render(params, cfg, h, lake, final, crop_of, use, walls, ways, works, trees, roads):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection, PolyCollection
    from matplotlib.colors import LightSource
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    shade = LightSource(azdeg=315, altdeg=45).hillshade(h, vert_exag=2)[..., None]
    img = (0.55 + 0.45 * shade) * np.array([0.90, 0.88, 0.80])
    img[lake] = [0.62, 0.77, 0.87]
    look = cfg["colors"]
    rivers = json.loads((OUTPUT / "rivers.json").read_text(encoding="utf-8"))["rivers"]
    fill = [look.get(u, look["other"]) for u in use]
    towns = {"Capernaum": (1120, 520), "Chorazin": (1053, 133), "Bethsaida": (1788, 110), "Magdala": (465, 1220), "Tiberias": (765, 1990), "Hippos": (2160, 1985)}
    wall_look = {"terrace_wall": "#3b3b3b", "stone_fence": "#5c5c5c", "stone_line": "#8a8a80", "earth_bank": "#a08a5a"}
    for file, (x0, x1, y0, y1), title in cfg["views"]:
        whole = x1 - x0 > 1500
        wide = 13
        fig, ax = plt.subplots(figsize=(wide, wide * (y1 - y0) / (x1 - x0) + 0.4), dpi=170)
        ax.imshow(np.clip(img[y0:y1, x0:x1], 0, 1), extent=(x0 - 0.5, x1 - 0.5, y1 - 0.5, y0 - 0.5))
        see = [i for i, p in enumerate(final) if p.bounds[2] > x0 and p.bounds[0] < x1 and p.bounds[3] > y0 and p.bounds[1] < y1]
        ax.add_collection(PolyCollection([np.asarray(final[i].exterior.coords) for i in see], facecolors=[fill[i] for i in see], edgecolors="#4a4a40" if whole else "none", linewidths=0.15, alpha=0.88))
        if not whole:
            for k, color in wall_look.items():
                ax.add_collection(LineCollection([np.asarray(g.coords) for g, kk, *_ in walls if kk == k], colors=color, linewidths=1.3 if k == "terrace_wall" else 0.9))
        ax.add_collection(LineCollection([np.asarray(g.coords) for g in ways], colors="#f6ead0" if not whole else "#fffaf0", linewidths=0.35 if whole else 1.6))
        for v in rivers:
            q = np.array(v["points_unreal_cm"]) / 100
            ax.fill(*LineString(q[:, :2]).buffer(v["width_m"] / 2).exterior.xy, color=[0.45, 0.65, 0.8], lw=0)
        for w in roads:
            q = np.array(w["points_game_m"])
            ax.plot(q[:, 0], q[:, 1], color="#6b4a32", lw={"main": 1.6, "road": 1.2}.get(w["kind"], 0.8) * (1 if whole else 2.4))
        if not whole:
            for kind, color in (("olive", "#4c5a22"), ("fig", "#2f7a3a"), ("walnut", "#245c33"), ("date palm", "#1c8a5a"), ("pomegranate", "#b3402f")):
                q = np.array([(t[1], t[2]) for t in trees if t[0] == kind and x0 < t[1] < x1 and y0 < t[2] < y1])
                if len(q):
                    ax.plot(q[:, 0], q[:, 1], "o", ms=3, color=color, mew=0)
        for kind, mark, color in (("threshing_floor", "o", "#fff3b0"), ("winepress", "s", "#c04a8a"), ("watchtower", "^", "#ffffff"), ("stone_heap", ".", "#444444")):
            if whole and kind == "stone_heap":
                continue
            q = np.array([(w["x"], w["y"]) for w in works if w["kind"] == kind and x0 < w["x"] < x1 and y0 < w["y"] < y1])
            if len(q):
                ax.plot(q[:, 0], q[:, 1], mark, ms=(5 if whole else 9) if mark != "." else 4, color=color, mec="#222222", mew=0.7)
        for t, (x, y) in towns.items():
            if x0 < x < x1 and y0 < y < y1:
                ax.text(x, y, t, fontsize=12, weight="bold", ha="center", va="center", bbox={"fc": "white", "ec": "none", "alpha": 0.75, "pad": 2})
        keys = [Patch(color=c, label=k) for k, c in look.items() if k != "other"]
        keys += [Line2D([], [], color="#6b4a32", lw=3, label="road"), Line2D([], [], color="#f6ead0", lw=3, label="lane")]
        if not whole:
            keys += [Line2D([], [], color=c, lw=2, label=k.replace("_", " ")) for k, c in wall_look.items()]
        keys += [Line2D([], [], ls="", marker=m, color=c, mec="#222222", label=k) for k, m, c in (("threshing floor", "o", "#fff3b0"), ("winepress", "s", "#c04a8a"), ("watchtower", "^", "#ffffff"))]
        if whole:
            ax.legend(handles=keys, loc="center", bbox_to_anchor=(0.6, 0.48), fontsize=10)
        else:
            ax.legend(handles=keys, loc="upper left", bbox_to_anchor=(1.005, 1), fontsize=9, facecolor="#d9d4c5")
        ax.set_xlim(x0, x1 - 1)
        ax.set_ylim(y1 - 1, y0)
        ax.set_title(title, fontsize=14)
        ax.set_xlabel("game metres east")
        ax.set_ylabel("game metres south")
        fig.savefig(RENDERS / file, bbox_inches="tight")
        plt.close(fig)
