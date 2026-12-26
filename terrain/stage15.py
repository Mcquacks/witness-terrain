"""Stage 15: close the gaps in the east edge.

Stage 7 drew the east edge along real hillsides and gorge walls that are too
steep to climb (edges.py). This stage finds every place where a player could
still walk out between them, and closes it with things that belong there:

- thicket: on the open upland, a wide belt of thorn bushes and basalt boulders;
- outcrop: in a short break in a slope, a tumble of boulders;
- rockslide: where the Gorge road climbs out, a slide that buries the way up.

The ground itself is not changed. Every closed gap has a core about 5 m deep in
which no point is more than 0.25 m from something solid, so nobody fits
through. Loose bushes and stones thin out on both sides of it.

The test then walks the finished map like a player: any step onto ground under
the climbing limit, and any slide down a steep slope, starting from Capernaum.
It fails if one step outside the playable land can be reached. It also finds
ground that can be slid into but not walked out of, and marks a way out.

Outputs: output/edge/obstacles.csv, output/edge/gaps.json.
Checks: renders/stage15_report.json and renders/stage15_*.png.
"""

import csv
import json

import maxflow
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import LightSource
from PIL import Image
from scipy import ndimage, sparse
from scipy.sparse.csgraph import breadth_first_order, dijkstra
from scipy.spatial import cKDTree
from shapely import buffer, intersects, points, prepare
from shapely.geometry import LineString
from shapely.ops import unary_union

from .common import OUTPUT, RENDERS, load_params, noise
from .edges import load_playable, too_steep
from .stage13 import read, sample
from .stage5 import decode

STEPS = ((0, 1), (1, 0), (1, 1), (1, -1))


def moves(h, blocked, steep):
    """Every step a player can take between neighbouring metres: from, to, and the two cells' numbers."""
    ny, nx = h.shape
    index = np.arange(ny * nx, dtype=np.int32).reshape(ny, nx)
    start, end = [], []
    for dy, dx in STEPS:
        a = (slice(0, ny - dy), slice(max(0, -dx), nx - max(0, dx)))
        b = (slice(dy, ny), slice(max(0, dx), nx + min(0, dx)))
        free = ~blocked[a] & ~blocked[b]
        for p, q in ((a, b), (b, a)):
            ok = free & (~steep[q] | (h[q] < h[p])) & ~(steep[p] & (h[q] > h[p]))
            start.append(index[p][ok])
            end.append(index[q][ok])
    start, end = np.concatenate(start), np.concatenate(end)
    return sparse.csr_matrix((np.ones(len(start), np.float32), (start, end)), shape=(ny * nx,) * 2)


def exact_edge(h, steep, planned, band):
    """Move the planned edge, by at most `band` metres, to where the fewest metres are open. Returns the side the player is on."""
    ny, nx = h.shape
    deep = ndimage.distance_transform_edt(planned) > band
    far = ndimage.distance_transform_edt(~planned) > band
    index = np.arange(ny * nx, dtype=np.int32).reshape(ny, nx)
    zone = ndimage.binary_dilation(~deep & ~far, iterations=2)
    g = maxflow.GraphFloat()
    node = np.full(ny * nx, -1, np.int64)
    ids = index[zone]
    node[ids] = g.add_nodes(len(ids))
    for dy, dx in STEPS:
        a = (slice(0, ny - dy), slice(max(0, -dx), nx - max(0, dx)))
        b = (slice(dy, ny), slice(max(0, dx), nx + min(0, dx)))
        both = zone[a] & zone[b]
        cap = []
        for p, q in ((a, b), (b, a)):
            ok = (~steep[q] | (h[q] < h[p])) & ~(steep[p] & (h[q] > h[p]))
            cap.append(np.where(ok, 1.0, 0.004)[both] * (0.41 if dy == 0 or dx == 0 else 0.29))
        g.add_edges(node[index[a][both]], node[index[b][both]], *cap)
    big = 1e6
    g.add_grid_tedges(node[ids], np.where(deep[zone], big, 0), np.where(far[zone], big, 0))
    g.maxflow()
    side = planned.copy()
    side[zone] = ~g.get_grid_segments(node[ids])
    parts, _ = ndimage.label(side)
    return parts == parts[planned & deep][0]


def reach(graph, seed, shape):
    out = np.zeros(shape[0] * shape[1], bool)
    out[breadth_first_order(graph, seed, return_predecessors=False)] = True
    return out.reshape(shape)


def fill_core(cells, sizes, rng):
    """Discs that leave no point of the cells further than 0.25 m from one."""
    fine = np.concatenate([cells + np.array(o) for o in ((-0.25, -0.25), (0.25, -0.25), (-0.25, 0.25), (0.25, 0.25))])
    tree, bare = cKDTree(fine), np.ones(len(fine), bool)
    discs = []
    for i in rng.permutation(len(fine)):
        if bare[i]:
            r = rng.uniform(*sizes)
            discs.append((*fine[i], r))
            bare[tree.query_ball_point(fine[i], r + 0.25)] = False
    return np.array(discs), int(bare.sum())


def run():
    params = load_params()
    cfg = params["stage15"]
    rng = np.random.default_rng(cfg["seed"])
    imp = read("import_settings.json")
    h = decode(np.asarray(Image.open(OUTPUT / "heightmap.png")), imp["scale"]["z"], imp["location_cm"]["z"]).astype(np.float32)
    lake = np.asarray(Image.open(OUTPUT / "lake_mask.png")) > 127
    playable = load_playable()
    limit = params["stage7"]["playable"]["steepest_walk_deg"]
    x0 = params["stage7"]["playable"]["search_from_x_m"]
    roads = {r["name"]: np.asarray(r["points_game_m"])[:, :2] for r in read("roads.json")["roads"]}

    road_beds = unary_union([LineString(np.asarray(r["points_game_m"])[:, :2]).buffer(r["width_m"] / 2) for r in read("roads.json")["roads"]
                             if r["name"] != "Gorge road"])
    lanes = [LineString(np.asarray(k["points_unreal_cm"])[:, :2] / 100).buffer(1) for k in read("plots/lanes.json")["lanes"]]
    ways_clear = unary_union([road_beds, *lanes])
    prepare(ways_clear)

    # Only the east side matters here. Everything is worked out on x >= x0.
    part = np.s_[:, x0:]
    H, inside = h[part], playable[part]
    steep = too_steep(h, limit)[part]
    inset = params["stage7"]["boundary"]["inset_m"]
    frame = np.zeros(H.shape, bool)                              # north and south join later regions, so they are left out
    frame[:inset] = frame[-inset:] = True
    none = np.zeros(H.shape, bool)

    # 1. Where a player could step out
    inside = exact_edge(H, steep, inside, cfg["band_m"])
    out_of = ndimage.distance_transform_edt(~inside)
    rim = (out_of > 0) & (out_of < 2) & ~frame
    door = none.copy()
    for dy, dx in STEPS:                                         # a cell just outside that some step from inside leads to
        for sy, sx in ((dy, dx), (-dy, -dx)):
            fro = lambda m: np.roll(m, (sy, sx), (0, 1))
            door |= rim & fro(inside) & (~steep | (H < fro(H))) & ~(fro(steep) & (H > fro(H)))
    labels, _ = ndimage.label(ndimage.binary_dilation(door, iterations=cfg["join_m"]))
    labels[~door] = 0
    names = [k for k in np.unique(labels) if k]

    # 2. Close each one
    wander = noise(H.shape, 45, rng)
    speck = rng.random(H.shape)
    gaps, items = [], []
    solid = none.copy()
    front = none.copy()                                          # ground between the edge and a belt that stands back from it
    slide_at = roads["Gorge road"][-1] - [x0, 0]
    for k in names:
        ys, xs = np.nonzero(labels == k)
        at = np.column_stack([xs, ys]).astype(float)
        length = max(len(xs) / 1.2, 1)
        kind = "thicket" if length >= cfg["thicket_from_m"] else "outcrop"
        if np.hypot(*(at - slide_at).T).min() < cfg["slide_reach_m"]:
            kind = "rockslide"
        c = cfg["kinds"][kind]
        pad = int(c["scatter_m"] + 30)
        box = (slice(max(ys.min() - pad, 0), ys.max() + pad), slice(max(xs.min() - pad, 0), xs.max() + pad))
        here = labels[box] == k
        near = ndimage.distance_transform_edt(~here)
        shift = np.zeros(near.shape)
        if kind == "thicket":                                    # the belt wavers, and comes back to the edge at both ends
            ends = ndimage.distance_transform_edt(~(steep[box] & (near < 12)))
            shift = np.clip(6 + 7 * wander[box], 0, 20) * np.clip((ends - 8) / 40, 0, 1)
        core = ~inside[box] & (out_of[box] > shift) & (out_of[box] <= shift + cfg["core_m"]) & (near <= shift + cfg["core_m"] + 6) & ~frame[box]
        core &= ~(ndimage.binary_erosion(steep[box], iterations=3) & (near > 3))
        cy, cx = np.nonzero(core)
        cells = np.column_stack([cx + box[1].start, cy + box[0].start]).astype(float)
        discs, bare = fill_core(cells, c["core_radius_m"], rng)
        # loose ones that thin out on both sides
        d = np.where(inside[box], ndimage.distance_transform_edt(inside[box]) * c["inward"], np.maximum(out_of[box] - shift - cfg["core_m"], 0))
        d = np.hypot(d, np.maximum(near - 25 - shift, 0))
        chance = c["density"] * np.clip(1 - d / c["scatter_m"], 0, 1) ** 1.6 * np.exp(0.8 * wander[box])
        ly, lx = np.nonzero((speck[box] < chance) & ~core & ~frame[box])
        loose = np.column_stack([lx + box[1].start + rng.uniform(-0.5, 0.5, len(lx)), ly + box[0].start + rng.uniform(-0.5, 0.5, len(lx)), rng.uniform(*c["loose_radius_m"], len(lx))])
        if kind == "rockslide" and len(loose):                   # leave the road down to the slide clear
            loose = loose[cKDTree(roads["Gorge road"][np.hypot(*(roads["Gorge road"] - roads["Gorge road"][-1]).T) > 25] - [x0, 0]).query(loose[:, :2])[0] > 5]
        if kind != "rockslide" and len(loose):                   # and every other road and field lane
            loose = loose[~intersects(ways_clear, buffer(points(loose[:, 0] + x0, loose[:, 1]), loose[:, 2]))]
        solid[box] |= core
        front[box] |= ~inside[box] & (out_of[box] <= shift + 1.5) & (near <= shift + cfg["core_m"] + 6)
        for part_, tall in ((discs, True), (loose, False)):
            for x, y, r in part_:
                what = "thorn" if rng.random() < c["thorn_share"] else "boulder"
                high = max(r * rng.uniform(*cfg["height"][what]), cfg["lowest_core_m"] if tall else 0)
                items.append((what, x + x0, y, r, high, tall, len(gaps)))
        mid = at[np.hypot(*(at - at.mean(0)).T).argmin()]
        gaps.append({"kind": kind, "width_m": round(length), "at_game_m": [round(float(mid[0]) + x0), round(float(mid[1]))],
                     "at_unreal_cm": [round((float(mid[0]) + x0) * 100), round(float(mid[1]) * 100), round(float(H[int(mid[1]), int(mid[0])]) * 100)],
                     "core_points_left_open": bare})

    # 3. Walk the map
    # the lake touches every shore, so start on the water
    seed = int(np.ravel_multi_index((1200, 5), H.shape))
    assert lake[1200, x0 + 5], "the walk has to start on the lake"
    graph = moves(np.where(lake[part], 0, H), solid | frame, steep & ~lake[part])
    got = reach(graph, seed, H.shape)
    escaped = got & ~inside & ~front & (out_of > 3 + cfg["core_m"])
    back = reach(graph.T.tocsr(), seed, H.shape)
    stuck = got & ~back & inside

    # 4. A way out of every place that can only be slid into
    outs = []
    pits, n = ndimage.label(ndimage.binary_dilation(stuck, iterations=2))
    pits[~stuck] = 0
    size = ndimage.sum(stuck, pits, range(1, n + 1)) if n else np.zeros(0)
    for k in np.argsort(-size):
        if size[k] < cfg["smallest_pit_m2"]:
            break
        ys, xs = np.nonzero(pits == k + 1)
        dy, dx = max(ys.min() - 60, 0), max(xs.min() - 60, 0)
        box = np.s_[dy:ys.max() + 60, dx:xs.max() + 60]
        s, hh, bb = steep[box], H[box], (back & inside)[box]
        ny, nx = hh.shape
        index = np.arange(ny * nx).reshape(ny, nx)
        rows, cols, vals = [], [], []
        for my, mx in STEPS:
            a = (slice(0, ny - my), slice(max(0, -mx), nx - max(0, mx)))
            b = (slice(my, ny), slice(max(0, mx), nx + min(0, mx)))
            ok = inside[box][a] & inside[box][b] & ~solid[box][a] & ~solid[box][b]
            cost = np.hypot(my, mx) * (1 + 12 * (s[a] | s[b])) + 3 * np.abs(hh[b] - hh[a])
            rows.append(index[a][ok])
            cols.append(index[b][ok])
            vals.append(cost[ok])
        g = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(ny * nx,) * 2)
        far, prev, _ = dijkstra(g, directed=False, indices=index[bb], min_only=True, return_predecessors=True)
        cand = index[ys - dy, xs - dx]
        q = int(cand[np.argmin(far[cand])])
        if not np.isfinite(far[q]):
            outs.append({"at_game_m": None, "pit_m2": int(size[k])})
            continue
        way = [q]
        while prev[way[-1]] >= 0:
            way.append(int(prev[way[-1]]))
        way = [(w % nx + dx + x0, w // nx + dy) for w in way]
        line = np.array(way[::2] + ([way[-1]] if len(way) % 2 == 0 else []), float)
        z = sample(h, line)
        outs.append({"pit_m2": int(size[k]), "length_m": round(float(np.hypot(*np.diff(line, axis=0).T).sum())), "climb_m": round(float(z[-1] - z[0]), 1),
                     "points_unreal_cm": [[round(x * 100), round(y * 100), round(float(v) * 100)] for (x, y), v in zip(line, z)]})

    # 5. Write everything
    (OUTPUT / "edge").mkdir(exist_ok=True)
    xy = np.array([[i[1], i[2]] for i in items])
    z = sample(h, xy)
    with open(OUTPUT / "edge/obstacles.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["Name", "Kind", "X", "Y", "Z", "Radius", "Height", "Yaw", "Core", "Gap"])
        for i, ((what, x, y, r, high, tall, gap), v) in enumerate(zip(items, z), 1):
            w.writerow([f"Edge_{i:05}", what, round(x * 100), round(y * 100), round(float(v) * 100), round(r * 100), round(high * 100), round(rng.uniform(0, 360)), int(tall), gap + 1])
    for i, g in enumerate(gaps, 1):
        g["gap"] = i
    ways = [o for o in outs if o.get("points_unreal_cm")]
    with open(OUTPUT / "edge/gaps.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump({"units": "Unreal centimetres unless a name says metres", "steepest_walk_deg": limit, "gaps": gaps, "ways_out": ways}, f, ensure_ascii=False)

    real = int((rim & ~door).sum() / 1.2)
    open_m = int(door.sum() / 1.2)
    report = {"east_edge_m": real + open_m, "stopped_by_real_slopes_m": real, "closed_gaps_m": open_m, "real_share": round(real / (real + open_m), 2),
              "gaps": {k: {"count": sum(g["kind"] == k for g in gaps), "width_m": sum(g["width_m"] for g in gaps if g["kind"] == k)} for k in cfg["kinds"]},
              "obstacles": {k: sum(i[0] == k for i in items) for k in ("boulder", "thorn")},
              "core_points_left_open": sum(g["core_points_left_open"] for g in gaps),
              "metres_reached_outside": int(escaped.sum()), "playable_land_m2": int((playable & ~lake).sum()), "playable_reached_share": round(float((got & inside & ~frame).sum() / (inside & ~frame).sum()), 3),
              "can_slide_in_but_not_walk_out_m2": int(stuck.sum()), "ways_out": len(ways), "obstacles_on_a_road": int(intersects(road_beds, buffer(points([i[1] for i in items], [i[2] for i in items]), [i[3] for i in items])).sum()), "longest_way_out_m": max([o["length_m"] for o in ways], default=0),
              "pits_without_a_way_out": sum(o.get("points_unreal_cm") is None for o in outs)}
    report["ok"] = report["metres_reached_outside"] == 0 and report["core_points_left_open"] == 0 and report["pits_without_a_way_out"] == 0 and report["obstacles_on_a_road"] == 0
    with open(RENDERS / "stage15_report.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))
    if escaped.any():
        ey, ex = np.nonzero(escaped)
        print("reached outside near", sorted({(int(x) // 50 * 50 + x0, int(y) // 50 * 50) for x, y in zip(ex, ey)})[:20])
    add_to_readme(OUTPUT / "README.md", limit)
    render(h, lake, playable, too_steep(h, limit), gaps, items, ways, roads)
    if not report["ok"]:
        raise SystemExit("Stage 15 check failed: see renders/stage15_report.json")


README_ROWS = ["| `edge/obstacles.csv` | Every boulder and thorn bush that closes a gap in the east edge: a Data Table with position, radius, height and turn |",
               "| `edge/gaps.json` | Each closed gap, and the ways out of ground that can be slid into but not walked out of |"]
README_SECTION = """## The east edge

Nothing invisible stops the player on the east side. Slopes over {limit}° can't be climbed, and `edge/obstacles.csv` closes every gap between them. Sizes and positions are in Unreal centimetres. `Radius` is half the width of a boulder or bush. Rows with `Core` = 1 have to stay where they are and need solid collision; the others are loose dressing. `Gap` is the number of the gap in `edge/gaps.json`.

`ways_out` in `gaps.json` are lines from the bottom of a gorge or hollow up to ground the player can walk away from. Set rough stone steps along each one, which the player can climb.
"""


def add_to_readme(path, limit):
    text = path.read_text(encoding="utf-8")
    if "## The east edge" in text:
        return
    lines = text.splitlines()
    last = next(i for i, line in enumerate(lines) if line.startswith("| `playable_mask.png`"))
    lines[last + 1:last + 1] = README_ROWS
    path.write_text("\n".join(lines).rstrip("\n") + "\n\n" + README_SECTION.format(limit=limit), encoding="utf-8")


def render(h, lake, playable, steep, gaps, items, ways, roads):
    colours = {"thicket": "#2e7d32", "outcrop": "#e67e22", "rockslide": "#8e24aa"}
    x0 = 1800
    part = np.s_[:, x0:]
    shade = LightSource(315, 40).hillshade(h[part], vert_exag=1.5)
    rgb = np.array([0.90, 0.85, 0.72]) * (0.4 + 0.6 * shade)[..., None]
    rgb[lake[part]] = [0.62, 0.77, 0.87]
    rgb[~playable[part]] = rgb[~playable[part]] * 0.45 + 0.35
    fig, ax = plt.subplots(figsize=(13, 20), dpi=110)
    ax.imshow(rgb, extent=[x0, h.shape[1], h.shape[0], 0], interpolation="bilinear")
    line = ndimage.binary_dilation(playable, iterations=5) & ~playable
    wall = np.zeros((*steep[part].shape, 4))
    wall[(line & steep)[part]] = (0.75, 0.22, 0.17, 1)
    ax.imshow(wall, extent=[x0, h.shape[1], h.shape[0], 0], interpolation="nearest")
    for kind, c in colours.items():
        q = np.array([[i[1], i[2]] for i in items if gaps[i[6]]["kind"] == kind])
        ax.scatter(*q.T, s=3, color=c, label={"thicket": "Gap closed with thorn thicket and boulders", "outcrop": "Gap closed with boulders", "rockslide": "Rockslide on the Gorge road"}[kind])
    for r in roads.values():
        ax.plot(*r.T, color="#6b4a2f", lw=2)
    ax.plot([], [], color=(0.75, 0.22, 0.17), lw=4, label="Real slope too steep to climb")
    ax.plot([], [], color="#6b4a2f", lw=2, label="Roads")
    ax.set(xlim=(x0, h.shape[1]), ylim=(h.shape[0], 0), title="The east edge: what stops the player", xlabel="game metres east", ylabel="game metres south")
    ax.legend(loc="lower left", fontsize=12, markerscale=5)
    fig.savefig(RENDERS / "stage15_east_edge.png", bbox_inches="tight")
    plt.close(fig)
