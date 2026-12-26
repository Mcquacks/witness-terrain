"""Stage 16: the hill towns, Gamla and Arbel village.

Stage 3 already cut the ground for them (hilltowns.py). This stage reads the
finished heightmap and writes where everything stands: every house, public
building, lane, stair, spring, fold and tomb, with its corners and floor
heights in Unreal centimetres.

Checks: every floor is level, nothing overlaps, every path joins another or
ends at a building, and a walker who starts on the
nearest road reaches the side of every building without a slope over the
climbing limit. A stair counts as walkable, since steps are built on it.

Outputs: output/towns/<name>.json.
Checks: renders/stage16_report.json and renders/stage16_<name>.png.
"""

import json

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import LightSource
from PIL import Image
from scipy import ndimage
from shapely import contains_xy
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from .common import OUTPUT, RENDERS, load_params
from .edges import too_steep
from .hilltowns import FLOOR_EDGE_M, cells, gaps, layout
from .stage13 import read, sample
from .stage15 import moves, reach
from .stage5 import decode

COLORS = {"E": "#c98f7c", "D-small": "#e0b794", "D": "#d9985f", "A": "#d9985f", "F": "#a5604f", "public": "#6f98c4", "ruin": "#a9a9a9",
          "work": "#8aa566", "open": "#f1ead9", "old": "#6d6d6d", "tomb": "#555555", "water": "#2f86d6"}
KINDS = {"public": "public building", "work": "work place", "ruin": "empty house", "open": "open square", "old": "ancient stones",
         "tomb": "tomb", "water": "water"}


WALL_M = 0.9                                                           # how thick the wall beside a path is: it fills the strip between path and house
HOMES = ("A", "D", "D-small", "E", "F")


def cm(points, z):
    return [[round(float(x) * 100), round(float(y) * 100), round(float(v) * 100)] for (x, y), v in zip(points, np.broadcast_to(z, len(points)))]


def way_in(h, b, others, height=3.0):
    """Where the door can go: the first side whose ground is level with the floor, or the roof."""
    c, top = b["corners"], b["floors"][-1]
    level = {id(f): float(np.median(h[cells(h.shape, f, -FLOOR_EDGE_M)])) for f in b["floors"]}
    sides = [("front", c[2], c[3]), ("left", c[3], c[0]), ("right", c[1], c[2]), ("back", c[0], c[1])]
    best = []
    for name, p, q in sides:
        out = np.array([p[1] - q[1], q[0] - p[0]]) / np.hypot(*(p - q))
        if np.dot(out, (p + q) / 2 - c.mean(0)) < 0:
            out = -out
        spots = p + (q - p) * np.linspace(0.15, 0.85, 8)[:, None] + out * 1.2
        spots = spots[~contains_xy(others, spots[:, 0], spots[:, 1])]
        if not len(spots):                                              # a neighbour's wall is in the way
            continue
        ground = sample(h, spots)
        for f in b["floors"]:
            gap = np.abs(ground - level[id(f)])
            if gap.min() < 0.8:
                return name, [round(float(v), 1) for v in spots[int(gap.argmin())] - out * 1.2]
        best.append((float(np.abs(ground - level[id(top)] - height).min()), name, spots))
    gap, name, spots = min(best, key=lambda v: v[0]) if best else (9.0, "", c)
    return ("roof" if gap < 1.6 else "none"), [round(float(v), 1) for v in spots.mean(0)]


def lane_walls(h, buildings, lanes, stairs, roads):
    """Dry stone walls where the ground drops or climbs sharply beside a lane or a flight of steps.

    A house above the path holds up its own ground, so the wall stops there. A
    house below it does not: the wall stands in the strip between the two. It
    leaves a gap for every other path that joins.
    """
    houses = unary_union([Polygon(b["corners"]).buffer(0.6) for b in buildings if b["kind"] not in ("open", "water", "tomb", "old")])
    every = lanes + stairs
    walls = []
    for i, k in enumerate(every):
        closed = unary_union([LineString(q["points"]).buffer(q["width_m"] / 2 + 0.3) for j, q in enumerate(every) if j != i] +
                             [LineString(np.array(r["points_game_m"])[:, :2]).buffer(r["width_m"] / 2 + 0.4) for r in roads])
        line = LineString(k["points"])
        s = np.arange(0, line.length, 0.5)
        mid = np.array([line.interpolate(v).coords[0] for v in s])
        d = np.gradient(mid, axis=0)
        d /= np.hypot(*d.T)[:, None]
        n0 = np.column_stack([-d[:, 1], d[:, 0]])
        lane_z = sample(h, mid)
        for side in (-1, 1):
            n = n0 * side
            foot = mid + n * (k["width_m"] / 2 + WALL_M / 2)
            beside = np.stack([sample(h, mid + n * (k["width_m"] / 2 + q)) for q in (1.5, 2.0)]) - lane_z
            low, high = beside.min(0), beside.max(0)
            open_ = ~contains_xy(closed, foot[:, 0], foot[:, 1])
            above = (high > 0.8) & (low > -0.8) & ~contains_xy(houses, foot[:, 0], foot[:, 1])
            for up, want in ((True, above & open_), (False, (low < -0.8) & open_)):
                want = ndimage.binary_closing(np.r_[False, want, False], iterations=2)
                marks = np.flatnonzero(np.diff(want.astype(int)))
                for a, b in zip(marks[::2], marks[1::2]):
                    if b - a < 4:                                       # shorter than 1.5 m
                        continue
                    b = min(b, len(mid))
                    tall = ndimage.median_filter(np.clip(high[a:b], 0.6, 3.0) if up else np.clip(-low[a:b], 0.6, None), 5, mode="nearest")
                    bottom = lane_z[a:b] if up else lane_z[a:b] - tall
                    walls.append({"lane": k["name"], "holds_up": "the bank above the path" if up else "the path",
                                  "tallest_m": round(float(tall.max()), 1), "points": np.vstack([foot[a:b - 1:2], foot[b - 1:b]]),
                                  "bottom_z": np.r_[bottom[:-1:2], bottom[-1:]], "top_z": np.r_[(bottom + tall)[:-1:2], (bottom + tall)[-1:]]})
    return walls


def terrace_walls(h, street, buildings, cfg, levels, lanes, stairs):
    """The wall that closes the front of a terrace between two neighbouring houses,
    and the sides of open ground such as the square."""
    paths = unary_union([LineString(k["points"]).buffer(k["width_m"] / 2 + 0.2) for k in lanes + stairs])
    houses = unary_union([Polygon(b["corners"]).buffer(-0.1) for b in buildings if b["kind"] != "open"])
    edges = []
    for g in gaps(street, buildings, cfg, levels):
        c = g["corners"]
        if np.hypot(*(c[1] - c[0])) > 0.3:
            edges.append((c[3], c[2], (c[3] - c[0]) / np.hypot(*(c[3] - c[0]))))
    for b in buildings:
        if b["kind"] == "open":
            c = b["corners"]
            for i in range(4):
                p, q = c[i], c[(i + 1) % 4]
                out = np.array([q[1] - p[1], p[0] - q[0]]) / np.hypot(*(q - p))
                edges.append((p, q, out if out @ ((p + q) / 2 - c.mean(0)) > 0 else -out))
    walls = []
    for p, q, out in edges:
        n = max(2, int(np.hypot(*(q - p)) / 0.5) + 1)
        line = p + (q - p) * np.linspace(0, 1, n)[:, None]
        top, foot = sample(h, line - out * 0.8), sample(h, line + out * 1.6)
        want = (top - foot > 0.8) & ~contains_xy(paths, *line.T) & ~contains_xy(houses, *(line + out * 0.4).T)
        marks = np.flatnonzero(np.diff(np.r_[False, want, False].astype(int)))
        for a, b in zip(marks[::2], marks[1::2]):
            if b - a >= 2:
                walls.append({"lane": "terrace", "holds_up": "the terrace", "tallest_m": round(float((top - foot)[a:b].max()), 1),
                              "points": (line + out * (WALL_M / 2))[a:b], "bottom_z": foot[a:b], "top_z": top[a:b]})
    return walls


def meet_roads(cfg, lanes, stairs, roads):
    """Carry each path that leads to a road (params `joins`) on to the road's own line,
    since Stage 8 finds that line after the town is laid out."""
    lines = {r["name"]: LineString(np.array(r["points_game_m"])[:, :2]) for r in roads}
    for k, given in zip(lanes + stairs, cfg["lanes"] + cfg["stairs"]):
        if "joins" not in given:
            continue
        road, p = lines[given["joins"]], k["points"]
        first = road.distance(Point(p[0])) < road.distance(Point(p[-1]))
        end = Point(p[0] if first else p[-1])
        if 0.1 < road.distance(end) < 8:
            meet = np.array(road.interpolate(road.project(end)).coords[0])
            a, b = (p[1], p[0]) if first else (p[-2], p[-1])
            if (b - a) @ (meet - b) < 0:                                # the road is behind the end: stop there, don't double back
                p = p[1:] if first else p[:-1]
            k["points"] = np.vstack([meet, p]) if first else np.vstack([p, meet])


def trim_steps(lanes, stairs, roads):
    """Steps stop at the edge of the lane or road they meet, not in its middle."""
    wide = unary_union([LineString(k["points"]).buffer(k["width_m"] / 2) for k in lanes] +
                       [LineString(np.array(r["points_game_m"])[:, :2]).buffer(r["width_m"] / 2) for r in roads])
    for k in stairs:
        left = LineString(k["points"]).difference(wide)
        k["points"] = np.array(max(getattr(left, "geoms", [left]), key=lambda g: g.length).coords)


def loose_ends(buildings, lanes, stairs, roads):
    """Every path must end on another path or road, or at the wall of a building."""
    every = [(k["name"], k["points"], k["width_m"]) for k in lanes + stairs]
    others = every + [(r["name"], np.array(r["points_game_m"])[:, :2], r["width_m"]) for r in roads]
    found = []
    for i, (name, line, _) in enumerate(every):
        joined = any(LineString(q).distance(LineString(line)) < w / 2 for j, (_, q, w) in enumerate(others) if j != i)
        for end in (line[0], line[-1]):
            p = Point(end)
            on = any(LineString(q).distance(p) < w / 2 + 0.2 for j, (_, q, w) in enumerate(others) if j != i)
            if not on and min(Polygon(b["corners"]).distance(p) for b in buildings) > 5:
                found.append([name, [round(float(v), 1) for v in end]])
        if not joined:
            found.append([name, "joins nothing"])
    return found


def run():
    params = load_params()
    imp = read("import_settings.json")
    h = decode(np.asarray(Image.open(OUTPUT / "heightmap.png")), imp["scale"]["z"], imp["location_cm"]["z"])
    lake = np.asarray(Image.open(OUTPUT / "lake_mask.png")) > 127
    roads = read("roads.json")["roads"]
    limit = params["stage7"]["playable"]["steepest_walk_deg"]
    (OUTPUT / "towns").mkdir(exist_ok=True)
    report = {}
    for name, cfg in params["hill_towns"].items():
        report[name] = one_town(name, cfg, h, lake, roads, limit)
    report["ok"] = all(r["ok"] for r in report.values())
    with open(RENDERS / "stage16_report.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))
    add_to_readme(OUTPUT / "README.md")
    if not report["ok"]:
        raise SystemExit("Stage 16 check failed: see renders/stage16_report.json")


def one_town(name, cfg, h, lake, roads, limit):
    street, buildings, lanes, stairs = layout(cfg)
    meet_roads(cfg, lanes, stairs, roads)
    shapes = [Polygon(b["corners"]) for b in buildings]
    out, uneven, no_door = [], [], []
    for b, shape in zip(buildings, shapes):
        level = b.get("floor") is not False
        floors = []
        for f in b["floors"]:
            yy, xx = cells(h.shape, f, -FLOOR_EDGE_M if level else 0)
            z = h[yy, xx]
            top = h[cells(h.shape, f)].max()                            # nothing may stand up through the floor by the walls
            if level and max(z.max() - z.min(), top - np.median(z)) > 0.1:
                uneven.append([b["code"], round(float(max(z.max() - z.min(), top - np.median(z))), 2)])
            ry, rx = cells(h.shape, f, 1.0)
            floors.append({"corners_unreal_cm": cm(f, np.median(z)) if level else cm(f, sample(h, f)),
                           "foundation_bottom_z_cm": round(float(min(h[ry, rx].min(), np.median(z))) * 100) - 30,
                           "floor_z_cm": round(float(np.median(z)) * 100)})
        c = b["corners"].mean(0)
        door, spot = way_in(h, b, unary_union([s for s in shapes if s is not shape])) if b["kind"] in HOMES + ("public", "work", "ruin") and level else (None, None)
        if door == "none":
            no_door.append(b["code"])
        out.append({"code": b["code"], "name": b.get("name"), "type": KINDS.get(b["kind"], f"house {b['kind']}"),
                    "size_m": b["size_m"], "center_game_m": [round(float(v), 1) for v in c],
                    "center_unreal_cm": [round(float(v) * 100) for v in c],
                    "front_faces_yaw_deg": round(float(np.degrees(np.arctan2(b["down"][1], b["down"][0]))), 1),
                    "ground_is_level": level, "way_in": door, "way_in_game_m": spot, "floors": floors})
    clash = [[buildings[i]["code"], buildings[j]["code"]] for i in range(len(shapes)) for j in range(i)
             if shapes[i].intersection(shapes[j]).area > 1]

    on_road = [[r["name"], b["code"]] for r in roads for b, s in zip(buildings, shapes)
               if LineString(np.array(r["points_game_m"])[:, :2]).buffer(r["width_m"] / 2).intersection(s).area > 0.5]
    levels = [[f["floor_z_cm"] / 100 for f in b["floors"]] for b in out]
    walls = lane_walls(h, buildings, lanes, stairs, roads) + terrace_walls(h, street, buildings, cfg, levels, lanes, stairs)
    ends = loose_ends(buildings, lanes, stairs, roads)
    trim_steps(lanes, stairs, roads)

    # Walk it: from the roads, over the ground and the stairs, to the side of every building
    x0, y0, x1, y1 = Polygon(np.vstack([b["corners"] for b in buildings])).convex_hull.buffer(40).bounds
    box = np.s_[max(int(y0), 0):int(y1), max(int(x0), 0):int(x1)]
    oy, ox = box[0].start, box[1].start
    solid = np.zeros(h.shape, bool)
    for b in buildings:
        if b["kind"] not in ("open", "water", "tomb", "old") and "GRAVES" not in b["code"]:
            solid[cells(h.shape, b["corners"], -0.3)] = True
    steep = too_steep(h[box], limit)
    for s in stairs:
        yy, xx = cells(h.shape, LineString(s["points"]).buffer(s["width_m"] / 2, cap_style=2))
        steep[yy - oy, xx - ox] = False
    graph = moves(h[box], solid[box], steep)
    seed = None
    for r in roads:
        for x, y, *_ in r["points_game_m"]:
            iy, ix = int(round(y)) - oy, int(round(x)) - ox
            if seed is None and 0 <= iy < steep.shape[0] and 0 <= ix < steep.shape[1] and not solid[box][iy, ix]:
                seed = int(np.ravel_multi_index((iy, ix), steep.shape))
    got = reach(graph, seed, steep.shape) & reach(graph.T.tocsr(), seed, steep.shape)
    cut_off = []
    for b in buildings:
        yy, xx = cells(h.shape, b["corners"], 2.0)
        ok = (yy >= oy) & (yy < box[0].stop) & (xx >= ox) & (xx < box[1].stop)
        if not got[yy[ok] - oy, xx[ok] - ox].any():
            cut_off.append(b["code"])

    file = f"{name.lower().replace(' ', '_')}.json"
    with open(OUTPUT / "towns" / file, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"town": name, "units": "Unreal centimetres unless a name says metres. X = east, Y = south, yaw 0 = +X, turning toward +Y",
                   "corners": "back left, back right, front right, front left, seen from behind; the front is the downhill or lane side",
                   "buildings": out,
                   "lanes": [{"name": k["name"], "width_m": k["width_m"], "points_unreal_cm": cm(k["points"], sample(h, k["points"]))} for k in lanes],
                   "stairs": [{"name": k["name"], "width_m": k["width_m"], "points_unreal_cm": cm(k["points"], sample(h, k["points"]))} for k in stairs],
                   "lane_walls_thick_m": WALL_M,
                   "lane_walls": [{"lane": w["lane"], "holds_up": w["holds_up"], "tallest_m": w["tallest_m"],
                                   "bottom_unreal_cm": cm(w["points"], w["bottom_z"]), "top_unreal_cm": cm(w["points"], w["top_z"])} for w in walls]},
                  f, ensure_ascii=False, indent=1)
    render(name, buildings, lanes, stairs, walls, h, roads, box)
    return {"buildings": len(buildings), "homes": sum(b["kind"] in HOMES for b in buildings),
            "floors_not_level": uneven, "overlaps": clash, "standing_on_a_road": on_road, "no_way_in": no_door, "cannot_be_reached": cut_off, "loose_path_ends": ends,
            "lane_walls": len(walls), "lane_walls_m": round(sum(LineString(w["points"]).length for w in walls if len(w["points"]) > 1)), "ok": not (uneven or clash or on_road or cut_off or no_door or ends)}


def render(name, buildings, lanes, stairs, walls, h, roads, box):
    y0, y1, x0, x1 = box[0].start, box[0].stop, box[1].start, box[1].stop
    town = [b for b in buildings if "at" not in b]
    near = Polygon(np.vstack([b["corners"] for b in town])).convex_hull.buffer(12).bounds
    views = {"": (x0, x1, y0, y1), "_close": (near[0], near[2], near[1], near[3])}
    ground = h[box]
    shade = LightSource(315, 45).hillshade(ndimage.gaussian_filter(ground, 0.6), vert_exag=1)
    for tag, (a, b, c, d) in views.items():
        fig, ax = plt.subplots(figsize=(15, 15 * (d - c) / (b - a) + 0.8), dpi=130)
        ax.imshow(np.clip((0.5 + 0.5 * shade)[..., None] * [0.95, 0.91, 0.82], 0, 1), extent=(x0 - 0.5, x1 - 0.5, y1 - 0.5, y0 - 0.5))
        ax.contour(np.arange(x0, x1), np.arange(y0, y1), ndimage.gaussian_filter(ground, 1), levels=np.arange(-10, 140, 5), colors="#8d7a5f", linewidths=0.5)
        unit = 72 * 14.2 / (b - a)                                   # points on paper per game metre
        for r in roads:
            q = np.array(r["points_game_m"])
            ax.plot(q[:, 0], q[:, 1], color="#7a4a2a", lw=r["width_m"] * unit, solid_capstyle="round")
        for k in lanes:
            ax.plot(*k["points"].T, color="#efe3c8", lw=k["width_m"] * unit, solid_capstyle="butt")
        for k in stairs:
            ax.plot(*k["points"].T, color="#d8b04a", lw=k["width_m"] * unit, solid_capstyle="butt")
        for w in walls:
            ax.plot(*w["points"].T, color="#3a2f27", lw=0.7 * unit)
        for q in buildings:
            ax.fill(*q["corners"].T, facecolor=COLORS[q["kind"]], edgecolor="#2b2119", lw=0.7)
            cx, cy = q["corners"].mean(0)
            if a < cx < b and c < cy < d and (tag or "at" in q or q["size_m"][0] * q["size_m"][1] > 150):
                ax.text(cx, cy, q["code"], ha="center", va="center", fontsize=7 if tag else 6)
        ax.set(xlim=(a, b), ylim=(d, c), xlabel="game metres east", ylabel="game metres south", title=name)
        fig.tight_layout()
        fig.savefig(RENDERS / f"stage16_{name.lower().replace(' ', '_')}{tag}.png")
        plt.close(fig)


README_ROW = "| `towns/gamla.json`, `towns/arbel_village.json` | Every house, public building, lane and stair of the two hill towns, with corners and floor heights |"
README_SECTION = """## Hill towns

`towns/gamla.json` and `towns/arbel_village.json` say where everything stands. The heightmap already has a level floor cut for every building with `ground_is_level`, so set each house at its `floor_z_cm`. Within a metre of a downhill wall the ground drops away under the floor, so every house needs its own floor slab. A building over two or three levels has one entry in `floors` for each. The back wall of a house stands against the cut hillside, and the roof is about level with the ground behind it. Build stone steps along every line in `stairs`: the ground under them is a plain slope. `lane_walls` are dry stone walls beside the lanes and steps and along the fronts of the terraces, each with a bottom line and a top line down its middle. Build them `lane_walls_thick_m` thick: they hide the metre of slope the grid needs for every sharp step. Each floor's `foundation_bottom_z_cm` says how far down its walls must go so they meet the ground on the downhill side. `code` matches the household lists in the plan doc.
"""


def add_to_readme(path):
    text = path.read_text(encoding="utf-8")
    if "## Hill towns" in text:
        return
    lines = text.splitlines()
    last = max(i for i, line in enumerate(lines) if line.startswith("| `edge/"))
    lines.insert(last + 1, README_ROW)
    path.write_text("\n".join(lines).rstrip("\n") + "\n\n" + README_SECTION, encoding="utf-8")
