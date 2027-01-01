"""Turn a list of placed buildings into a layout Stage 20 can shape the ground for.

Usage:
    python tools/placed_layout.py <buildings checkout> <placing list.json> <name> [--old-streets]

The list says which model stands where. The drawn plans, in the `buildings`
package of the peters-house-capernaum repo, say where each model has walls.
Writes layouts/placed/<name>.json, everything in game metres.
"""

import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parent.parent
ROOM = 0.75        # half the widest doorway: gaps up to 1.5 m are closed to find a building's outline
INTO_THE_HILL = ("tomb", "oldtombs", "quarry", "limekiln", "theater", "philip", "caves", "armory", "flour")      # no windows at the back: the hill may cover it
IN_ROCK = ("tomb", "oldtombs", "philip", "caves", "armory", "cupcave", "dove2")      # rooms cut in a block of rock that comes with the model: the hill stays over it
OPEN_GROUND = {"bethsaida": ["PH"], "chorazin": ["T1", "T2"], "magdala": ["T1", "T2"]}      # the hill is lower than the model's rock here, so earth is banked up against it instead
SOFT = ("wood", "reed", "cloth", "goods")
REDRAWN = ("cupcave",)      # the plan grew after the lists were made
YARD_M2 = 40       # a plot this big is levelled as a whole; anything smaller is a single thing


def plan_of(plans, key):
    """The plan and whether the model is its mirror image."""
    if key in plans:
        return plans[key], False
    if key.removesuffix("_m") in plans:
        return plans[key.removesuffix("_m")], True
    raise SystemExit(f"No plan called {key}")


def largest(g):
    return max(getattr(g, "geoms", [g]), key=lambda q: q.area)


def outline(shapes, tall):
    """The outside of the walled part of a plan, doorways closed."""
    parts = [Polygon(s["pts"]).buffer(0) for s in shapes if s["z0"] < 0.4 and s["z1"] > tall and s["solid"] and s["col"] not in SOFT]
    if not parts:
        return None, None
    walls = unary_union(parts)
    closed = walls.buffer(ROOM, join_style="mitre").buffer(-ROOM, join_style="mitre")
    whole = Polygon(largest(closed).exterior)
    if whole.area < 0.6 * walls.convex_hull.area:
        whole = walls.convex_hull
    return whole, walls


def gaps(whole, walls):
    """Doorways and open fronts: where the outline has no wall, as (point, half width)."""
    ring = LineString(whole.exterior.coords)
    out = []
    left = ring.difference(walls.buffer(0.15))
    for g in getattr(left, "geoms", [left]):
        if g.length < 0.5:
            continue
        n = max(int(math.ceil(g.length / 1.5)), 1)
        out += [(g.interpolate((i + 0.5) / n, normalized=True).coords[0], g.length / n / 2) for i in range(n)]
    return out


def gates(plan, plot, way_in):
    """Where a path can come into an open plot, as (point on its edge, way out)."""
    fence = [Polygon(s["pts"]).buffer(0) for s in plan.shapes if s["col"] in ("wall", "thorn", "stone") and s["solid"] and s["z0"] < 0.4 and s["z1"] > 0.6]
    fence = unary_union(fence)
    ring = LineString(plot.exterior.coords)
    middle = np.array(plot.centroid.coords[0])
    if not fence.is_empty and fence.convex_hull.area > 0.5 * plot.area:
        closed = fence.buffer(1.1).buffer(-1.1)
        closed = Polygon(largest(closed).exterior)
        if closed.area > 0.4 * plot.area:                              # fenced all round: only its own gate
            doors = [p for p, w in gaps(closed, fence)]
            if doors:
                p = np.array(min(doors, key=lambda q: math.dist(q, way_in)))
                edge = np.array(ring.interpolate(ring.project(Point(p))).coords[0])
                out = edge - p if math.dist(edge, p) > 0.1 else p - middle
                return [(edge, out / np.hypot(*out))]
    out = []
    corner = np.asarray(plot.exterior.coords)
    for a, b in zip(corner[:-1], corner[1:]):
        for t in (0.25, 0.5, 0.75):
            p = a + (b - a) * t
            n = np.array([(b - a)[1], -(b - a)[0]]) / np.hypot(*(b - a))
            n = n if np.dot(p - middle, n) > 0 else -n
            if fence.is_empty or not fence.intersects(LineString([p, p - n * 1.5]).buffer(0.6)):
                out.append((p, n))
    return out


def main(checkout, source, name, old_streets=False):
    sys.path.insert(0, checkout)
    import buildings.plans as drawn
    plans = {p.key: p for p in drawn.every()}
    special = json.loads((ROOT / "layouts/placed/models.json").read_text(encoding="utf-8"))
    data = json.loads(Path(source).read_text(encoding="utf-8"))
    turns = json.loads((ROOT / "layouts/placed/turned.json").read_text(encoding="utf-8")).get(name, {})
    swaps = Path(source).parent / "mirrors.json"                       # pieces that repeat side by side are mirrored: same origin and turn
    swaps = {q["code"]: q for q in json.loads(swaps.read_text(encoding="utf-8"))["swaps"] if q["town"] == Path(source).stem} if swaps.exists() else {}
    out, seen = [], set()
    for b in data["buildings"]:
        listed_mirrored = plan_of(plans, b["model"])[1]
        if b["code"] in swaps and math.dist(b["origin_game_m"], swaps[b["code"]]["origin_game_m"]) < 0.5:      # some codes are used twice
            b = {**b, **{k: swaps[b["code"]][k] for k in ("model", "way_in_game_m")}}
        plan, mirror = plan_of(plans, b["model"])
        if b["code"] in turns:                                         # its door faced a wall: turned on the spot. Or it stood on a road: put down elsewhere
            to = turns[b["code"]]
            turn = to["turn"] if "turn" in to else to["yaw"] - b["yaw_ue_deg"]
            a, (cx, cy) = math.radians(turn), b["center_game_m"]
            if "origin" in to:                                         # turning about the centre carries the origin along
                qx, qy = b["origin_game_m"][0] - cx, b["origin_game_m"][1] - cy
                go = (to["origin"][0] - cx - qx * math.cos(a) + qy * math.sin(a), to["origin"][1] - cy - qx * math.sin(a) - qy * math.cos(a))
            else:
                go = (0, 0)

            def turned(q):
                return [go[0] + cx + (q[0] - cx) * math.cos(a) - (q[1] - cy) * math.sin(a), go[1] + cy + (q[0] - cx) * math.sin(a) + (q[1] - cy) * math.cos(a)]

            b = {**b, "yaw_ue_deg": round((b["yaw_ue_deg"] + turn + 180) % 360 - 180, 2), "outline_game_m": [turned(q) for q in b["outline_game_m"]],
                 **{k: [round(v, 2) for v in turned(b[k])] for k in ("origin_game_m", "way_in_game_m")}}
        t = math.radians(b["yaw_ue_deg"])
        ox, oy = b["origin_game_m"]
        width = plan.box[0] + plan.box[2]

        def world(q):
            q = np.atleast_2d(np.asarray(q, float))
            x, y = width - q[:, 0] if mirror else q[:, 0], q[:, 1]
            return np.column_stack([ox + x * math.cos(t) + y * math.sin(t), oy + x * math.sin(t) - y * math.cos(t)])

        code = b["code"]
        if code in seen:                                               # the lists use some codes twice
            code += "-2"
            print(f"{b['code']} is used twice: {b['who']} becomes {code}")
        seen.add(code)

        def drawn_at(q):
            d = np.asarray(q, float) - (ox, oy)
            x, y = d[:, 0] * math.cos(t) + d[:, 1] * math.sin(t), d[:, 0] * math.sin(t) - d[:, 1] * math.cos(t)
            return np.column_stack([width - x if listed_mirrored else x, y])

        plot = Polygon(drawn_at(b["outline_game_m"])).buffer(0)
        if plan.key in REDRAWN:
            plot = box(*plan.box)
        more = special.get(plan.key, {})
        whole, walls = outline(plan.shapes, 1.9)
        solid = [Polygon(s["pts"]).buffer(0) for s in plan.shapes if s["z0"] < 0.4 and s["z1"] > 0.05 and s["col"] != "ground"]
        walled = whole is not None and whole.area > 5 and whole.area > 0.12 * plot.area
        walled = walled and not plan.key.startswith("empty")           # a ruin's walls hold nothing up
        if b["when"] != "always" and "in place of" in b["when"]:
            kind = "none"
        elif plan.key.startswith("gate_"):
            kind = "gate"                                              # stands across a field path
        elif "lie" in more:
            kind = "shore" if more["water"] is not None else "slope"
        else:
            kind = "walled" if walled else "small" if plot.area < YARD_M2 and not more.get("holes") else "yard"
        rock = None
        if plan.key.startswith(IN_ROCK) and code not in OPEN_GROUND.get(name, []) and "already shaped for" not in (b.get("ground_note") or ""):
            parts = [s for s in plan.shapes if s["col"] in ("rock", "white") and s["z0"] < 0.4 and s["z1"] > 1.9 and s["solid"]]
            rock, rock_top = unary_union([Polygon(s["pts"]).buffer(0) for s in parts]).convex_hull, max(s["z1"] for s in parts)
            kind = "cave" if kind == "walled" else kind
        foot = rock if rock is not None else whole if kind == "walled" else unary_union(solid).convex_hull if kind in ("small", "gate") else plot
        if kind == "yard" and "already shaped for" in (b.get("ground_note") or ""):      # tight between the houses of a hill town: only what is built
            built = [Polygon(s["pts"]).buffer(0) for s in plan.shapes if s["col"] != "ground"]
            foot = plot = unary_union(built).convex_hull.buffer(0.4, join_style="mitre").intersection(plot)
        tall = [s["z1"] for s in plan.shapes if s["z0"] < 0.4 and s["z1"] > 1.9 and s["solid"] and s["col"] not in SOFT]
        entry = {"code": code, **{k: b[k] for k in ("who", "model", "title", "when", "origin_game_m", "yaw_ue_deg", "way_in_game_m")}, "mirrored": mirror, "plan_width_m": round(float(width), 3), "kind": kind,
                 "plot_game_m": np.round(world(plot.exterior.coords)[:-1], 2).tolist(), "footprint_game_m": np.round(world(foot.simplify(0.05).exterior.coords)[:-1], 2).tolist()}
        apron = None
        if kind == "walled" and not plan.key.startswith(("gate", "fold")):       # paving and work yards in front of the walls are level too; a sheepfold lies with the hill
            floor = unary_union([Polygon(s["pts"]).buffer(0) for s in plan.shapes if s["col"] not in ("ground", "land", "lake", "hole") and s["z0"] < 0.5 and s["z1"] > -0.03])
            if floor.difference(whole.buffer(0.3)).area > 4:
                apron = Polygon(largest(unary_union([whole, floor]).buffer(1.5, join_style="mitre").buffer(-1.5, join_style="mitre")).exterior)
                entry["level_game_m"] = np.round(world(apron.simplify(0.1).exterior.coords)[:-1], 2).tolist()
        t_out = lambda n: np.round(world(n)[0] - world((0, 0))[0], 3).tolist()  # noqa: E731
        if kind == "walled" and plan.key.startswith(INTO_THE_HILL):
            entry["buried_to_m"] = round(min(float(np.median(tall)) - 0.3, 5), 2)
        if rock is not None:
            entry["rock_game_m"], entry["rock_top_m"] = np.round(world(rock.simplify(0.05).exterior.coords)[:-1], 2).tolist(), rock_top
        note = b.get("ground_note") or ""
        ready = re.search(r"already shaped for (.+), floor ([-\d.]+) m", note)
        if ready:
            entry["stands_for"], entry["floor_m"] = ready[1], float(ready[2])
        if "already marked in area" in note:
            entry["marked_before"] = True
        way_in = plan.walk[0] if plan.walk else None
        if way_in and kind == "walled":
            doors = gaps(whole, walls)
            entry["openings"] = [{"at": np.round(world(p)[0], 2).tolist(), "half_width_m": round(w, 2)} for p, w in doors]
            ring = whole.exterior
            edge = np.array(ring.interpolate(ring.project(Point(way_in))).coords[0])
            n = np.array(way_in) - edge
            if whole.contains(Point(way_in)) or np.hypot(*n) < 0.1:
                n = edge - np.array(whole.centroid.coords[0])
            while apron is not None and apron.buffer(0.2).contains(Point(way_in)):      # the path comes as far as the paving
                way_in = tuple(np.array(way_in) + 0.25 * n / np.hypot(*n))
            entry["gates"] = [{"at": np.round(world(way_in)[0], 2).tolist(), "out": t_out(n / np.hypot(*n))}]
        elif way_in and kind == "cave":
            at = np.array(rock.exterior.interpolate(rock.exterior.project(Point(way_in))).coords[0])
            n = np.array(way_in) - at if not rock.contains(Point(way_in)) else at - np.array(way_in)
            entry["gates"] = [{"at": np.round(world(way_in)[0], 2).tolist(), "out": t_out(n / np.hypot(*n))}]
        elif way_in and kind in ("yard", "shore", "slope"):
            entry["gates"] = [{"at": np.round(world(p)[0], 2).tolist(), "out": t_out(n)} for p, n in gates(plan, plot, way_in)]
        out.append(entry)
        if not box(*plan.box).buffer(0.6).contains(plot):
            print(code, b["model"], "the list has another size for this plan")
    result = {"area": data["area"], "units": "game metres, x east, y south", "buildings": out,
              "streets": [] if old_streets else data.get("streets", []),
              "paths": [{"name": p["name"].split(":")[0], "from": p["points_game_m"][0], "to": p["points_game_m"][-1], "width_m": p["width_m"]} for p in data["paths_wanted"]]}
    path = ROOT / f"layouts/placed/{name}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(name, {k: [b["code"] for b in out if b["kind"] == k] for k in ("walled", "yard", "shore", "slope", "small", "gate", "cave", "none")})


if __name__ == "__main__":
    main(*sys.argv[1:4], old_streets="--old-streets" in sys.argv)
