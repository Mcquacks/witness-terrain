"""Turn the lists of plotted homes into layouts Stage 21 can shape the ground for.

Usage:
    python tools/home_layout.py <houses checkout> <folder with the lists>

The lists say which finished house stands where. Walls, windows and doors come
from the same models in layouts/capernaum.json (left and right changed over for
a mirrored one that does not stand there) and, for the small terraced houses,
from their export manifests. The homes in greek-and-town-houses.json take the
place of the ones first listed; theirs come from the manifests and presets of
the houses checkout. Writes layouts/placed/<area>_homes.json.
"""

import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from shapely.geometry import Point, Polygon, box
from shapely.ops import nearest_points, unary_union

ROOT = Path(__file__).resolve().parent.parent
LISTS = ("magdala", "tiberias", "hippos", "chorazin", "bethsaida", "farms")
TERRACED = "export-2026-12-27-terraced"
STOREY_M = 2.994
GREEK = "export-2027-01-01-greek"
REAR_WALL_M = 0.25                                                     # from the line of a wall to its face
INSTEAD = {("tiberias", "G2"): ("dsmall_4m", "The corner house, mirrored", 0)}      # e_4m is entered from above: below this road its floor would lie under the lake
TURN = {("tiberias", "D1"): (-1.2, "Dyers lane")}                       # its own court led through the dye yard: it fronts the lane like its neighbours
LANES = {"Dyers court": None,                                          # not needed once D1 faces the lane
         "Ridge lane": [[2197.3, 2033], [2198, 2040], [2203, 2046.5], [2212, 2047.6], [2240, 2048], [2262, 2046]]}      # round the potter's yard, not through it


def to_model(b, q):
    """Game metres to the plan of the model, x east, y north."""
    t = math.radians(b["yaw_ue_deg"])
    d = np.atleast_2d(np.asarray(q, float)) - b["origin_game_m"]
    return np.column_stack([d[:, 0] * math.cos(t) + d[:, 1] * math.sin(t), d[:, 0] * math.sin(t) - d[:, 1] * math.cos(t)])


def to_game(b, q):
    t = math.radians(b["yaw_ue_deg"])
    q = np.atleast_2d(np.asarray(q, float))
    return np.column_stack([b["origin_game_m"][0] + q[:, 0] * math.cos(t) + q[:, 1] * math.sin(t), b["origin_game_m"][1] + q[:, 0] * math.sin(t) - q[:, 1] * math.cos(t)])


def known_models():
    """Every house model that stands in Capernaum, in its own plan."""
    out = {}
    for b in json.loads((ROOT / "layouts/capernaum.json").read_text(encoding="utf-8"))["buildings"]:
        m = {"release": b.get("release"), "openings": [{**q, "at": to_model(b, q["at"])[0]} for q in b.get("openings", [])]}
        for k in ("outline_game_m", "lower_level_game_m", "upper_level_game_m"):
            if k in b:
                m[k] = to_model(b, b[k])
        out.setdefault(b["model"], m)
    return out


def small_terraced(checkout, name):
    """A small house with its back in the hill: the only openings are in front."""
    d = json.loads((Path(checkout) / f"export/village_e/{name}.json").read_text(encoding="utf-8"))
    whole = Polygon(np.array(d["outline_ue_cm"]) * [0.01, -0.01]).buffer(0)
    whole = whole.buffer(-0.35, join_style="mitre").buffer(0.35, join_style="mitre").simplify(0.12)
    x0, y0, x1, _ = whole.bounds
    front = [{"at": np.array([x, y0]), "half_width_m": 0.5, "bottom_m": 0.0, "kind": "front"} for x in np.arange(x0 + 0.5, x1, 1.0)]
    return {"release": TERRACED, "outline_game_m": np.array(whole.exterior.coords), "openings": front, "buried_to_m": 2.4, **({"door_up_m": STOREY_M} if d["street_door"]["side"] == "north" else {})}


ROOM_BESIDE = {("hippos", "A2"): 1.5}      # the rock is cut back from its windows


def outline(checkout, name):
    """What a finished house covers, without the spouts and beam ends that stick out."""
    d = json.loads((Path(checkout) / f"export/village_{name[0]}/{name}.json").read_text(encoding="utf-8"))
    g = Polygon(np.array(d["outline_ue_cm"]) * [0.01, -0.01]).buffer(0)
    return d, g.buffer(-0.35, join_style="mitre").buffer(0.35, join_style="mitre").simplify(0.05)


def finished(checkout, name):
    """A Greek home or a large town house, from its manifest and its preset. The whole front stays free."""
    d, whole = outline(checkout, name)
    base = d["mirror_of"] or name
    plan = json.loads((Path(checkout) / f"presets/{base}.json").read_text(encoding="utf-8"))
    width = d["plot_cm"][0] / 100
    flip = (lambda q: [width - q[0], q[1]]) if d["mirror_of"] else (lambda q: q)
    x0, y0, x1, _ = whole.bounds
    front = [{"at": np.array([x, y0]), "half_width_m": 0.5, "bottom_m": 0.0, "kind": "front"} for x in np.arange(x0 + 0.5, x1, 1.0)]

    def outside(plan, shape, level):
        return [{"at": np.array(flip(q["at"])), "half_width_m": q["width"] / 2, "bottom_m": float(q.get("sill", 0)), "kind": q["kind"], **({"level": level} if level else {})}
                for q in plan["openings"] if "at" in q and shape.exterior.distance(Point(flip(q["at"]))) < 0.65 and flip(q["at"])[1] > y0 + 1]
    m = {"release": GREEK, "outline_game_m": np.array(whole.exterior.coords)}
    if name[0] == "t":                                                 # two levels: the lower rooms in front, with the shaft of the stairs behind them
        _, up = outline(checkout, name.removesuffix("m") + ("um" if name.endswith("m") else "u"))
        above = json.loads((Path(checkout) / f"presets/{base}u.json").read_text(encoding="utf-8"))
        walls = {q["id"]: q for q in plan["walls"]}
        back = max(q["a"][1] for q in plan["walls"] if q["group"] == "back_rooms" and q["a"][1] == q["b"][1] and q["b"][0] - q["a"][0] > width / 2) + REAR_WALL_M
        shaft = [flip(walls[k]["a"])[0] for k in ("shaft_w", "shaft_e")]
        low = unary_union([whole.intersection(box(x0, y0, x1, back)), box(min(shaft) - 0.25, back - 0.1, max(shaft) + 0.25, walls["shaft_n"]["a"][1] + 0.2)])
        both = whole.union(up).buffer(0)
        high = both.difference(box(x0 - 1, y0 - 1, x1 + 1, back)).buffer(-0.05).buffer(0.05)
        m.update(outline_game_m=np.array(both.exterior.coords), lower_level_game_m=np.array(low.exterior.coords), upper_level_game_m=np.array(max(getattr(high, "geoms", [high]), key=lambda g: g.area).exterior.coords))
        m["openings"] = [{**q, "level": "lower"} for q in front] + outside(above, up, "upper")
    else:
        m["openings"] = front + outside(plan, whole, None)
    other = [q for q in plan["openings"] if "at" in q and q["at"][1] < y0 + 1 and q["id"] != "street_door" and (q["kind"] == "door" or q["id"].startswith("shop"))]
    m["more_ways_in"] = [{"at": np.array([flip(q["at"])[0], y0]), "width_m": q["width"]} for q in other]      # shop, store and work doors, and counters
    return m


def mirrored(m, width):
    flip = lambda q: np.column_stack([width - np.atleast_2d(q)[:, 0], np.atleast_2d(q)[:, 1]])  # noqa: E731
    return {**m, **{k: flip(v) for k, v in m.items() if k.endswith("game_m")}, "openings": [{**q, "at": flip(q["at"])[0]} for q in m["openings"]]}


def model_of(known, checkout, h):
    name = h["model"]
    if name[0] in "fgs" or name[:3] in ("t_4", "t_5"):
        return finished(checkout, name)
    if name.startswith("e_"):
        return small_terraced(checkout, name)
    if name in known:
        return known[name]
    other = known[name[:-1] if name.endswith("m") else name + "m"]
    whole = Polygon(to_model(h, h["outline_game_m"])).buffer(0)      # the plot's width is what makes the mirror image fit
    fits = lambda w: Polygon(mirrored(other, w)["outline_game_m"]).buffer(0).symmetric_difference(whole).area  # noqa: E731
    return mirrored(other, min(np.arange(5, 30, 0.05), key=fits))


def main(checkout, folder):
    known = known_models()
    later = {(h["town"], h["code"]): h for h in json.loads((Path(folder) / "greek-and-town-houses.json").read_text(encoding="utf-8"))["homes"]}
    for name in LISTS:
        d = json.loads((Path(folder) / f"{name}.json").read_text(encoding="utf-8"))
        twice = {c for c, n in Counter(h["code"] for h in d["homes"]).items() if n > 1}
        out = []
        for h in d["homes"]:
            if (name, h["code"]) in INSTEAD:                           # another model on the same spot, its front to the same road
                model, title, turn = INSTEAD[name, h["code"]]
                h = {**h, "model": model, "title": title, "yaw_ue_deg": round((h["yaw_ue_deg"] + turn + 180) % 360 - 180, 2)}
                middle = Polygon(to_game(h, known[model]["outline_game_m"])).centroid.coords[0]
                h["origin_game_m"] = [round(o + c - q, 2) for o, c, q in zip(h["origin_game_m"], h["center_game_m"], middle)]
                same = next(q for q in d["homes"] if q["model"] == model)     # the street door of the same model elsewhere in this town
                h.update({k: to_game(h, to_model(same, same[k])[0])[0].tolist() for k in ("street_door_game_m", "front_step_game_m")})
            if (name, h["code"]) in TURN:                              # turned on the spot
                yaw, lane = TURN[name, h["code"]]
                local = {k: to_model(h, h[k])[0] for k in ("street_door_game_m", "front_step_game_m", "center_game_m")}
                h = {**h, "yaw_ue_deg": yaw, "on_lane": lane}
                by = np.array(h["center_game_m"]) - to_game(h, local["center_game_m"])[0]
                h["origin_game_m"] = np.round(np.array(h["origin_game_m"]) + by, 2).tolist()
                h.update({k: to_game(h, local[k])[0].tolist() for k in ("street_door_game_m", "front_step_game_m")})
            if (name, h["code"]) in later:                             # its finished house
                q = later[name, h["code"]]
                title = json.loads((Path(checkout) / f"export/village_{q['model'][0]}/{q['model']}.json").read_text(encoding="utf-8"))["title"]
                h = {k: v for k, v in h.items() if k not in ("upper_model", "shares_wall_with")} | {k: q[k] for k in ("model", "origin_game_m", "yaw_ue_deg", "street_door_game_m")} | {"front_step_game_m": q["front_game_m"], "title": title.removesuffix(", street level")}
                if q["model_upper"]:
                    h.update(upper_model=q["model_upper"], upper_m=q["upper_level_higher_by_m"])
            m = model_of(known, checkout, h)
            ring = lambda k: np.round(to_game(h, m[k]), 2).tolist()  # noqa: E731,B023
            shape = Polygon(ring("outline_game_m")).buffer(0)
            step, door = np.array(h["front_step_game_m"]), np.array(h["street_door_game_m"])
            if math.dist(step, door) > 4:                              # the door is across its own court, or up at the back: the way in is at the edge
                door = np.array(nearest_points(shape, Point(step))[0].coords[0])
            out_ = (step - door) / max(np.hypot(*(step - door)), 1e-9)
            code = f"home_{h['town'][0]}{h['code']}" if h["code"] in twice else f"home_{h['code']}"
            b = {"code": code, "who": h["household"], "model": h["model"], "title": h["title"], "when": "always", "release": m["release"],
                 "origin_game_m": h["origin_game_m"], "yaw_ue_deg": h["yaw_ue_deg"], "way_in_game_m": np.round(door, 2).tolist(), "mirrored": h["model"].endswith("m"), "plan_width_m": 0, "kind": "walled",
                 "plot_game_m": ring("outline_game_m"), "footprint_game_m": ring("outline_game_m"), "on_lane": h["on_lane"],
                 "gates": [{"at": np.round(door, 2).tolist(), "out": np.round(out_, 3).tolist()}],
                 "openings": [{**{k: v for k, v in q.items() if k != "at"}, "at": np.round(to_game(h, q["at"])[0], 2).tolist()} for q in m["openings"]]}
            b.update({k: m[k] for k in ("buried_to_m", "door_up_m") if k in m})
            if "town" in h:
                b["town"] = h["town"]
            if m.get("more_ways_in"):
                south = to_game(h, [0, -1])[0] - to_game(h, [0, 0])[0]
                b["more_ways_in"] = [{"at": np.round(to_game(h, q["at"])[0], 2).tolist(), "out": np.round(south, 3).tolist(), "width_m": q["width_m"]} for q in m["more_ways_in"]]
            if (name, h["code"]) in ROOM_BESIDE:                       # level ground along the walls with windows, but not in front
                wide = ROOM_BESIDE[name, h["code"]]
                x0, y0, x1, y1 = Polygon(m["outline_game_m"]).bounds
                b["level_game_m"] = np.round(to_game(h, [[x0 - wide, y0 + 2], [x1 + wide, y0 + 2], [x1 + wide, y1 + wide], [x0 - wide, y1 + wide]]), 2).tolist()
            if h.get("shares_wall_with"):
                b["shares_wall_with"] = f"home_{h['shares_wall_with']}"
            if "upper_model" in h:
                b.update(model_upper=h["upper_model"], upper_floor_above_lower_m=round(h.get("upper_m", STOREY_M), 3))
            if "lower_level_game_m" in m:
                b.update(lower_level_game_m=ring("lower_level_game_m"), upper_level_game_m=ring("upper_level_game_m"))
            if (name, h["code"]) in later and "ritual_bath_hole" in later[name, h["code"]]:
                b["holes_game_m"] = [later[name, h["code"]]["ritual_bath_hole"]["outline_game_m"]]
            out.append(b)
        streets = [{**k, "points_game_m": LANES.get(k["name"], k["points_game_m"])} for k in d["new_lanes"] if LANES.get(k["name"], k)]
        result = {"area": f"{name} homes", "units": "game metres, x east, y south", "buildings": out, "streets": streets, "paths": []}
        text = json.dumps(result, ensure_ascii=False, indent=1)
        (ROOT / f"layouts/placed/{name}_homes.json").write_text(text + "\n", encoding="utf-8", newline="\n")
        print(name, len(out))


if __name__ == "__main__":
    main(*sys.argv[1:3])
