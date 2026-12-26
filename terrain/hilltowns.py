"""Towns built in rows on a real hillside: Gamla and Arbel village.

Each town is laid out in rows parallel to its main street, which follows the
slope. `s` is the distance along the street from its start and `t` the
distance from it, positive downhill. params.json `hill_towns` holds each
street, its rows and what stands in them; this module turns them into
rectangles in game metres and shapes the ground: level lanes, straight
flights of steps, and each row of houses on one terrace, with no loose bank
left standing between neighbours.

The grid has one point per metre, so a sharp step always comes out as a slope
about a metre wide. Every such slope is kept where something covers it: under a
house floor, or under the retaining wall in the strip beside a lane.

Used by Stage 3 (the ground), Stage 8 (roads go round the houses) and
Stage 16 (the files and checks).
"""

import numpy as np
from scipy import ndimage
from shapely import contains_xy, distance, line_locate_point, points
from shapely.geometry import LineString, Polygon


PATH_EDGE_M = 0.5                                                      # level ground this far past the edge of a lane, under its wall
FLOOR_EDGE_M = 1.0                                                     # a floor is exactly level this far inside its walls


class Street:
    """The main street as a smooth curve, with places given by (s, t)."""

    def __init__(self, points, spacing=0.5):
        pts = np.array(points, float)
        for _ in range(4):                                             # round the corners, keep the ends
            pts = np.vstack([pts[:1], np.stack([0.75 * pts[:-1] + 0.25 * pts[1:],
                                                0.25 * pts[:-1] + 0.75 * pts[1:]], 1).reshape(-1, 2), pts[-1:]])
        self.line = LineString(pts)
        self.length = self.line.length

    def at(self, s, t=0.0):
        """Point at (s, t), and the unit vectors along the street and downhill."""
        on = np.clip(s, 0, self.length)
        a, b = (np.array(self.line.interpolate(np.clip(on + d, 0, self.length)).coords[0]) for d in (-3, 3))
        along = (b - a) / np.hypot(*(b - a))
        down = np.array([-along[1], along[0]])
        base = np.array(self.line.interpolate(on).coords[0]) + along * (s - on)
        return base + down * t, along, down

    def box(self, s, t0, t1, width):
        """A rectangle `width` along the street and from t0 to t1 across it."""
        c, along, down = self.at(s, (t0 + t1) / 2)
        w, d = along * width / 2, down * abs(t1 - t0) / 2
        return [c - w - d, c + w - d, c + w + d, c - w + d]            # back left, back right, front right, front left

    def lane(self, t, s0, s1, step=2.0):
        n = max(2, int(round((s1 - s0) / step)) + 1)
        return np.array([self.at(s, t)[0] for s in np.linspace(s0, s1, n)])


def layout(cfg):
    """Every building, lane and stair of the town, in game metres."""
    street = Street(cfg["street"])
    rows = cfg["rows"]
    buildings = []
    for b in cfg["buildings"]:
        if "at" in b:                                                # outside the rows: a centre and the way it faces
            c, a = np.array(b["at"], float), np.radians(b["faces_deg"])
            down = np.array([np.cos(a), np.sin(a)])
            along = np.array([down[1], -down[0]])
            w, d = along * b["width_m"] / 2, down * b["depth_m"] / 2
            corners = np.array([c - w - d, c + w - d, c + w + d, c - w + d])
            buildings.append({**b, "corners": corners, "floors": [corners], "size_m": [b["width_m"], b["depth_m"]], "down": down})
            continue
        parts = [rows[r] for r in b["rows"]] if "rows" in b else b["floors_t"]
        t0, t1 = min(p[0] for p in parts), max(p[1] for p in parts)
        buildings.append({**b, "corners": np.array(street.box(b["s"], t0, t1, b["width_m"])),
                          "floors": [np.array(street.box(b["s"], *p, b["width_m"])) for p in parts],
                          "size_m": [b["width_m"], round(t1 - t0, 1)],
                          "down": street.at(b["s"])[2]})
    lanes = [{"name": k["name"], "width_m": k["width_m"], 
              "points": through(k["points"]) if "points" in k else street.lane(k["t"], k["from_s"], k["to_s"])}
             for k in cfg["lanes"]]
    stairs = [{"name": k.get("name", "Steps"), "width_m": k.get("width_m", cfg["stair_width_m"]),
               "points": through(k["points"], 1.0) if "points" in k else
               np.array([street.at(k["s"], t)[0] for t in np.linspace(k["from_t"], k["to_t"], max(8, int(abs(k["to_t"] - k["from_t"]))))])}
              for k in cfg["stairs"]]
    return street, buildings, lanes, stairs


def through(points, step=2.0):
    """A line through given points, with a point every couple of metres."""
    line = LineString(points)
    return np.array([line.interpolate(d).coords[0] for d in np.linspace(0, line.length, int(line.length / step) + 2)])


def cells(shape, poly, grow=0.0):
    p = Polygon(poly) if not hasattr(poly, "buffer") else poly
    p = p.buffer(grow, join_style=2) if grow else p
    x0, y0, x1, y1 = (int(np.floor(p.bounds[0])), int(np.floor(p.bounds[1])),
                      int(np.ceil(p.bounds[2])) + 1, int(np.ceil(p.bounds[3])) + 1)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    hit = contains_xy(p, xx, yy)
    return yy[hit], xx[hit]


def floor_heights(h, buildings, cfg, lane_z):
    """One level per floor. A house in a row takes its height from the lane it
    stands by (params `sits`: row -> lane and metres above it), so its door
    opens on the lane or on the roof of the house below. Anything else sits at
    the middle height of the ground it covers."""
    out = []
    for b in buildings:
        levels = []
        for k, f in enumerate(b["floors"]):
            yy, xx = cells(h.shape, f)
            middle = float(np.median(h[yy, xx]))
            rule = b["sits"][k] if "sits" in b else cfg["sits"].get(b["rows"][k]) if "rows" in b else None
            if rule:
                line, z = lane_z[rule[0]]
                c = np.mean(f, axis=0)
                level = float(z[np.hypot(*(line - c).T).argmin()]) + rule[1]
                levels.append(float(np.clip(level, middle - cfg["deepest_cut_m"], middle + b.get("highest_fill_m", cfg["highest_fill_m"]))))
            else:
                levels.append(middle + b.get("raise_m", 0.0))
        out.append(levels)
    return out


def gaps(street, buildings, cfg, levels):
    """The strips between neighbours in a row, from one floor's height to the next.

    Without these a sliver of the old hillside stands up between two houses."""
    out = []
    rows = {}
    for b, zs in zip(buildings, levels):
        if "at" in b:
            continue
        parts = [cfg["rows"][r] for r in b["rows"]] if "rows" in b else b["floors_t"]
        for (t0, t1), z in zip(parts, zs):
            rows.setdefault(round((t0 + t1) / 2 / 7), []).append((b["s"] - b["width_m"] / 2, b["s"] + b["width_m"] / 2, t0, t1, z))
    for row in rows.values():
        row.sort()
        for a, b in zip(row, row[1:]):
            wide = b[0] - a[1]
            t0, t1 = max(a[2], b[2]), min(a[3], b[3])
            if 0.02 < wide <= cfg["terrace_gap_m"] and t1 - t0 > 2:
                out.append({"corners": np.array(street.box((a[1] + b[0]) / 2, t0, t1, wide)), "z": (a[4], b[4])})
    return out


def line_distance(line, xx, yy):
    return distance(line, points(xx, yy))


def near_line(line, z, xx, yy):
    """Height of the nearest point of a path whose points have heights z."""
    along = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(np.asarray(line.coords), axis=0).T))])
    return np.interp(line_locate_point(line, points(xx, yy)), along, z)


def shape_ground(h, cfg):
    """Lay the lanes and steps along the slope and set every row on its terrace."""
    street, buildings, lanes, stairs = layout(cfg)
    everything = np.vstack([b["corners"] for b in buildings] + [k["points"] for k in lanes + stairs])
    x0, y0 = np.maximum(everything.min(0).astype(int) - 25, 20)
    x1, y1 = np.minimum(everything.max(0).astype(int) + 25, np.array(h.shape[::-1]) - 21)
    box = (slice(y0, y1), slice(x0, x1))
    calm = h.copy()
    calm[box] = ndimage.gaussian_filter(h[y0 - 20:y1 + 20, x0 - 20:x1 + 20], cfg["smooth_sigma_m"])[20:-20, 20:-20]
    out = h.copy()
    lane_z, paths = {}, []
    for k, given in zip(lanes, cfg["lanes"]):                          # along the hill: level across, gentle along
        z = ndimage.map_coordinates(calm, k["points"].T[::-1], order=1)
        if "from_lane" in given:                                       # a lane cut into the bank a fixed height above another
            name, above = given["from_lane"]
            line, below = lane_z[name]
            z = np.minimum(z, np.array([below[np.hypot(*(line - p).T).argmin()] for p in k["points"]]) + above)
        z = ndimage.gaussian_filter1d(z, 3, mode="nearest")
        for end in (0, -1):                                            # a lane that starts on another starts at its height
            for line, other in lane_z.values():
                d = np.hypot(*(line - k["points"][end]).T)
                if d.min() < 1.5:
                    fade = np.clip(1 - np.hypot(*(k["points"] - k["points"][end]).T) / 10, 0, 1)
                    z = z + (other[d.argmin()] - z[end]) * fade
        lane_z[k["name"]] = (k["points"], z)
        paths.append((k, z))
    for k, given in zip(stairs, cfg["stairs"]):                        # one even flight between the lanes it joins
        ends, flat = [], []
        for p in (k["points"][0], k["points"][-1]):
            d, z, half = min((np.hypot(*(lane_z[q["name"]][0] - p).T).min(), lane_z[q["name"]][1][np.hypot(*(lane_z[q["name"]][0] - p).T).argmin()], q["width_m"] / 2)
                             for q in lanes)
            on = d < 2.5
            ends.append(z if on else ndimage.map_coordinates(calm, [[p[1]], [p[0]]], order=1)[0])
            flat.append(half + PATH_EDGE_M if on else 0.0)             # the first step is at the lane's edge, not its middle
        along = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(k["points"], axis=0).T))])
        if "points" in given:                                          # a long winding flight lies on the hillside instead
            z = ndimage.gaussian_filter1d(ndimage.map_coordinates(calm, k["points"].T[::-1], order=1), 2, mode="nearest")
            back = along[-1] - along
            z = z + (ends[0] - z[0]) * np.clip(1 - (along - flat[0]) / 5, 0, 1) + (ends[1] - z[-1]) * np.clip(1 - (back - flat[1]) / 5, 0, 1)
            paths.append((k, z))
        else:
            paths.append((k, np.interp(along, [flat[0], along[-1] - flat[1]], ends)))
    levels = floor_heights(calm, buildings, cfg, lane_z)

    flights = [(LineString(k["points"]), z) for k, z in paths[len(lanes):]]
    for g in gaps(street, buildings, cfg, levels):                     # 1. the terrace between neighbours, or the steps that climb there
        yy, xx = cells(h.shape, g["corners"], 0.3)
        a, b = g["corners"][0], g["corners"][1]
        u = np.clip(((np.column_stack([xx, yy]) - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
        z = g["z"][0] * (1 - u) + g["z"][1] * u
        for line, flight in flights:
            if line.intersection(Polygon(g["corners"])).length > 2:
                z = near_line(line, flight, xx, yy)
        out[yy, xx] = z
    path_cells = np.zeros(h.shape, bool)
    for k, z in paths[::-1]:                                           # 2. steps, then lanes, so a lane stays level where steps meet it
        line = LineString(k["points"])
        yy, xx = cells(h.shape, line.buffer(k["width_m"] / 2 + PATH_EDGE_M))
        out[yy, xx] = near_line(line, z, xx, yy)
        path_cells[yy, xx] = True
    indoors = np.zeros(h.shape, bool)
    for b in buildings:
        indoors[cells(h.shape, b["corners"])] = True
    for k, z in paths:                                                 # the bank above a path starts a little further back
        line = LineString(k["points"])
        yy, xx = cells(h.shape, line.buffer(k["width_m"] / 2 + 1.5, cap_style=2))
        free = ~path_cells[yy, xx] & (indoors[yy, xx] | (line_distance(line, xx, yy) <= k["width_m"] / 2 + 1.0))
        yy, xx = yy[free], xx[free]
        out[yy, xx] = np.minimum(out[yy, xx], near_line(line, z, xx, yy))
    built = [(b, f, z) for b, zs in zip(buildings, levels) if b.get("floor") is not False for f, z in zip(b["floors"], zs)]
    for b, f, z in built:                                              # 3. floors: never heaped up against the inside of a wall
        yy, xx = cells(h.shape, f, -0.3 if b["kind"] == "open" else 0)
        if b["kind"] != "open":
            out[yy, xx] = np.minimum(out[yy, xx], z)
            yy, xx = cells(h.shape, f, -FLOOR_EDGE_M)
        out[yy, xx] = z
    for b, f, z in built:                                              # 4. and the bank dug back a metre from the outside of every wall
        yy, xx = cells(h.shape, f, 1.0)
        free = ~path_cells[yy, xx]
        out[yy[free], xx[free]] = np.minimum(out[yy[free], xx[free]], z)
    return out, levels
