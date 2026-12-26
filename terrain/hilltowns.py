"""Towns built in rows on a real hillside: Gamla and Arbel village.

Each town is laid out in rows parallel to its main street, which follows the
slope. `s` is the distance along the street from its start and `t` the
distance from it, positive downhill. params.json `hill_towns` holds each
street, its rows and what stands in them; this module turns them into
rectangles in game metres and cuts one level floor per building.

Used by Stage 3 (the ground), Stage 8 (roads go round the houses) and
Stage 16 (the files and checks).
"""

import numpy as np
from scipy import ndimage
from shapely import contains_xy, line_locate_point, points
from shapely.geometry import LineString, Polygon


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
    stairs = [{"width_m": cfg["stair_width_m"],
               "points": np.array([street.at(k["s"], t)[0] for t in np.linspace(k["from_t"], k["to_t"], 8)])}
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


def shape_ground(h, cfg):
    """Lay the lanes along the slope and cut a level floor for every building."""
    street, buildings, lanes, stairs = layout(cfg)
    town = [b for b in buildings if "at" not in b]
    ys, xs = zip(*[(p[1], p[0]) for b in town for p in b["corners"]])
    y0, y1, x0, x1 = int(min(ys)) - 25, int(max(ys)) + 25, int(min(xs)) - 25, int(max(xs)) + 25
    box = (slice(y0, y1), slice(x0, x1))
    calm = h.copy()
    calm[box] = ndimage.gaussian_filter(h[y0 - 20:y1 + 20, x0 - 20:x1 + 20], cfg["smooth_sigma_m"])[20:-20, 20:-20]
    out = h.copy()
    lane_z, beds = {}, []
    for k in lanes:                                                    # along the hill: level across, gentle along
        z = np.array([ndimage.map_coordinates(calm, [[p[1]], [p[0]]], order=1)[0] for p in k["points"]])
        z = ndimage.gaussian_filter1d(z, 3, mode="nearest")
        lane_z[k["name"]] = (k["points"], z)
        line = LineString(k["points"])
        yy, xx = cells(h.shape, line.buffer(k["width_m"] / 2 + 0.6, cap_style=2))
        step = np.hypot(*np.diff(k["points"], axis=0).T)
        along = np.concatenate([[0], np.cumsum(step)])
        beds.append((yy, xx, np.interp(line_locate_point(line, points(xx, yy)), along, z)))
    levels = floor_heights(calm, buildings, cfg, lane_z)
    for grow in (0.5, 0.0):                                            # a little room round each floor, then the lanes, then the floors
        if grow == 0:
            for yy, xx, z in beds:
                out[yy, xx] = z
        for b, zs in zip(buildings, levels):
            if b.get("floor") is False:                                # stands on the ground as it is
                continue
            for f, z in zip(b["floors"], zs):
                yy, xx = cells(h.shape, f, grow)
                out[yy, xx] = np.minimum(out[yy, xx], z) if grow else z   # room is only ever dug out, never piled up against a wall
    return out, levels
