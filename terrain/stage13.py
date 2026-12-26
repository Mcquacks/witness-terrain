"""Stage 13: shape the land.

Cuts the rivers and lays the road beds into the ground, so that nothing is
left to sculpt in Unreal. The earlier stages plan on the uncut land from
Stage 3 (load_heights); this one runs last and writes the finished heightmap.

1. Rivers (output/rivers.json): a rounded bed below the water surface, and
   banks that rise from the water until they meet the real ground. Where the
   ground beside the water is lower than the water, it is raised just enough
   to hold the river in.
2. Roads (output/roads.json): corners are rounded and the climb evened out,
   then a level bed as wide as the road is laid at its surface height, with
   verges that slope back to the real ground.
3. Fords: where a road crosses a river, the road runs down through the bank
   and over a raised bar in the bed, at the ford's depth.
4. Everything the other stages placed is set down on the finished ground.

The lake bed and shoreline are not changed by roads. A river only deepens the
lake bed at its mouth.

Outputs: output/heightmap.png and .r16 (finished), output/river_mask.png,
and new heights in every file that places things on the ground.
Checks: renders/stage13_report.json and renders/stage13_*.png.
"""

import json

import numpy as np
import shapely
from matplotlib import pyplot as plt
from matplotlib.colors import LightSource
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree
from shapely.geometry import LineString

from .common import OUTPUT, RENDERS, load_params
from .hilltowns import cells, layout
from .stage5 import decode, encode
from .stage8 import load_heights


def read(name):
    with open(OUTPUT / name, encoding="utf-8") as f:
        return json.load(f)


def sample(h, xy):
    xy = np.atleast_2d(np.asarray(xy, float))
    return ndimage.map_coordinates(h, [xy[..., 1], xy[..., 0]], order=1, mode="nearest")


def dense(points, step=0.5):
    """The line through [x, y, z] points, as points about `step` metres apart."""
    p = np.asarray(points, float)
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p[:, :2], axis=0).T))])
    t = np.linspace(0, s[-1], int(s[-1] / step) + 2)
    return np.column_stack([np.interp(t, s, p[:, i]) for i in range(3)])


def near(shape, line, reach):
    """Cells within `reach` of the line: rows, columns, distance, and the
    line's height at the nearest point."""
    x0, y0 = np.maximum(np.floor(line[:, :2].min(0) - reach).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(line[:, :2].max(0) + reach).astype(int) + 1, [shape[1], shape[0]])
    close = np.ones((y1 - y0, x1 - x0), bool)
    ix, iy = np.rint(line[:, :2]).astype(int).T
    ok = (ix >= x0) & (ix < x1) & (iy >= y0) & (iy < y1)
    close[iy[ok] - y0, ix[ok] - x0] = False
    rows, cols = np.nonzero(ndimage.distance_transform_edt(close) <= reach + 1)
    rows, cols = rows + y0, cols + x0
    d, k = cKDTree(line[:, :2]).query(np.column_stack([cols, rows]))
    keep = d <= reach
    return rows[keep], cols[keep], d[keep], line[k[keep], 2]


def back_to(old, new, out, start, reach):
    """Fade from the shaped ground back to the real ground, between `start`
    and `reach` metres out, so the shaping never ends in a step."""
    t = np.clip((out - start) / (reach - start), 0, 1)
    return new + (old - new) * t * t * (3 - 2 * t)


def cut_river(h, lake, river, p, steep):
    """Cut one river's bed and banks. Returns the cells under its water."""
    line = dense(np.asarray(river["points_unreal_cm"]) / 100)
    half = river["width_m"] / 2
    r, c, d, level = near(h.shape, line, half + p["bank_reach_m"])
    out = d - half                                                 # metres back from the water's edge
    old = h[r, c]
    bed = level - river["depth_m"] * (1 - np.clip(d / half, 0, 1) ** 3)
    high = level + p["bank_lip_m"] + np.maximum(p["bank_slope"], 1.4 * steep[r, c]) * out    # steeper at the foot of a hill
    low = level + p["bank_lip_m"] - 0.3 * np.maximum(out - p["bank_top_m"], 0)
    new = np.where(out <= 0, bed, back_to(old, np.clip(old, low, np.maximum(high, low)), out, p["bank_top_m"], p["bank_reach_m"]))
    h[r, c] = np.where(lake[r, c], np.minimum(old, np.where(out <= 0, bed, old)), new)
    wet = np.zeros(h.shape, bool)
    wet[r[out <= 0], c[out <= 0]] = True
    return wet & ~lake


def along(line):
    """Distance along the line to each of its points."""
    return np.concatenate([[0], np.cumsum(np.hypot(*np.diff(line[:, :2], axis=0).T))])


def ford_road(name, line, rivers, max_grade):
    """Bring a road's surface down to each ford and back up again."""
    line, s = line.copy(), along(line)
    for v in rivers:
        water = dense(np.asarray(v["points_unreal_cm"]) / 100)
        d, k = cKDTree(water[:, :2]).query(line[:, :2])
        for x in v["crossings"]:
            if x["road"] != name:
                continue
            m = int(np.hypot(*(line[:, :2] - x["at_game_m"]).T).argmin())
            wet = d < v["width_m"] / 2 * 0.6
            a = b = m
            while a > 0 and wet[a - 1]:
                a -= 1
            while b < len(line) - 1 and wet[b + 1]:
                b += 1
            floor = water[k[m], 2] - x["ford_depth_m"]
            back = np.maximum(np.maximum(s[a] - s, s - s[b]), 0)       # metres along the road from the water
            line[:, 2] = np.where(back == 0, floor, np.minimum(line[:, 2], floor + 0.8 * max_grade * back))
    return line


def soften(values, metres, step=0.5):
    """Smooth along a line, keeping both ends exactly where they are."""
    n = min(int(3 * metres / step), len(values) - 1)
    if n < 2:
        return values
    v = np.concatenate([2 * values[0] - values[n:0:-1], values, 2 * values[-1] - values[-2:-n - 2:-1]])
    return ndimage.gaussian_filter1d(v, metres / step, axis=0, mode="nearest")[n:n + len(values)]


def round_corners(planned, kinds, cfg):
    """Rounded lines for the planned roads, each still ending on the road it met."""
    lines = {n: soften(dense(p), cfg["round_m"][kinds[n]["name"]]) for n, p in planned.items()}
    for n, line in lines.items():
        for end in (0, -1):
            for other, p in planned.items():
                old = dense(p)[:, :2]
                d = np.hypot(*(old - line[end, :2]).T)
                k = int(d.argmin())
                if other == n or d[k] > kinds[other]["width_m"] / 2 + 1 or min(k, len(old) - 1 - k) < 10:
                    continue
                on = lines[other][:, :2]
                meet = on[np.hypot(*(on - line[end, :2]).T).argmin()]
                if np.hypot(*(meet - line[end, :2])) > 0.3:
                    lines[n] = np.vstack([[*meet, line[0, 2]], line]) if end == 0 else np.vstack([line, [*meet, line[-1, 2]]])
                    line = lines[n]
    return {n: dense(p) for n, p in lines.items()}


def even_out(line, grade, hold=()):
    """Take out climbs steeper than `grade`, sharing the change between cut and fill."""
    s, z = along(line), line[:, 2]
    up, down = z.copy(), z.copy()
    ds = np.diff(s) * grade
    for i in range(1, len(z)):
        up[i], down[i] = min(up[i], up[i - 1] + ds[i - 1]), max(down[i], down[i - 1] - ds[i - 1])
    for i in range(len(z) - 2, -1, -1):
        up[i], down[i] = min(up[i], up[i + 1] + ds[i]), max(down[i], down[i + 1] - ds[i])
    new = (up + down) / 2
    for i in hold:                                                     # places whose height is fixed
        room = grade * np.abs(s - s[i])
        new = np.clip(new, z[i] - room, z[i] + room)
    line[:, 2] = new
    return line


def join_ends(beds, kinds):
    """Where a road ends on another one, bring its end to that road's height."""
    names = list(beds)
    for i, name in enumerate(names):
        line, s = beds[name], along(beds[name])
        for end in (0, -1):
            best = None
            step = np.arange(len(line)) if end == 0 else np.arange(len(line))[::-1]
            for j, other in enumerate(names):
                if j == i:
                    continue
                o = beds[other]
                d, m = cKDTree(o[:, :2]).query(line[:, :2])
                inside = min(m[end], len(o) - 1 - m[end]) > 10         # it meets the other road part way along
                if d[end] <= kinds[other]["width_m"] / 2 + 1 and (inside or j > i) and (best is None or d[end] < best[0]):
                    on = d[step] <= (kinds[other]["width_m"] + kinds[name]["width_m"]) / 2 + 1
                    n = len(on) if on.all() else int(on.argmin())       # how long the two run as one
                    best = (d[end], step[:n], o[m[step[:n]], 2])
            if best:
                _, shared, z = best
                line[shared, 2] = z
                room = 0.95 * kinds[name]["max_grade"] * np.abs(s - s[shared[-1]])
                room[shared] = np.inf
                line[:, 2] = np.clip(line[:, 2], z[-1] - room, z[-1] + room)
    return beds


def lay_road(h, lake, line, width, p, steep, verge):
    """Slope the ground up or down to the road (verge), or level its bed."""
    r, c, d, z = near(h.shape, line, width / 2 + (p["verge_reach_m"] if verge else 0.7))
    give = np.maximum(p["verge_slope"], 1.4 * steep[r, c]) * np.maximum(d - width / 2, 0)    # steeper on a cliff, to leave its face alone
    keep = ~lake[r, c]
    r, c, z, give, out = r[keep], c[keep], z[keep], give[keep], np.maximum(d[keep] - width / 2, 0)
    old = h[r, c]
    h[r, c] = back_to(old, np.clip(old, z - give, z + give), out, 1, p["verge_reach_m"])


def reseat(node, h, digits=0, points=False):
    """Set the Z of every [x, y, z] kept under a key that ends in unreal_cm."""
    if isinstance(node, dict):
        return {k: reseat(v, h, digits, k.endswith("unreal_cm")) for k, v in node.items()}
    if isinstance(node, list):
        if points and len(node) == 3 and all(isinstance(v, (int, float)) for v in node):
            z = float(sample(h, [node[0] / 100, node[1] / 100])[0]) * 100
            return [node[0], node[1], round(z, digits) if digits else round(z)]
        return [reseat(v, h, digits, points) for v in node]
    return node


def write(name, data, indent=None):
    with open(OUTPUT / name, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=indent)


def place_everything(h, roads):
    """Set down everything the earlier stages placed."""
    d = read("locations.json")
    for q in d["places"]:
        z = float(sample(h, [q["game_x_m"], q["game_y_m"]])[0])
        q["ground_height_m"], q["unreal_z_cm"] = round(z, 3), round(z * 100, 1)
    write("locations.json", d, 2)

    for r in roads["roads"]:
        xy = r.pop("line")
        z = sample(h, xy)
        r["points_game_m"] = [[round(float(x), 2), round(float(y), 2), round(float(v), 3)] for (x, y), v in zip(xy, z)]
        r["points_unreal_cm"] = [[round(float(x) * 100, 1), round(float(y) * 100, 1), round(float(v) * 100, 1)] for (x, y), v in zip(xy, z)]
        r["ground_m"] = [round(float(v), 3) for v in z]
    write("roads.json", roads, 1)

    d = read("farmland.json")
    for a in d["areas"]:
        a["centre_unreal_cm"] = reseat(a["centre_unreal_cm"], h, 1, True)
    d["points"] = reseat(d["points"], h, 1)
    write("farmland.json", d)
    write("settings.json", reseat(read("settings.json"), h, 1), 1)

    d = read("rivers.json")
    for v in d["rivers"]:
        v["ground_z_cm"] = [round(float(z) * 100) for z in sample(h, np.asarray(v["points_unreal_cm"])[:, :2] / 100)]
    write("rivers.json", d)

    for name in ("plots", "walls", "lanes", "features"):
        d = read(f"plots/{name}.json")
        write(f"plots/{name}.json", {k: v if k in ("units", "kinds") else reseat(v, h) for k, v in d.items()})
    with open(OUTPUT / "plots/trees.csv", encoding="utf-8") as f:
        head, *rows = f.read().splitlines()
    names = head.split(",")
    ix, iy, iz = (next(i for i, n in enumerate(names) if n.lower().startswith(a)) for a in "xyz")
    rows = [r.split(",") for r in rows]
    z = sample(h, np.array([[float(r[ix]), float(r[iy])] for r in rows]) / 100)
    for r, v in zip(rows, z):
        r[iz] = str(round(float(v) * 100))
    with open(OUTPUT / "plots/trees.csv", "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join([head, *(",".join(r) for r in rows)]) + "\n")


def run():
    params = load_params()
    p = params["stage13"]
    base = load_heights()
    h = base.copy()
    lake = np.asarray(Image.open(OUTPUT / "lake_mask.png")) == 255
    rivers = read("rivers.json")["rivers"]
    roads = read("roads.json")

    # The roads' planned surface comes from Stage 8, before anything was cut
    planned = {}
    for r in roads["roads"]:
        r.setdefault("planned_line_m", r["points_game_m"])
        r.pop("planned_surface_m", None)
        planned[r["name"]] = np.asarray(r["planned_line_m"])

    steep = ndimage.gaussian_filter(np.hypot(*np.gradient(base)), 3)
    water = np.zeros(h.shape, bool)
    for v in rivers:
        water |= cut_river(h, lake, v, p, steep)
    kinds = {r["name"]: {**roads["kinds"][r["kind"]], "name": r["kind"]} for r in roads["roads"]}
    order = sorted(kinds, key=lambda n: kinds[n]["width_m"])           # the widest last, so it wins at a junction
    lines = round_corners(planned, kinds, p)
    for r in roads["roads"]:
        line = lines[r["name"]]
        # closer points where the road bends, so a spline through them keeps to the bed
        r["line"] = np.asarray(shapely.segmentize(shapely.simplify(LineString(line[:, :2]), p["off_line_m"]), p["point_every_m"]).coords)
    roads["spacing_m"] = p["point_every_m"]
    beds = {}
    for n in order:
        lines[n][:, 2] = soften(lines[n][:, 2], p["even_m"])
        beds[n] = even_out(ford_road(n, lines[n], rivers, kinds[n]["max_grade"]), p["grade_share"] * kinds[n]["max_grade"])
    for _ in range(3):
        beds = join_ends(beds, kinds)
        for n in order:
            beds[n] = even_out(beds[n], p["grade_share"] * kinds[n]["max_grade"], hold=(0, len(beds[n]) - 1))
    for verge in (True, False):                                        # beds after every verge, so no verge cuts into one
        for n in order:
            lay_road(h, lake, beds[n], kinds[n]["width_m"], p, steep, verge)
    for cfg in params["hill_towns"].values():                          # no road's verge may cut into a house floor
        for b in layout(cfg)[1]:
            for f in b["floors"] if b.get("floor") is not False else []:
                yy, xx = cells(h.shape, f, 1.0)
                h[yy, xx] = base[yy, xx]

    # Write the finished heightmap with the import values it already has
    imp = read("import_settings.json")
    scale, loc = imp["scale"]["z"], imp["location_cm"]["z"]
    values = encode(h, scale, loc)
    Image.fromarray(values).save(OUTPUT / "heightmap.png", optimize=True)
    values.astype("<u2").tofile(OUTPUT / "heightmap.r16")
    done = decode(np.asarray(Image.open(OUTPUT / "heightmap.png")), scale, loc)
    Image.fromarray(np.where(water, 255, 0).astype(np.uint8)).save(OUTPUT / "river_mask.png", optimize=True)
    place_everything(done, roads)

    # --- Checks, on the heightmap as written ------------------------------
    change = done - base
    report = {"ground_changed_m2": int((np.abs(change) > 0.01).sum()), "most_cut_m": round(float(-change.min()), 2), "cut_over_2_5_m_m2": int((change < -2.5).sum()),
              "most_raised_m": round(float(change.max()), 2), "lake_shore_changed": bool((change[lake] > 0.01).any()), "rivers": [], "roads": []}
    good = not report["lake_shore_changed"]
    for v in rivers:
        line = dense(np.asarray(v["points_unreal_cm"]) / 100)
        depth = line[:, 2] - sample(done, line[:, :2])
        r, c, d, level = near(h.shape, line, v["width_m"] / 2 + 3)
        bank = (d > v["width_m"] / 2 + 1) & ~lake[r, c] & ~water[r, c]
        at_ford = np.zeros(bank.shape, bool)
        for x in v["crossings"]:
            at_ford |= np.hypot(c - x["at_game_m"][0], r - x["at_game_m"][1]) < 20
        spill = bank & ~at_ford & (done[r, c] < level)
        q = {"name": v["name"], "shallowest_on_centre_line_m": round(float(depth.min()), 2), "deepest_m": round(float(depth.max()), 2),
             "bank_cells_below_the_water": int(spill.sum()), "water_drops_all_the_way": bool((np.diff(line[:, 2]) <= 1e-6).all())}
        want = min([x["ford_depth_m"] for x in v["crossings"]] + [v["depth_m"]])
        q["ok"] = bool(depth.min() > want - 0.12 and q["bank_cells_below_the_water"] == 0 and q["water_drops_all_the_way"])
        report["rivers"].append(q)
        good &= q["ok"]
    for r in roads["roads"]:
        line = beds[r["name"]]
        z = sample(done, line[:, :2])
        run_m = 10                                                     # grade over 5 m, about a cart's length
        grade = np.abs(z[run_m:] - z[:-run_m]) / (run_m * 0.5)
        side = np.column_stack([-np.gradient(line[:, 1]), np.gradient(line[:, 0])])
        side /= np.maximum(np.hypot(*side.T), 1e-9)[:, None]
        w = r["width_m"] / 2 - 0.5
        tilt = np.abs(sample(done, line[:, :2] + side * w) - sample(done, line[:, :2] - side * w)) / (2 * w)
        report["roads"].append({"name": r["name"], "steepest_pct": round(100 * float(grade.max()), 1),
                                "limit_pct": round(100 * roads["kinds"][r["kind"]]["max_grade"]),
                                "side_tilt_pct_p95": round(100 * float(np.percentile(tilt, 95)), 1),
                                "furthest_from_plan_m": round(float(np.abs(z - line[:, 2]).max()), 2)})
        good &= bool(grade.max() <= roads["kinds"][r["kind"]]["max_grade"] + 0.01)
    report["ok"] = bool(good)
    with open(RENDERS / "stage13_report.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))
    render(base, done, lake, water, rivers, roads)
    if not good:
        raise SystemExit("Stage 13 check failed: see renders/stage13_report.json")


def picture(ax, h, lake, water, box):
    x0, x1, y0, y1 = box
    part = np.s_[y0:y1, x0:x1]
    shade = LightSource(315, 40).hillshade(h[part], vert_exag=3)
    rgb = np.array([0.86, 0.81, 0.68]) * (0.45 + 0.55 * shade)[..., None]
    rgb[lake[part]] = np.array([0.55, 0.74, 0.86]) * (0.8 + 0.2 * shade[lake[part]])[:, None]
    rgb[water[part]] = np.array([0.36, 0.60, 0.80]) * (0.65 + 0.35 * shade[water[part]])[:, None]
    ax.imshow(rgb, extent=[x0, x1, y1, y0], interpolation="bilinear")
    ax.set_xlabel("game metres east")
    ax.set_ylabel("game metres south")


def render(base, done, lake, water, rivers, roads):
    for name, title, box, cut in (
            ("jordan_in", "The Jordan and the Meshushim stream enter the lake", (1450, 1900, 180, 600), ((1530, 330), (1590, 330))),
            ("jordan_out", "The Jordan leaves the lake round Tel Bet Yerah", (960, 1330, 2690, 3151), ((1065, 2990), (1130, 2990)))):
        fig = plt.figure(figsize=(17, 12), dpi=110)
        grid = fig.add_gridspec(2, 2, height_ratios=[3, 1])
        for i, (h, label, wet) in enumerate(((base, "before", water & False), (done, "after", water))):
            ax = fig.add_subplot(grid[0, i])
            picture(ax, h, lake, wet, box)
            ax.plot(*np.array(cut).T, color="#b03a2e", lw=1.5)
            ax.set_title(label)
        ax = fig.add_subplot(grid[1, :])
        a, b = np.array(cut, float)
        t = np.linspace(0, 1, 300)[:, None]
        xy = a + (b - a) * t
        s = t[:, 0] * np.hypot(*(b - a))
        zb, zd = sample(base, xy), sample(done, xy)
        wet = ndimage.map_coordinates(water.astype(float), [xy[:, 1], xy[:, 0]], order=1) > 0.5
        v = min(rivers, key=lambda v: np.hypot(*(np.asarray(v["points_unreal_cm"])[:, :2] / 100 - (a + b) / 2).T).min())
        pts = np.asarray(v["points_unreal_cm"]) / 100
        level = pts[np.hypot(*(pts[:, :2] - (a + b) / 2).T).argmin(), 2]
        ax.plot(s, zb, color="#999", ls="--", label="ground before")
        ax.fill_between(s, zd, level, where=wet & (zd < level), color="#8fbfe0", label="water")
        ax.plot(s, zd, color="#7a4a22", lw=2, label="ground now")
        ax.set_title("Across the river on the red line, looking north")
        ax.set_xlabel("metres")
        ax.set_ylabel("height above the lake (m)")
        ax.legend()
        fig.suptitle(title, fontsize=16)
        fig.tight_layout()
        fig.savefig(RENDERS / f"stage13_{name}.png")
        plt.close(fig)
