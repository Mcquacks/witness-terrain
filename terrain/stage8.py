"""Stage 8: the roads.

Lays out the first-release road network as lines Alex can turn into Unreal
Landscape Splines. Nothing in the heightmap changes.

How a road is found:
1. Each road is a list of waypoints in params.json (stage8.roads): the
   places it must pass through, such as town edges and gates.
2. Before cars, the roads round the lake were the old ones, so the main
   roads traced from the 1880 Survey of Western Palestine (public domain;
   sources/swp_roads.json) are drawn onto the grid as corridors. Travel along
   a corridor is cheap, so a road follows the surveyed line wherever one runs
   its way, and finds its own way over the land where none does.
3. Between two waypoints the road takes the cheapest way over the land on a
   2 m grid. A step costs its length, plus more the steeper it climbs. Water
   can't be crossed, nor Arbel's cliff face, nor any step steeper than the
   road's limit, and the last few metres before the water cost extra so
   roads keep off the beach.
4. The cell path is simplified, rounded off, and re-sampled every
   spacing_m metres. Each point takes its ground height from the heightmap,
   and the road surface height is that ground height averaged over a short
   stretch, the way a Landscape Spline grades the ground under a road.
5. Checks: length, steepest stretch, and nearest water for every road, plus
   renders.

Outputs (game metres, x east, y south; Unreal cm = game m * 100):
- output/roads.geojson: one LineString per road with its name, kind and width.
- output/roads.json: the same roads as spline points with ground height, in
  game metres and Unreal centimetres, ready for Landscape Splines.
"""

import json
import math

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from .common import DATA, FIRST_WIDTH, FIRST_Z, OUTPUT, RENDERS, load_params
from .hilltowns import cells as town_cells
from .hilltowns import layout
from .stage5 import decode, encode


def load_heights():
    """Ground height in game metres at every 1 m vertex, before Stage 13 cuts
    the rivers and road beds. Stages 8 to 12 plan on this land, so running
    them again after Stage 13 gives the same result."""
    params = load_params()
    path = DATA / params["stage3"]["carved_height_file"]
    if not path.exists():
        raise SystemExit(f"{path} is missing: run --stage 1, 2 and 3 first.")
    with open(OUTPUT / "import_settings.json", encoding="utf-8") as f:
        imp = json.load(f)
    def rounded(part, z_scale, location):
        return decode(encode(part, z_scale, location), z_scale, location)

    # Plans depend on the last millimetre, so the land the map had before it was
    # widened (D90) is still rounded the way that heightmap was.
    h = np.load(path).astype(np.float64)
    return np.concatenate([rounded(h[:, :FIRST_WIDTH], *FIRST_Z), rounded(h[:, FIRST_WIDTH:], imp["scale"]["z"], imp["location_cm"]["z"])], axis=1)


def survey_corridor(params, shape, step, width_m):
    """Coarse cells within width_m of a road traced from the 1880 Survey of
    Western Palestine (sources/swp_roads.json). The traced points are scan
    pixels: they go to lat/lon by the sheet's printed graticule, then to game
    metres, then through the fitted affine correction stored with them."""
    from pyproj import Transformer
    from .common import ROOT
    with open(ROOT / "sources" / "swp_roads.json", encoding="utf-8") as f:
        src = json.load(f)
    g = src["georeference"]
    (x0, lon0), (x1, lon1) = g["graticule"]["x_px_at_lon"]
    (y0, lat0), (y1, lat1) = g["graticule"]["y_px_at_lat"]
    affine = np.array(g["game_affine"])
    o = params["world_origin"]
    to_utm = Transformer.from_crs("EPSG:4326", o["crs"], always_xy=True)
    hs = params["scale"]["horizontal_real_m_per_game_m"]
    line = np.zeros(shape, dtype=bool)
    lines_game = {}
    for name, road in src["roads"].items():
        px = np.array(road["px"], dtype=float)
        lon = lon0 + (px[:, 0] - x0) / (x1 - x0) * (lon1 - lon0)
        lat = lat0 + (px[:, 1] - y0) / (y1 - y0) * (lat1 - lat0)
        e, n = to_utm.transform(lon, lat)
        game = np.column_stack([(np.array(e) - o["easting_m"]) / hs, (o["northing_m"] - np.array(n)) / hs, np.ones(len(px))]) @ affine
        lines_game[name] = game
        for i in range(len(game) - 1):          # mark every 1 m along each segment
            k = max(2, int(math.hypot(*(game[i + 1] - game[i]))) + 1)
            xi = np.round(np.linspace(game[i, 0], game[i + 1, 0], k) / step).astype(int)
            yi = np.round(np.linspace(game[i, 1], game[i + 1, 1], k) / step).astype(int)
            ok = (xi >= 0) & (yi >= 0) & (xi < shape[1]) & (yi < shape[0])
            line[yi[ok], xi[ok]] = True
    return ndimage.distance_transform_edt(~line) * step <= width_m, lines_game


def build_graph(h_c, blocked_c, near_water_c, corridor_c, step, max_grade, soft_grade,
                water_penalty, corridor_factor):
    """8-neighbour graph on the coarse grid. Edge cost = length * (1 + (grade /
    soft_grade)^2), times water_penalty if it touches the shore strip, times
    corridor_factor if both ends lie on a surveyed road's corridor. Steps
    steeper than max_grade, or touching a blocked cell, are left out."""
    ny, nx = h_c.shape
    idx = np.arange(ny * nx).reshape(ny, nx)
    rows, cols, costs = [], [], []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        y0, y1 = 0, ny - dy
        x0, x1 = max(0, -dx), nx - max(0, dx)
        a = (slice(y0, y1), slice(x0, x1))
        b = (slice(y0 + dy, y1 + dy), slice(x0 + dx, x1 + dx))
        length = step * math.hypot(dx, dy)
        grade = np.abs(h_c[b] - h_c[a]) / length
        ok = (~blocked_c[a]) & (~blocked_c[b]) & (grade <= max_grade)
        cost = length * (1.0 + (grade / soft_grade) ** 2)
        cost = np.where(near_water_c[a] | near_water_c[b], cost * water_penalty, cost)
        cost = np.where(corridor_c[a] & corridor_c[b], cost * corridor_factor, cost)
        ia, ib, c = idx[a][ok], idx[b][ok], cost[ok]
        rows += [ia, ib]
        cols += [ib, ia]
        costs += [c, c]
    rows, cols, costs = np.concatenate(rows), np.concatenate(cols), np.concatenate(costs)
    return coo_matrix((costs, (rows, cols)), shape=(ny * nx, ny * nx)).tocsr()


def snap(xy, blocked_c, step):
    """Nearest open coarse cell to a game (x, y) point."""
    ny, nx = blocked_c.shape
    cx, cy = int(round(xy[0] / step)), int(round(xy[1] / step))
    for r in range(0, 200):
        best = None
        for y in range(max(0, cy - r), min(ny, cy + r + 1)):
            for x in range(max(0, cx - r), min(nx, cx + r + 1)):
                if max(abs(x - cx), abs(y - cy)) != r or blocked_c[y, x]:
                    continue
                d = (x - cx) ** 2 + (y - cy) ** 2
                if best is None or d < best[0]:
                    best = (d, x, y)
        if best:
            return best[2] * nx + best[1]
    raise RuntimeError(f"no open cell near {xy}")


def route(graph, src, dst):
    """Cheapest cell path from src to dst (coarse cell indices)."""
    _, pred, _ = dijkstra(graph, indices=src, return_predecessors=True, min_only=True)
    if pred[dst] < 0 and dst != src:
        raise RuntimeError("no route")
    path = [dst]
    while path[-1] != src:
        path.append(pred[path[-1]])
    return path[::-1]


def rdp(points, eps):
    """Ramer-Douglas-Peucker line simplification."""
    if len(points) < 3:
        return points
    a, b = points[0], points[-1]
    ab = b - a
    n = np.hypot(*ab)
    if n == 0:
        d = np.hypot(*(points - a).T)
    else:
        d = np.abs(ab[0] * (points[:, 1] - a[1]) - ab[1] * (points[:, 0] - a[0])) / n
    i = int(np.argmax(d))
    if d[i] > eps:
        left = rdp(points[: i + 1], eps)
        right = rdp(points[i:], eps)
        return np.vstack([left[:-1], right])
    return np.vstack([a, b])


def chaikin(points, iterations):
    """Round off corners, keeping both ends fixed."""
    for _ in range(iterations):
        q = 0.75 * points[:-1] + 0.25 * points[1:]
        r = 0.25 * points[:-1] + 0.75 * points[1:]
        mid = np.empty((2 * len(q), 2))
        mid[0::2], mid[1::2] = q, r
        points = np.vstack([points[:1], mid, points[-1:]])
    return points


def resample(points, spacing):
    """Points every `spacing` metres along the line (ends kept)."""
    seg = np.hypot(*np.diff(points, axis=0).T)
    s = np.concatenate([[0], np.cumsum(seg)])
    n = max(2, int(math.ceil(s[-1] / spacing)) + 1)
    t = np.linspace(0, s[-1], n)
    return np.column_stack([np.interp(t, s, points[:, 0]), np.interp(t, s, points[:, 1])])


def shift_part(xy, shift):
    """Move the part of a road that runs through a town by a fixed step, so it
    keeps its place between the houses when the town moves. Points between the
    ones nearest `from` and `to` move by the whole `by_m`; on each side the
    move fades out evenly over `ramp_m` metres, back onto the old line."""
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
    ends = sorted(s[int(np.argmin(np.hypot(*(xy - np.array(shift[k], float)).T)))] for k in ("from", "to"))
    w = np.interp(s, [ends[0] - shift["ramp_m"], ends[0], ends[1], ends[1] + shift["ramp_m"]], [0, 1, 1, 0])
    return xy + w[:, None] * np.array(shift["by_m"], float)


def sample(h, xy):
    """Bilinear heights at game (x, y) points."""
    return ndimage.map_coordinates(h, [xy[:, 1], xy[:, 0]], order=1, mode="nearest")


def run():
    params = load_params()
    p = params["stage8"]
    step = p["grid_m"]
    h = load_heights()
    lake = np.array(Image.open(OUTPUT / "lake_mask.png").convert("L")) > 127
    cliff = np.array(Image.open(OUTPUT / "cliff_mask_arbel.png").convert("L")) > 127
    water_dist = ndimage.distance_transform_edt(~lake)

    # Coarse grid: one cell every `step` metres. A cell is blocked if any
    # 1 m vertex it covers is water or cliff face.
    ny, nx = h.shape
    cy, cx = ny // step, nx // step
    def coarse_any(m):
        return m[: cy * step, : cx * step].reshape(cy, step, cx, step).any(axis=(1, 3))
    # Roads are planned on lightly smoothed ground (the shape a graded road
    # follows); cut and fill are measured against the real ground.
    h_s = ndimage.gaussian_filter(h, p["plan_smooth_sigma_m"])
    h_c = h_s[: cy * step : step, : cx * step : step][:cy, :cx]
    blocked_c = coarse_any(lake | cliff)
    town = np.zeros(h.shape, bool)
    for place in params["hill_towns"].values():                  # roads go round these houses, not through them
        for b in layout(place)[1]:
            town[town_cells(h.shape, b["corners"], place["road_gap_m"])] = True
    blocked_c |= coarse_any(town)
    near_water_c = coarse_any(water_dist < p["shore_buffer_m"]) & ~blocked_c
    corridor_c, survey_lines = survey_corridor(params, blocked_c.shape, step, p["survey_corridor_m"])

    graphs = {}
    roads_out, report = [], {"roads": []}
    for road in p["roads"]:
        kind = p["kinds"][road["kind"]]
        # A road that stays on the land the map had before it was widened (D90) is
        # planned on that land alone, so it comes out exactly as it did then.
        cx = nx // step if max(x for x, _ in road["waypoints"]) >= FIRST_WIDTH else FIRST_WIDTH // step
        blocked_r = blocked_c[:, :cx]
        if (road["kind"], cx) not in graphs:
            graphs[road["kind"], cx] = build_graph(
                h_c[:, :cx], blocked_r, near_water_c[:, :cx], corridor_c[:, :cx], step,
                kind["max_grade"], kind["soft_grade"], p["shore_penalty"], p["survey_cost_factor"])
        g = graphs[road["kind"], cx]
        cells = []
        wps = road["waypoints"]
        for a, b in zip(wps[:-1], wps[1:]):
            seg = route(g, snap(a, blocked_r, step), snap(b, blocked_r, step))
            cells += seg if not cells else seg[1:]
        cells = np.array(cells)
        xy = np.column_stack([(cells % cx) * step, (cells // cx) * step]).astype(np.float64)
        xy = rdp(xy, p["simplify_m"])
        if "line" in road:                                       # a winding climb worked out beforehand (D98)
            xy = np.array(road["line"], float)
        xy = chaikin(xy, p["smooth_passes"])
        xy = resample(xy, p["spacing_m"])
        if "shift" in road:
            xy = shift_part(xy, road["shift"])
        ground = sample(h, xy)
        # Road surface: the smoothed ground, averaged over a few points along the road.
        k = p["surface_smooth_points"]
        planned = sample(h_s, xy)
        z = np.convolve(np.pad(planned, k, mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), mode="valid")
        # Grade the surface: where a short stretch is still steeper than the
        # road's limit, cut and fill it down to the limit (a forward and a
        # backward pass, so both ends move as little as needed).
        d = np.hypot(*np.diff(xy, axis=0).T)
        lim = kind["max_grade"]
        for _ in range(3):
            for i in range(1, len(z)):
                z[i] = np.clip(z[i], z[i - 1] - lim * d[i - 1], z[i - 1] + lim * d[i - 1])
            for i in range(len(z) - 2, -1, -1):
                z[i] = np.clip(z[i], z[i + 1] - lim * d[i], z[i + 1] + lim * d[i])
        on_survey = ndimage.map_coordinates(corridor_c.astype(float), [xy[:, 1] / step, xy[:, 0] / step], order=0) > 0

        # Checks on the final line.
        seg_len = np.hypot(*np.diff(xy, axis=0).T)
        grades = np.abs(np.diff(z)) / np.maximum(seg_len, 1e-6)
        ground_grades = np.abs(np.diff(ground)) / np.maximum(seg_len, 1e-6)
        cut_fill = np.abs(z - ground)
        wd = ndimage.map_coordinates(water_dist, [xy[:, 1], xy[:, 0]], order=1)
        on_water = int((ndimage.map_coordinates(lake.astype(float), [xy[:, 1], xy[:, 0]], order=0) > 0).sum())
        length = float(seg_len.sum())
        report["roads"].append({
            "name": road["name"], "kind": road["kind"], "width_m": kind["width_m"],
            "length_m": round(length, 1), "points": len(xy),
            "steepest_grade_pct": round(100 * float(grades.max()), 1),
            "graded_stretches_m": round(float(seg_len[ground_grades > kind["max_grade"]].sum()), 1),
            "steepest_ground_grade_pct": round(100 * float(ground_grades.max()), 1),
            "most_cut_or_fill_m": round(float(cut_fill.max()), 2),
            "on_surveyed_road_pct": round(100 * float(on_survey.mean()), 0),
            "mean_grade_pct": round(100 * float((grades * seg_len).sum() / length), 1),
            "grade_limit_pct": round(100 * kind["max_grade"], 1),
            "stretches_over_limit_m": round(float(seg_len[grades > kind["max_grade"]].sum()), 1),
            "nearest_water_m": round(float(wd.min()), 1),
            "points_on_water": on_water,
        })
        roads_out.append({
            "name": road["name"], "kind": road["kind"], "width_m": kind["width_m"],
            "note": road.get("note", ""),
            "points_game_m": [[round(float(x), 2), round(float(y), 2), round(float(zz), 3)] for (x, y), zz in zip(xy, z)],
            "ground_m": [round(float(g), 3) for g in ground],
            "points_unreal_cm": [[round(float(x) * 100, 1), round(float(y) * 100, 1), round(float(zz) * 100, 1)] for (x, y), zz in zip(xy, z)],
        })
        print(f"  {road['name']}: {length:.0f} m, steepest {100*grades.max():.1f}% (limit {100*kind['max_grade']:.0f}%), "
              f"cut/fill {cut_fill.max():.2f} m, on surveyed road {100*on_survey.mean():.0f}%, nearest water {wd.min():.1f} m")

    with open(OUTPUT / "roads.json", "w", encoding="utf-8") as f:
        json.dump({
            "units": {"game": "metres, x east, y south, origin NW corner; z = ground height (lake surface = 0)",
                      "unreal": "centimetres: X = game x * 100, Y = game y * 100, Z = ground height * 100"},
            "kinds": p["kinds"], "spacing_m": p["spacing_m"], "roads": roads_out}, f, indent=1)
    with open(OUTPUT / "roads.geojson", "w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "crs_note": "game metres, x east, y south (not lat/lon)",
                   "features": [{"type": "Feature",
                                 "properties": {"name": r["name"], "kind": r["kind"], "width_m": r["width_m"]},
                                 "geometry": {"type": "LineString", "coordinates": [pt[:2] for pt in r["points_game_m"]]}}
                                for r in roads_out]}, f, indent=1)
    with open(RENDERS / "stage8_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    add_to_readme(OUTPUT / "README.md")
    render(h, lake, roads_out, survey_lines)


README_BUILT = "Built by `python build_terrain.py --stage 5` (landscape, lake), `--stage 7` (boundary, cliff mask, far terrain) and `--stage 8` (roads). Don't edit these files by hand: re-run the stage."
README_ROWS = ["| `roads.json` | Every road as Landscape Spline points up to 5 m apart, closer in the bends: game metres and Unreal cm (X, Y, road surface Z), plus each road's kind and width and the ground height under each point |", '| `roads.geojson` | The same roads as lines in game metres (×100 for Unreal cm), for viewing or other tools |']
README_SECTION = "## Roads (Landscape Splines)\n\n`roads.json` holds one entry per road: `name`, `kind` (main, road or track), `width_m` (6, 4 or 2.5) and `points_unreal_cm`, a list of [X, Y, Z] control points along the road, up to 5 m apart and closer where it bends. Z is the road surface: the ground, smoothed along the road and cut or filled to keep within the road's steepest grade (15%, 20% or 35%), never by more than about 1.8 m. The heightmap already has every road bed and verge shaped in it, so use the points to place the road's surface only, and turn off anything that raises or lowers the terrain. `planned_line_m` is the line as first planned, before its corners were rounded: don't build from it."


def add_to_readme(path):
    """Add the roads to the README that Stages 5 and 7 write, once."""
    text = path.read_text(encoding="utf-8")
    if "## Roads (Landscape Splines)" in text:
        return
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("Built by"):
            lines[i] = README_BUILT
    far = next(i for i, line in enumerate(lines) if line.startswith("| `far_terrain_import_settings.json`"))
    lines[far + 1:far + 1] = README_ROWS
    path.write_text("\n".join(lines).rstrip("\n") + "\n\n" + README_SECTION + "\n", encoding="utf-8")


def render(h, lake, roads, survey_lines=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource

    with open(OUTPUT / "locations.json", encoding="utf-8") as f:
        places = json.load(f)["places"]
    colors = {"main": "#d62728", "road": "#ff7f0e", "track": "#8c564b"}
    shade = LightSource(azdeg=315, altdeg=45).hillshade(h, vert_exag=3)
    views = {
        "stage8_roads.png": None,
        "stage8_roads_north.png": (850, 1850, 0, 1100),     # x0, x1, y0, y1
        "stage8_roads_west.png": (150, 1100, 550, 2350),
    }
    for name, box in views.items():
        fig, ax = plt.subplots(figsize=(10, 13) if box is None else (11, 11), dpi=110)
        ax.imshow(shade, cmap="gray", origin="upper")
        ax.imshow(np.ma.masked_where(~lake, lake), cmap="Blues", vmin=0, vmax=1.5, alpha=0.6, origin="upper")
        for g in (survey_lines or {}).values():   # the 1880 survey's roads, for comparison
            ax.plot(g[:, 0], g[:, 1], color="#2ca02c", lw=1, ls="--")
        for r in roads:
            pts = np.array(r["points_game_m"])
            ax.plot(pts[:, 0], pts[:, 1], color=colors[r["kind"]], lw={"main": 2.2, "road": 1.6, "track": 1.1}[r["kind"]])
        for pl in places:
            ax.plot(pl["game_x_m"], pl["game_y_m"], "o", ms=3, color="black")
            ax.annotate(pl["name"], (pl["game_x_m"], pl["game_y_m"]), fontsize=6, xytext=(3, 3), textcoords="offset points")
        if box:
            ax.set_xlim(box[0], box[1]); ax.set_ylim(box[3], box[2])
        ax.set_title("Stage 8 roads (red main, orange road, brown track; dashed green = 1880 survey)")
        fig.tight_layout()
        fig.savefig(RENDERS / name)
        plt.close(fig)
