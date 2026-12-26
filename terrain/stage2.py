"""Stage 2: shrink the real terrain to game scale.

1. Origin = the region's NW corner in UTM 36N.
   Game X = (easting - origin easting) / 8   (+X east)
   Game Y = (origin northing - northing) / 8 (+Y south, matching image rows)
2. Game height = (real height - lake surface) / 6.
3. Sample the cropped DEM at every game vertex (1 m apart, 3781 x 3151) with
   bicubic interpolation, then a light Gaussian smooth to remove the 30 m
   data's stepping. No noise.
4. Checks: a hillshade of the game grid, and its lowest and highest heights.

Output: data/game_height.npy (float32, rows = +Y south, cols = +X east), used
by later stages.
"""

import json

import numpy as np
import rasterio
from matplotlib import pyplot as plt
from matplotlib.colors import LightSource, ListedColormap, Normalize
from matplotlib.patches import Rectangle
from matplotlib.path import Path as MplPath
from pyproj import Transformer
from scipy import ndimage

from .common import DATA, FIRST_WIDTH, RENDERS, load_params
from .stage1 import find_lake_surface, region_outline_utm


def game_transform(params):
    """Return functions converting lon/lat and UTM to game metres, and the origin."""
    p1 = params["stage1"]
    to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:{p1['utm_epsg']}", always_xy=True)
    region = params["region"]
    e0, n0 = to_utm.transform(region["lon_min"], region["lat_max"])
    h = params["scale"]["horizontal_real_m_per_game_m"]

    def utm_to_game(e, n):
        return (np.asarray(e) - e0) / h, (n0 - np.asarray(n)) / h

    def lonlat_to_game(lon, lat):
        return utm_to_game(*to_utm.transform(lon, lat))

    return utm_to_game, lonlat_to_game, (e0, n0), to_utm


def load_cropped_dem(params):
    """The Stage 1 raster (real heights, UTM 36N, 30 m) and its transform."""
    path = DATA / params["stage1"]["cropped_file"]
    if not path.exists():
        raise SystemExit(f"{path} is missing: run --stage 1 first.")
    with rasterio.open(path) as f:
        return f.read(1).astype(np.float64), f.transform


def run():
    params = load_params()
    p1, p2 = params["stage1"], params["stage2"]
    hscale = params["scale"]["horizontal_real_m_per_game_m"]
    vscale = params["scale"]["vertical_real_m_per_game_m"]
    nx, ny = p2["grid_vertices_x"], p2["grid_vertices_y"]

    # Check the grid size against the component layout TERRAIN.md fixes.
    quads = p2["component_sections"] * p2["section_quads"]
    assert nx == p2["components_x"] * quads + 1 and ny == p2["components_y"] * quads + 1, \
        "grid size does not match the component layout"

    dem, transform = load_cropped_dem(params)

    # Lake surface: recomputed from the Stage 1 raster, and it must match the
    # value recorded in params.json.
    surface, lake_real, _ = find_lake_surface(dem.astype(np.float32), p1)
    if abs(surface - p2["lake_surface_real_m"]) > 1e-6:
        raise SystemExit(f"Lake surface {surface} m differs from params.json "
                         f"{p2['lake_surface_real_m']} m: re-check Stage 1.")

    utm_to_game, _, (e0, n0), to_utm = game_transform(params)

    # Real UTM position of every game vertex. Vertex (row j, col i) sits at
    # game (x=i, y=j) metres, spacing 1 m.
    spacing = params["landscape"]["vertex_spacing_game_m"]
    gx = np.arange(nx) * spacing
    gy = np.arange(ny) * spacing
    east = e0 + gx * hscale
    north = n0 - gy * hscale

    # Same positions as fractional pixel indices into the cropped DEM.
    # Pixel (r, c) has its centre at (west + (c + 0.5) res, north - (r + 0.5) res).
    res = transform.a
    cols = (east - transform.c) / res - 0.5
    rows = (transform.f - north) / -transform.e - 0.5
    if cols.min() < 0 or cols.max() > dem.shape[1] - 1 or rows.min() < 0 or rows.max() > dem.shape[0] - 1:
        raise SystemExit("The game grid reaches outside the cropped DEM: the margin is too small.")
    rr, cc = np.meshgrid(rows, cols, indexing="ij")

    # Bicubic resample of the real heights (cubic spline, order 3), converted
    # to game height and then smoothed (sigma in game metres = cells).
    def resample(dem_part, columns):
        real = ndimage.map_coordinates(dem_part, [rr[:, :columns], cc[:, :columns]], order=p2["resample_order"], mode="nearest")
        part = ndimage.gaussian_filter((real - surface) / vscale, sigma=p2["smooth_sigma_game_m"] / spacing, mode="nearest")
        return part.astype(np.float32)

    # The first part of the map is worked out alone, so that widening the map
    # (D90) does not move it by even a rounding error. The last few columns
    # come from the wide pass, where the smoothing sees the land beyond.
    game = resample(dem, nx)
    first = resample(dem[:, :dem.shape[1] - int(round(p1["extra_east_m"] / res))], FIRST_WIDTH)
    game[:, :FIRST_WIDTH - 12] = first[:, :-12]
    np.save(DATA / p2["game_height_file"], game)

    # Stage 1's lake, carried onto the game grid (nearest cell), for the render only.
    lake_game = ndimage.map_coordinates(lake_real.astype(np.uint8), [rr, cc], order=0) > 0

    # Which vertices lie inside the region box, and how much of the box is off the grid.
    e_out, n_out = region_outline_utm(params["region"], to_utm)
    ox, oy = utm_to_game(e_out, n_out)
    box = MplPath(np.column_stack([ox, oy]))
    xx, yy = np.meshgrid(gx, gy)
    inside = box.contains_points(np.column_stack([xx.ravel(), yy.ravel()])).reshape(game.shape)
    box_area = 0.5 * abs(np.dot(ox, np.roll(oy, 1)) - np.dot(oy, np.roll(ox, 1)))
    on_grid_area = inside.sum() * spacing * spacing
    off_grid_pct = 100 * (1 - on_grid_area / box_area)

    render_path = RENDERS / "stage2_game.png"
    render(game, lake_game, ox, oy, params, render_path)

    report = {
        "grid_vertices": [nx, ny],
        "origin_utm": [round(e0, 2), round(n0, 2)],
        "lake_surface_real_m": surface,
        "game_heights_whole_grid_m": {"min": float(game.min()), "max": float(game.max())},
        "game_heights_region_only_m": {"min": float(game[inside].min()), "max": float(game[inside].max())},
        "lake_cells_height_m": {"min": float(game[lake_game].min()), "max": float(game[lake_game].max())},
        "region_area_game_m2": round(float(box_area)),
        "region_off_grid_percent": round(float(off_grid_pct), 2),
    }
    with open(RENDERS / "stage2_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    print(f"Game grid: {DATA / p2['game_height_file']}")
    print(f"Render: {render_path}")


def render(game, lake, ox, oy, params, path):
    """Hillshade of the game grid, plus a 1:1 detail crop to show the smoothing."""
    p1, p2 = params["stage1"], params["stage2"]
    ls = LightSource(azdeg=p1["hillshade_azimuth_deg"], altdeg=p1["hillshade_altitude_deg"])
    land = ListedColormap(plt.get_cmap("terrain")(np.linspace(0.25, 1.0, 256)))
    norm = Normalize(vmin=0.0, vmax=float(game.max()))
    rgb = ls.shade(game, cmap=land, norm=norm, blend_mode="soft",
                   vert_exag=p1["hillshade_vert_exag"], dx=1, dy=1)
    water = np.array([0.30, 0.55, 0.85, 1.0])
    rgb[lake] = 0.35 * rgb[lake] + 0.65 * water

    ny, nx = game.shape
    d = p2["detail_view"]
    fig, (ax, axd) = plt.subplots(1, 2, figsize=(15, 11), dpi=150,
                                  gridspec_kw={"width_ratios": [nx, ny * 0.62]})

    # Whole grid. extent puts game x on the horizontal axis and +Y down.
    ax.imshow(rgb, extent=[0, nx - 1, ny - 1, 0], interpolation="bilinear")
    ax.plot(ox, oy, color="red", lw=1.0, label="map region (lat/lon box)")
    ax.add_patch(Rectangle((d["x0"], d["y0"]), d["size"], d["size"], fill=False, ec="black", lw=1.0))
    ax.text(d["x0"], d["y0"] - 20, "detail", fontsize=8)
    ax.set_xlim(-80, nx + 80)
    ax.set_ylim(ny + 80, -80)
    ax.set_xlabel("Game X (m, east)")
    ax.set_ylabel("Game Y (m, south)")
    ax.set_title(f"Stage 2: game grid {nx} × {ny}, 1 m spacing\n"
                 f"Heights {game.min():.1f} to {game.max():.1f} m (0 = lake surface)")
    ax.legend(loc="lower left", fontsize=8)
    ax.set_aspect("equal")

    # Detail at full resolution: shows whether the 30 m stepping is gone.
    x0, y0, s = d["x0"], d["y0"], d["size"]
    axd.imshow(rgb[y0:y0 + s, x0:x0 + s], extent=[x0, x0 + s, y0 + s, y0], interpolation="nearest")
    axd.set_title(f"Detail {s} × {s} m at 1:1 ({d['label']})")
    axd.set_xlabel("Game X (m)")
    axd.set_aspect("equal")

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
