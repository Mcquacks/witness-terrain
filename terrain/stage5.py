"""Stage 5: export for Unreal.

Unreal's Landscape stores height as a 16-bit value v (0..65535). Its world
height is

    world Z (cm) = location Z + (v - 32768) * Z scale / 128

so Z scale 100 spans 512 m (+-256 m). We choose:

- Z scale: the game's height range plus ~5% headroom, divided by 512, x 100,
  rounded up to a whole number.
- Z location: centres the range in the 16-bit span, adjusted so the lake
  surface (game height 0) falls exactly on a whole 16-bit value. Then world
  Z = 0 is exactly the water level, and the shore isn't off by a fraction
  of a step.

Each vertex is encoded as v = 32768 + (h * 100 - location Z) * 128 / Z scale,
rounded to the nearest whole value.

Files written to output/:
  heightmap.png       16-bit grayscale PNG, 2269 x 3151, row 0 = north edge
  heightmap.r16       the same values, raw 16-bit little-endian
  lake_mask.png       8-bit, white (255) = water, black (0) = land
  import_settings.json, README.md   exact Unreal import values

Checks: read the PNG back and compare it with the grid in memory (max error
under one height unit), check the .r16 matches the PNG, and render
renders/stage5_check.png from the exported files, not from memory.
"""

import json
import math
import struct

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import LightSource, ListedColormap, Normalize
from PIL import Image

from .common import DATA, OUTPUT, RENDERS, load_params


MID = 32768          # Unreal's 16-bit value for height 0 relative to the landscape location
UNITS_PER_ZSCALE = 128   # world cm per value = Z scale / 128


def choose_z(hmin_m, hmax_m, p5):
    """Pick the Z scale and Z location (cm) for the height range."""
    span_m = (hmax_m - hmin_m) * (1 + p5["headroom_fraction"])
    z_scale = math.ceil(span_m / 512 * 100)
    step_cm = z_scale / UNITS_PER_ZSCALE              # world cm per 16-bit value
    centre_cm = (hmin_m + hmax_m) / 2 * 100
    # Snap the location to a whole number of steps, so h = 0 encodes exactly.
    location_z_cm = round(centre_cm / step_cm) * step_cm
    return z_scale, location_z_cm, step_cm


def encode(h_m, z_scale, location_z_cm):
    """Game height (m) to Unreal 16-bit values."""
    v = MID + (h_m * 100 - location_z_cm) * UNITS_PER_ZSCALE / z_scale
    v = np.rint(v)
    if v.min() < 0 or v.max() > 65535:
        raise SystemExit("Heights don't fit the 16-bit range with this Z scale.")
    return v.astype(np.uint16)


def decode(v, z_scale, location_z_cm):
    """Unreal 16-bit values back to game height (m), the way Unreal reads them."""
    return (location_z_cm + (v.astype(np.float64) - MID) * z_scale / UNITS_PER_ZSCALE) / 100


def png_header(path):
    """(width, height, bit depth, colour type) straight from a PNG's IHDR chunk."""
    with open(path, "rb") as f:
        head = f.read(33)
    if head[:8] != b"\x89PNG\r\n\x1a\n" or head[12:16] != b"IHDR":
        raise SystemExit(f"{path} is not a PNG.")
    w, h, depth, colour = struct.unpack(">IIBB", head[16:26])
    return w, h, depth, colour


def run():
    params = load_params()
    p2, p3, p5 = params["stage2"], params["stage3"], params["stage5"]
    hpath, mpath = DATA / p3["carved_height_file"], DATA / p3["mask_file"]
    if not hpath.exists() or not mpath.exists():
        raise SystemExit("Stage 3 outputs are missing: run --stage 3 first.")
    grid = np.load(hpath).astype(np.float64)       # game metres, row 0 = north
    mask = np.load(mpath)
    ny, nx = grid.shape
    assert (nx, ny) == (p2["grid_vertices_x"], p2["grid_vertices_y"]), "grid size changed"

    hmin, hmax = float(grid.min()), float(grid.max())
    z_scale, loc_z, step_cm = choose_z(hmin, hmax, p5)
    values = encode(grid, z_scale, loc_z)
    lake_value = MID - loc_z * UNITS_PER_ZSCALE / z_scale
    assert abs(lake_value - round(lake_value)) < 1e-9, "lake surface is not on a whole value"

    # --- Write the files -------------------------------------------------
    png_path = OUTPUT / "heightmap.png"
    r16_path = OUTPUT / "heightmap.r16"
    mask_path = OUTPUT / "lake_mask.png"
    Image.fromarray(values).save(png_path, optimize=True)                # uint16 -> 16-bit grey
    values.astype("<u2").tofile(r16_path)                                # raw little-endian
    Image.fromarray(np.where(mask, 255, 0).astype(np.uint8)).save(mask_path, optimize=True)

    settings = {
        "unreal_version": "5.9",
        "heightmap": "heightmap.png (or heightmap.r16: the same values)",
        "resolution": {"x": nx, "y": ny},
        "section_size_quads": p2["section_quads"],
        "sections_per_component": f"{p2['component_sections']} x {p2['component_sections']}",
        "number_of_components": {"x": p2["components_x"], "y": p2["components_y"]},
        "location_cm": {"x": 0.0, "y": 0.0, "z": loc_z},
        "rotation_deg": {"pitch": 0.0, "yaw": 0.0, "roll": 0.0},
        "scale": {"x": params["landscape"]["unreal_xy_scale"],
                  "y": params["landscape"]["unreal_xy_scale"], "z": z_scale},
        "encoding": {
            "formula": "world Z (cm) = location Z + (value - 32768) * Z scale / 128",
            "cm_per_value": step_cm,
            "lake_surface_value": int(round(lake_value)),
            "lake_surface_world_z_cm": 0.0,
            "value_range": [int(values.min()), int(values.max())],
            "game_height_range_m": [round(hmin, 4), round(hmax, 4)],
            "covered_range_m": [round((loc_z - MID * step_cm) / 100, 3),
                                round((loc_z + (65535 - MID) * step_cm) / 100, 3)],
        },
        "lake_mask": "lake_mask.png: 8-bit, same size, 255 = water. Water surface at world Z = 0.",
        "coordinates": "Vertex (col i, row j) is at world X = i * 100 cm, Y = j * 100 cm. +Y is south. "
                       "Game (0, 0) is the region's NW corner (lat 32.925, lon 35.480).",
    }
    with open(OUTPUT / "import_settings.json", "w", encoding="utf-8") as f:
        json.dump(settings, f, indent=2)
    write_readme(settings, OUTPUT / "README.md")

    # --- Checks, all read back from disk ----------------------------------
    w, h, depth, colour = png_header(png_path)
    back = np.asarray(Image.open(png_path)).astype(np.uint16)
    r16 = np.fromfile(r16_path, dtype="<u2").reshape(ny, nx)
    mask_back = np.asarray(Image.open(mask_path)) == 255
    mw, mh, mdepth, mcolour = png_header(mask_path)

    back_m = decode(back, z_scale, loc_z)
    err_m = np.abs(back_m - grid)
    unit_m = step_cm / 100
    checks = {
        "png_header": {"width": w, "height": h, "bit_depth": depth, "colour_type": colour,
                       "ok": (w, h, depth, colour) == (nx, ny, 16, 0)},
        "png_values_equal_written": bool(np.array_equal(back, values)),
        "r16_equals_png": bool(np.array_equal(r16, back)),
        "r16_size_bytes": r16_path.stat().st_size,
        "height_unit_m": unit_m,
        "max_error_m": float(err_m.max()),
        "max_error_units": float(err_m.max() / unit_m),
        "error_under_one_unit": bool(err_m.max() < unit_m),
        "lake_surface_decodes_to_m": float(decode(np.array([round(lake_value)]), z_scale, loc_z)[0]),
        "row0_is_north": "row 0 = game y 0 (north edge), unchanged from the grid",
        "lake_mask_header": {"width": mw, "height": mh, "bit_depth": mdepth, "colour_type": mcolour},
        "lake_mask_matches": bool(np.array_equal(mask_back, mask)),
        "headroom_free_fraction": round(1 - (hmax - hmin) / (65535 * unit_m), 4),
    }
    if not (checks["png_header"]["ok"] and checks["png_values_equal_written"] and checks["r16_equals_png"]
            and checks["error_under_one_unit"] and checks["lake_mask_matches"]):
        raise SystemExit("Stage 5 check failed:\n" + json.dumps(checks, indent=2))

    render_check(png_path, mask_path, settings, params, RENDERS / "stage5_check.png")

    report = {"z_scale": z_scale, "location_z_cm": loc_z, "checks": checks,
              "file_sizes_bytes": {p.name: p.stat().st_size for p in
                                   (png_path, r16_path, mask_path)}}
    with open(RENDERS / "stage5_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


def render_check(png_path, mask_path, settings, params, path):
    """Hillshade decoded from the exported PNG, using only the import settings."""
    p1 = params["stage1"]
    v = np.asarray(Image.open(png_path))
    water = np.asarray(Image.open(mask_path)) == 255
    h = decode(v, settings["scale"]["z"], settings["location_cm"]["z"])

    ls = LightSource(azdeg=p1["hillshade_azimuth_deg"], altdeg=p1["hillshade_altitude_deg"])
    land = ListedColormap(plt.get_cmap("terrain")(np.linspace(0.25, 1.0, 256)))
    rgb = ls.shade(h, cmap=land, norm=Normalize(0.0, float(h.max())), blend_mode="soft",
                   vert_exag=p1["hillshade_vert_exag"], dx=1, dy=1)
    depth = np.where(water, -h, 0.0)
    wrgb = plt.get_cmap("Blues")(Normalize(-1.0, float(depth.max()))(depth))
    rgb[water] = wrgb[water]

    ny, nx = h.shape
    fig, ax = plt.subplots(figsize=(9, 11.5), dpi=150)
    ax.imshow(rgb, extent=[0, nx - 1, ny - 1, 0], interpolation="bilinear")
    ax.set_title(f"Stage 5: decoded from output/heightmap.png + lake_mask.png\n"
                 f"Z scale {settings['scale']['z']}, Z location {settings['location_cm']['z']:.4f} cm; "
                 f"heights {h.min():.2f} to {h.max():.2f} m")
    ax.set_xlabel("Game X (m, east) = Unreal X / 100")
    ax.set_ylabel("Game Y (m, south) = Unreal Y / 100")
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_readme(s, path):
    """Plain instructions for importing the files into Unreal."""
    e = s["encoding"]
    text = f"""# Unreal import files: lake region

Built by `python build_terrain.py --stage 5`. Don't edit these files by hand: re-run the stage.

## Files

| File | What it is |
| --- | --- |
| `heightmap.png` | Landscape heightmap. 16-bit grayscale PNG, {s['resolution']['x']} × {s['resolution']['y']}. Row 0 is the north edge |
| `heightmap.r16` | The same heights as raw 16-bit little-endian, for importers that want `.r16` |
| `lake_mask.png` | 8-bit, same size. White (255) = water, black = land. Use as a weight-map or mask for the lake area |
| `shoreline.geojson` | The lake's shoreline as one closed line, in game metres (×100 for Unreal cm). Use it for the Water Body Lake spline. Water surface at Z = 0 |
| `locations.json` | Every named place in game metres and Unreal cm (X, Y and ground Z) |
| `import_settings.json` | The values below, in machine-readable form |

## Landscape import (New Landscape → Import from File)

| Setting | Value |
| --- | --- |
| Heightmap file | `heightmap.png` |
| Section size | {s['section_size_quads']} × {s['section_size_quads']} quads |
| Sections per component | {s['sections_per_component']} |
| Number of components | {s['number_of_components']['x']} × {s['number_of_components']['y']} |
| Overall resolution | {s['resolution']['x']} × {s['resolution']['y']} |
| Location (cm) | X {s['location_cm']['x']:.0f}, Y {s['location_cm']['y']:.0f}, Z {s['location_cm']['z']:.6f} |
| Rotation | 0, 0, 0 |
| Scale | X {s['scale']['x']}, Y {s['scale']['y']}, Z {s['scale']['z']} |

Use these exact values. The Z location is the only one that isn't round: it puts the lake surface exactly at world Z = 0.

## How heights are stored

- world Z (cm) = Z location + (value − 32768) × {s['scale']['z']} ÷ 128, so each step is {e['cm_per_value']} cm.
- The lake surface is value {e['lake_surface_value']}, which is world Z = 0. Put the Water Body Lake at Z = 0.
- The file's heights run from {e['game_height_range_m'][0]} m (deepest lake bed) to {e['game_height_range_m'][1]} m, as values {e['value_range'][0]}–{e['value_range'][1]}.
- These settings could hold anything from {e['covered_range_m'][0]} m to {e['covered_range_m'][1]} m, which leaves room to sculpt.

## Coordinates

{s['coordinates']} Places in `locations.json` use the same frame, so their `unreal_x_cm`, `unreal_y_cm` and `unreal_z_cm` values can be used as they are once the landscape is at location X 0, Y 0.

## Credit

Copernicus GLO-30 DEM, © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018, provided under COPERNICUS by the European Union and ESA.
"""
    path.write_text(text, encoding="utf-8")
