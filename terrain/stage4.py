"""Stage 4: locations.

1. Convert each place in params.json (lat/lon) to game metres with the same
   transform as the terrain (Stage 2), and read the ground height at that
   point from the carved grid (Stage 3), bilinearly.
2. A land place that lands in the lake, or the wreck (the one water place)
   that lands on land, is moved to the nearest correct grid cell. Every move
   is recorded in the output and the report.
3. Unreal centimetres: X = game x * 100, Y = game y * 100, Z = ground * 100.
4. Write output/locations.json.
5. Checks: renders/stage4_locations.png (every place dotted and labelled),
   and straight-line game distances from Capernaum.
"""

import json

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import LightSource, ListedColormap, Normalize
from scipy import ndimage

from .common import DATA, OUTPUT, RENDERS, load_params
from .stage2 import game_transform


def load_stage3(params):
    p3 = params["stage3"]
    hpath, mpath = DATA / p3["carved_height_file"], DATA / p3["mask_file"]
    if not hpath.exists() or not mpath.exists():
        raise SystemExit("Stage 3 outputs are missing: run --stage 3 first.")
    return np.load(hpath).astype(np.float64), np.load(mpath)


def nearest_cell(target_mask, x, y):
    """Nearest grid vertex (col, row) where target_mask is True, and its distance.

    distance_transform_edt on the inverse mask gives, for every cell, the index
    of the nearest True cell.
    """
    _, (ri, ci) = ndimage.distance_transform_edt(~target_mask, return_indices=True)
    r0, c0 = int(round(y)), int(round(x))
    r, c = int(ri[r0, c0]), int(ci[r0, c0])
    return c, r, float(np.hypot(c - x, r - y))


def run():
    params = load_params()
    p4 = params["stage4"]
    scale = params["landscape"]["unreal_xy_scale"]
    height, mask = load_stage3(params)
    ny, nx = height.shape
    _, lonlat_to_game, _, _ = game_transform(params)

    def ground(x, y):
        return float(ndimage.map_coordinates(height, [[y], [x]], order=1)[0])

    def in_water(x, y):
        return bool(ndimage.map_coordinates(mask.astype(float), [[y], [x]], order=1)[0] >= 0.5)

    records, moves = [], []
    for place in p4["places"]:
        x, y = (float(v) for v in lonlat_to_game(place["lon"], place["lat"]))
        if not (0 <= x <= nx - 1 and 0 <= y <= ny - 1):
            raise SystemExit(f"{place['name']} is off the game grid at ({x:.1f}, {y:.1f}).")
        want_water = place.get("water", False)
        rec = {"name": place["name"], "lat": place["lat"], "lon": place["lon"],
               "kind": "water" if want_water else "land"}
        # Places re-sited at a check-in keep the map plan's original lat/lon.
        if "map_plan_lat" in place:
            rec["map_plan_lat"], rec["map_plan_lon"] = place["map_plan_lat"], place["map_plan_lon"]

        if in_water(x, y) != want_water:
            # Wrong side of the shoreline: move to the nearest correct cell.
            target = mask if want_water else ~mask
            nxp, nyp, dist = nearest_cell(target, x, y)
            move = {"name": place["name"], "from_game_xy": [round(x, 2), round(y, 2)],
                    "to_game_xy": [nxp, nyp], "distance_m": round(dist, 2),
                    "reason": "land place was in the lake" if not want_water else "water place was on land"}
            moves.append(move)
            rec["moved"] = move
            x, y = float(nxp), float(nyp)

        h = ground(x, y)
        rec.update({
            "game_x_m": round(x, 2), "game_y_m": round(y, 2), "ground_height_m": round(h, 3),
            "unreal_x_cm": round(x * scale, 1), "unreal_y_cm": round(y * scale, 1),
            "unreal_z_cm": round(h * scale, 1),
        })
        records.append(rec)

    # Final check: everything is now on the right side of the shore.
    for r in records:
        if in_water(r["game_x_m"], r["game_y_m"]) != (r["kind"] == "water"):
            raise SystemExit(f"{r['name']} is still on the wrong side of the shoreline.")

    out = {
        "units": {"game": "metres, x east, y south (+Y south), origin NW corner (lat 32.925, lon 35.480)",
                  "unreal": "centimetres, X = game x * 100, Y = game y * 100, Z = ground height * 100",
                  "height_zero": "lake surface"},
        "places": records,
    }
    with open(OUTPUT / "locations.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    by_name = {r["name"]: r for r in records}
    a = by_name[p4["distance_from"]]
    distances = {}
    for name in p4["distance_to"]:
        b = by_name[name]
        distances[f"{a['name']} to {name}"] = round(float(np.hypot(b["game_x_m"] - a["game_x_m"],
                                                                   b["game_y_m"] - a["game_y_m"])), 1)

    render(height, mask, records, params, RENDERS / "stage4_locations.png")

    report = {"places": len(records), "moves": moves, "distances_game_m": distances,
              "heights_m": {r["name"]: r["ground_height_m"] for r in records}}
    with open(RENDERS / "stage4_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False))


def render(height, mask, records, params, path):
    """Game hillshade with the lake, every place dotted and labelled."""
    p1, p4 = params["stage1"], params["stage4"]
    ls = LightSource(azdeg=p1["hillshade_azimuth_deg"], altdeg=p1["hillshade_altitude_deg"])
    land = ListedColormap(plt.get_cmap("terrain")(np.linspace(0.25, 1.0, 256)))
    rgb = ls.shade(height, cmap=land, norm=Normalize(0.0, float(height.max())), blend_mode="soft",
                   vert_exag=p1["hillshade_vert_exag"], dx=1, dy=1)
    rgb[mask] = 0.4 * rgb[mask] + 0.6 * np.array([0.30, 0.55, 0.85, 1.0])

    ny, nx = height.shape
    fig, ax = plt.subplots(figsize=(10, 13), dpi=150)
    ax.imshow(rgb, extent=[0, nx - 1, ny - 1, 0], interpolation="bilinear")
    offsets = p4["label_offsets"]
    for r in records:
        x, y = r["game_x_m"], r["game_y_m"]
        colour = "navy" if r["kind"] == "water" else "crimson"
        if "moved" in r:
            fx, fy = r["moved"]["from_game_xy"]
            ax.annotate("", (x, y), (fx, fy), arrowprops=dict(arrowstyle="->", color="black", lw=0.8))
            ax.plot(fx, fy, "o", mfc="none", mec="black", ms=5)
        ax.plot(x, y, "o", color=colour, mec="white", mew=0.8, ms=6)
        dx, dy = offsets.get(r["name"], [6, -6])
        ax.annotate(r["name"], (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7.5,
                    ha="left" if dx >= 0 else "right", va="center",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))
    ax.set_xlim(0, nx - 1)
    ax.set_ylim(ny - 1, 0)
    ax.set_xlabel("Game X (m, east)")
    ax.set_ylabel("Game Y (m, south)")
    ax.set_title("Stage 4: locations on the game terrain\n"
                 "red = land place, blue = water place, hollow circle + arrow = moved")
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
