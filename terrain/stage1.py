"""Stage 1: get the elevation data.

1. Download the Copernicus GLO-30 DEM tile into data/ (once; later runs reuse it
   after checking its size and checksum).
2. Crop it to the region plus a margin and reproject it to UTM zone 36N, so
   distances are in metres.
3. Checks: a hillshade render with the lake visible, the lowest and highest
   heights, and the lake surface height.
"""

import hashlib
import json
import urllib.request

import numpy as np
import rasterio
from matplotlib import pyplot as plt
from matplotlib.colors import LightSource, ListedColormap, Normalize
from matplotlib.path import Path as MplPath
from pyproj import Transformer
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject
from scipy import ndimage

from .common import DATA, RENDERS, load_params


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------

def sha256_of(path):
    """SHA-256 of a file, read in chunks so large files don't fill memory."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_dem(p1):
    """Download the DEM tile if it isn't already in data/, then verify it.

    If params.json already holds a size and checksum (recorded after the first
    download), the file must match them. A failed download stops the build:
    TERRAIN.md says not to swap in another source.
    """
    path = DATA / p1["dem_file"]
    if not path.exists():
        print(f"Downloading {p1['dem_url']}")
        tmp = path.with_suffix(".part")
        try:
            urllib.request.urlretrieve(p1["dem_url"], tmp)
        except Exception as e:
            raise SystemExit(f"DEM download failed ({e}). Stopping: no other source is allowed.")
        tmp.replace(path)

    size = path.stat().st_size
    digest = sha256_of(path)
    print(f"DEM file: {path.name}, {size:,} bytes, sha256 {digest}")

    if p1["dem_size_bytes"] is not None and size != p1["dem_size_bytes"]:
        raise SystemExit(f"DEM size {size} does not match params.json {p1['dem_size_bytes']}.")
    if p1["dem_sha256"] is not None and digest != p1["dem_sha256"]:
        raise SystemExit("DEM checksum does not match params.json.")
    return path, size, digest


# ---------------------------------------------------------------------------
# Crop and reproject
# ---------------------------------------------------------------------------

def region_outline_utm(region, to_utm, steps=50):
    """The region's lat/lon box as a closed outline in UTM metres.

    The box's edges are densified because a lat/lon rectangle is slightly
    rotated and curved in UTM.
    """
    lat0, lat1 = region["lat_min"], region["lat_max"]
    lon0, lon1 = region["lon_min"], region["lon_max"]
    t = np.linspace(0, 1, steps)
    lons = np.concatenate([lon0 + (lon1 - lon0) * t, np.full(steps, lon1),
                           lon1 - (lon1 - lon0) * t, np.full(steps, lon0)])
    lats = np.concatenate([np.full(steps, lat1), lat1 - (lat1 - lat0) * t,
                           np.full(steps, lat0), lat0 + (lat1 - lat0) * t])
    e, n = to_utm.transform(lons, lats)
    return np.asarray(e), np.asarray(n)


def crop_and_reproject(dem_path, params):
    """Reproject the DEM onto a UTM 36N grid covering the region plus the margin."""
    p1 = params["stage1"]
    res = p1["utm_resolution_m"]
    margin = p1["margin_m"]
    to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:{p1['utm_epsg']}", always_xy=True)

    # Bounding box of the region outline in UTM, grown by the margin and
    # snapped outward to whole grid cells.
    e, n = region_outline_utm(params["region"], to_utm)
    west = np.floor((e.min() - margin) / res) * res
    east = np.ceil((e.max() + margin) / res) * res
    south = np.floor((n.min() - margin) / res) * res
    north = np.ceil((n.max() + margin) / res) * res
    width = int(round((east - west) / res))
    height = int(round((north - south) / res))
    dst_transform = from_origin(west, north, res, res)

    def warp(first_column, columns):
        part = np.full((height, columns), np.nan, dtype=np.float32)
        with rasterio.open(dem_path) as src:
            reproject(
                source=rasterio.band(src, 1),
                destination=part,
                src_transform=src.transform,
                src_crs=src.crs,
                src_nodata=src.nodata,
                dst_transform=from_origin(west + first_column * res, north, res, res),
                dst_crs=f"EPSG:{p1['utm_epsg']}",
                dst_nodata=np.nan,
                resampling=Resampling[p1["reproject_resampling"]],
            )
        return part

    # The land added east of the region (D90) is warped on its own: GDAL's
    # result depends slightly on the size of the output, and the first part
    # must come out exactly as before.
    more = int(round(p1["extra_east_m"] / res))
    dst = np.concatenate([warp(0, width), warp(width, more)], axis=1)
    width, east = width + more, east + more * res

    if np.isnan(dst).any():
        raise SystemExit(f"Cropped DEM has {int(np.isnan(dst).sum())} empty cells: "
                         "the region is not fully covered by the tile.")

    out_path = DATA / p1["cropped_file"]
    profile = dict(driver="GTiff", height=height, width=width, count=1, dtype="float32",
                   crs=f"EPSG:{p1['utm_epsg']}", transform=dst_transform, nodata=np.nan,
                   compress="deflate")
    with rasterio.open(out_path, "w", **profile) as f:
        f.write(dst, 1)

    bounds = dict(west=west, east=east, south=south, north=north)
    return dst, dst_transform, bounds, (e, n), out_path


# ---------------------------------------------------------------------------
# Lake surface
# ---------------------------------------------------------------------------

def find_lake_surface(dem, p1):
    """Find the lake as the largest flat area near -210 m.

    The DEM stores water as one flat surface. Take the most common height
    (0.1 m bins) in the search range, keep cells within the tolerance of it,
    and pick the largest connected patch. Returns the surface height (median of
    that patch) and the patch mask.
    """
    lo, hi = p1["lake_search_min_m"], p1["lake_search_max_m"]
    in_range = dem[(dem >= lo) & (dem <= hi)]
    if in_range.size == 0:
        raise SystemExit(f"No heights between {lo} and {hi} m: no lake found.")
    bins = np.arange(lo, hi + 0.1, 0.1)
    counts, edges = np.histogram(in_range, bins=bins)
    mode = (edges[counts.argmax()] + edges[counts.argmax() + 1]) / 2

    flat = np.abs(dem - mode) <= p1["lake_flat_tolerance_m"]
    labels, count = ndimage.label(flat)
    if count == 0:
        raise SystemExit("No flat area found at the lake height.")
    sizes = ndimage.sum(flat, labels, index=np.arange(1, count + 1))
    lake = labels == (sizes.argmax() + 1)
    surface = float(np.median(dem[lake]))
    return surface, lake, float(mode)


# ---------------------------------------------------------------------------
# Render
# ---------------------------------------------------------------------------

def render_hillshade(dem, bounds, outline, lake, surface, p1, path):
    """Hillshade of the cropped real terrain, lake tinted, region box drawn."""
    res = p1["utm_resolution_m"]
    ls = LightSource(azdeg=p1["hillshade_azimuth_deg"], altdeg=p1["hillshade_altitude_deg"])
    # Land colours only (the green-to-white part of "terrain"), so low shore
    # land is never drawn blue and the tinted lake stands out.
    land = ListedColormap(plt.get_cmap("terrain")(np.linspace(0.25, 1.0, 256)))
    norm = Normalize(vmin=surface, vmax=float(dem.max()))
    rgb = ls.shade(dem, cmap=land, norm=norm, blend_mode="soft",
                   vert_exag=p1["hillshade_vert_exag"], dx=res, dy=res)

    # Tint the lake blue over the shading, so it reads clearly.
    water = np.array([0.30, 0.55, 0.85, 1.0])
    rgb[lake] = 0.35 * rgb[lake] + 0.65 * water

    km = 1000.0
    extent = [bounds["west"] / km, bounds["east"] / km, bounds["south"] / km, bounds["north"] / km]
    fig, ax = plt.subplots(figsize=(9, 11), dpi=150)
    ax.imshow(rgb, extent=extent, origin="upper", interpolation="bilinear")
    ax.plot(outline[0] / km, outline[1] / km, color="red", lw=1.2, label="map region")
    ax.contour(np.linspace(extent[0], extent[1], dem.shape[1]),
               np.linspace(extent[3], extent[2], dem.shape[0]),
               lake.astype(float), levels=[0.5], colors="navy", linewidths=0.8)
    ax.set_title(f"Stage 1: real terrain (Copernicus GLO-30, UTM 36N)\n"
                 f"Lake surface {surface:.1f} m. Heights {np.min(dem):.0f} to {np.max(dem):.0f} m. "
                 f"Red: map region; the {p1['margin_m']} m margin is outside it")
    ax.set_xlabel("Easting (km)")
    ax.set_ylabel("Northing (km)")
    ax.legend(loc="lower right")
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Stage entry
# ---------------------------------------------------------------------------

def run():
    params = load_params()
    p1 = params["stage1"]

    dem_path, size, digest = download_dem(p1)
    dem, transform, bounds, outline, cropped_path = crop_and_reproject(dem_path, params)
    surface, lake, mode = find_lake_surface(dem, p1)

    # Heights inside the region itself (not the margin), for the report.
    res = p1["utm_resolution_m"]
    rows, cols = np.mgrid[0:dem.shape[0], 0:dem.shape[1]]
    east = bounds["west"] + (cols + 0.5) * res
    north = bounds["north"] - (rows + 0.5) * res
    inside = MplPath(np.column_stack(outline)).contains_points(
        np.column_stack([east.ravel(), north.ravel()])).reshape(dem.shape)

    render_path = RENDERS / "stage1_real.png"
    render_hillshade(dem, bounds, outline, lake, surface, p1, render_path)

    lake_area_km2 = lake.sum() * res * res / 1e6
    report = {
        "dem_file": dem_path.name,
        "dem_size_bytes": size,
        "dem_sha256": digest,
        "cropped_grid": {"width": dem.shape[1], "height": dem.shape[0], "resolution_m": res,
                         **{k: float(v) for k, v in bounds.items()}},
        "heights_whole_crop_m": {"min": float(dem.min()), "max": float(dem.max())},
        "heights_region_only_m": {"min": float(dem[inside].min()), "max": float(dem[inside].max())},
        "lake_surface_m": round(surface, 2),
        "lake_height_mode_m": round(mode, 2),
        "lake_area_km2": round(float(lake_area_km2), 2),
        "lake_surface_spread_m": {"min": float(dem[lake].min()), "max": float(dem[lake].max())},
    }
    with open(RENDERS / "stage1_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))
    print(f"Cropped DEM: {cropped_path}")
    print(f"Render: {render_path}")
