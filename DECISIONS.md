# DECISIONS.md

Assumptions made where TERRAIN.md is silent, with the reason for each. Every value named here is in `params.json`.

## Setup

**D1. Python version.** The installed Python is 3.14.7, which meets the spec's "3.11 or later". The virtual environment is `.venv/` (not in Git). `requirements.txt` pins the six direct packages and their sub-dependencies, so a fresh install matches exactly.

**D2. Random seed.** `random_seed` is 42. Stage 1 uses no randomness, but `load_params()` fixes the seed for every stage, so later stages are repeatable without extra code.

**D3. Code layout.** `build_terrain.py` only parses `--stage N` and calls `terrain/stageN.py`. `terrain/common.py` holds the paths and loads `params.json`.

**D4. `.gitignore` and the 20 MB rule.** Git can't ignore files by size, so large `output/` files have to be listed by name. At the planned grid size none should pass 20 MB (`heightmap.r16` is 2269 × 3151 × 2 bytes, about 14.3 MB), so none is listed yet. This gets re-checked at Stage 5. `.venv/` is also ignored.

## Stage 1: Elevation data

**D5. The downloaded DEM.** The tile came from the spec's AWS address with no changes.

| | |
| --- | --- |
| File | `data/Copernicus_DSM_COG_10_N32_00_E035_00_DEM.tif` |
| Size | 44,324,196 bytes |
| SHA-256 | `5b088dc8b6d9fab50873ea6daf7459141b4ee2e52cdd23b73297adf6bf602d22` |
| S3 ETag | `e7fd058d905df16b6a3499592d9a3ed9`, last modified 9 May 2022 |

The size and checksum are in `params.json`. Later runs check them and stop if the file doesn't match.

**D6. Heights are geoid heights.** Copernicus GLO-30 heights are relative to the EGM2008 geoid, roughly sea level. They are used as they are: every game height is later measured from the lake surface, so the datum makes no difference.

**D7. Crop.** The region's lat/lon box is traced in UTM 36N, with each edge sampled at 50 points, because the box is slightly rotated and curved in UTM. Its bounding box is grown by the 1 km margin (`margin_m`) on every side, then snapped outward to whole 30 m cells. The result is 681 × 914 cells, from E 730,890 to 751,320 and N 3,619,740 to 3,647,160. That's 20.4 × 27.4 km, so the corners hold a little more than 1 km of margin.

**D8. Reprojection resolution and method.** The output grid is 30 m (`utm_resolution_m`), matching the data's nominal resolution. The tile is 1 arc-second, about 31 m north–south and 26 m east–west at this latitude, so 30 m adds no detail and drops very little. Bilinear resampling (`reproject_resampling`) was chosen over cubic because it can't overshoot, so it creates no heights the data doesn't have. The finer game grid is made in Stage 2. The cropped raster is saved as `data/dem_utm36n_crop.tif`.

**D9. How the lake surface is found.** The DEM stores the lake as one flat height. The code finds it like this:
1. Take the most common height, in 0.1 m bins, between −220 and −200 m (`lake_search_min_m`, `lake_search_max_m`).
2. Keep the cells within 0.5 m of it (`lake_flat_tolerance_m`).
3. Keep the largest connected patch of those cells.

The surface is the median height of that patch: **−214.5 m**.

The spec says "around −210 m". −214.5 m is close, and plausible for the lake level when the elevation data was captured (2011–2015, a run of dry years). It's the data's own value, so it is used as it is. This is the same flat patch Stage 3's lake mask will start from.

**D10. Hillshade render.** Light comes from the north-west (azimuth 315°, altitude 45°), with 2× vertical exaggeration so the low hills read. The land colours run green to white, from the lake surface up to the highest point. The lake is tinted blue and outlined. The red line is the map region, and everything outside it is the margin.
