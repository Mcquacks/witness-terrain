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

## Stage 2: Game scale

**D11. The grid doesn't cover the whole region (accepted).** The spec's grid is 2269 × 3151 vertices, starting at the NW-corner origin with +X east and +Y south, both along UTM axes. The spec expected that to cover a little more than the region. It doesn't. In UTM 36N the lat/lon region box is tilted about 1.4° (grid convergence), so it needs about 2301 × 3174 vertices to fit. In game metres the corners are:

| Corner | Game X | Game Y |
| --- | --- | --- |
| NW (origin) | 0 | 0 |
| NE | 2221.4 | −54.3 |
| SW | 73.2 | 3119.1 |
| SE | 2300.3 | 3065.0 |

So two thin wedges of the region fall off the grid:
- along the north edge, up to 54 m deep at the NE corner;
- along the east edge, up to 32 m wide at the SE corner.

Together they're 1.13% of the region, all hillside. No place on the Stage 4 list is in them: the closest, Bethsaida and Hippos, are more than 100 m inside. **Decision at the Stage 2 check-in: keep the spec's formulas and grid size as written and accept the loss**, over two alternatives: rotating the game axes to true north, or growing the grid to 2395 × 3277 (19 × 26 components). The red outline in `renders/stage2_game.png` shows the full region box, so the wedges are visible. The opposite corners (NW, the SW wedge and the south strip) are filled from the 1 km margin, as the spec asks.

**D12. Lake surface carried from Stage 1.** Stage 2 recomputes the lake surface from the Stage 1 raster, and stops if it differs from `stage2.lake_surface_real_m` (−214.5 m) in `params.json`. That way the height zero can't drift quietly if Stage 1 changes.

**D13. Resampling.** "Bicubic" is done as a cubic spline (`scipy.ndimage.map_coordinates`, order 3, `resample_order`), sampled at the exact UTM position of each game vertex (one every 8 real metres). A spline passes through every original data point. It can overshoot a little at sharp breaks, by well under a metre at this data's resolution. That's an artefact of the interpolation, not invented terrain, and the smoothing that follows evens it out.

**D14. Order of operations.** Resample the real heights → convert to game height ((h + 214.5) ÷ 6) → Gaussian smooth with sigma 1.5 game m (1.5 cells, `smooth_sigma_game_m`), using nearest-edge padding. Smoothing is linear, so smoothing before or after the height conversion gives the same result.

**D15. Grid storage.** The game grid is saved as `data/game_height.npy` (float32, row 0 = north edge = game Y 0, column 0 = game X 0) for later stages. It's in `data/`, so not in Git. It is rebuilt from the DEM by `--stage 2`.

**D16. Heights below zero.** The lowest game height in the region is −0.42 m, at game (1080, 3095): real ground about 2.5 m below the lake surface in the Jordan valley, about 100 m south of the lake's tip. The south margin goes down to −1.05 m at (1097, 3145), further down the same valley. These are real data, so they are kept. Because of the smoothing, the edge cells of Stage 1's lake area now read between −0.05 and +0.64 m. Stage 3's mask and carved bed will set the water cells properly.

**D17. Stage 2 render.** The left panel is the whole grid, with the same lighting and land colours as Stage 1, Stage 1's lake area tinted blue, and the region box in red. The right panel is a 300 × 300 m detail at 1:1 around Arbel (`detail_view`), for checking that the 30 m stepping is gone. The 2× vertical exaggeration is for the render only.
