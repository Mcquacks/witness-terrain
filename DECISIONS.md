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

## Stage 3: The lake

**D18. Where the mask comes from.** The mask is Stage 1's flat water area (the largest connected patch within 0.5 m of −214.5 m), carried onto the game grid. Each game vertex samples the 30 m water/land mask bilinearly, and counts as water at 0.5 or above (`mask_threshold`). Nearest-cell sampling would give a shoreline in 3.75 game-metre stair steps. Bilinear sampling follows the data's edge between cells instead. No water is drawn by hand.

**D19. Cleaning.** The mask is one connected water body. Two holes were filled, which the spec asks for:
- 9 m² at game (686, 869), on the north-west shore;
- 253 m² at game (1470, 2907), near the south-east shore. That's about 1.6 ha real, and in Stage 1's render it shows as a small speck in the water.

Neither looks like a real island. No water specks under 50 m² (`min_speck_game_m2`) were found, so none were dropped. The thin spur at about game (1700, 510) is the Jordan's inflow channel at the north-east, which the data marks as water. It is kept.

**D20. Depth curve.** Depth is based on the distance from each water cell to the nearest land cell, in game metres. The curve has two parts:
- **Shelf** (0–40 m from shore, `shelf_width_game_m`): linear from 0 to 2 m deep (`shelf_depth_game_m`). That's a 1 in 20 slope, so it can be waded and boats can be beached.
- **Basin** (beyond 40 m): an ease-out curve, 2 + A(1 − (1 − t)^k), reaching 43 ÷ 6 = 7.167 m (`max_depth_real_m` ÷ vertical scale) at the point furthest from shore, 665 m out. A is 5.167 m. The exponent k = 6.05 is not a free choice: it's worked out so the basin starts at exactly the shelf's slope, so there's no kink at the shelf's edge. The bed then flattens into a broad deep middle, which is roughly how the real lake looks: sloping sides around a flat floor.

The spec's "deepest in the middle" is taken as the point furthest from any shore, game (1242, 1298), north of the lake's centre. The real lake's deepest point is also in the northern half.

**D21. Smoothing out creases.** A bed driven purely by distance from the shore folds into sharp creases wherever the nearest shore switches from one side to another, for example straight out from every bay. The first Stage 3 render showed this as streaks, and as a bend in the Capernaum profile at about 6 m deep. So beyond the shelf, the depth is blurred inside the lake only (a masked Gaussian, sigma 25 m, `bed_smooth_sigma_m`, so land heights never mix in). It's then blended back, using the exact curve within 40 m of shore, the blurred bed beyond 100 m, and a smoothstep between (`bed_blend_start_m`, `bed_blend_end_m`). The largest bend beyond the shelf dropped from 0.042 to 0.0008 per m. The shelf is unchanged (0.000 m difference) and the maximum depth is still 7.167 m. This is all within the carved bed, so no real data is altered.

**D22. Land is untouched.** Only water cells are given new heights. The land within 3 m of the shore (`shore_check_ring_m`) is checked and never changed. Its lowest point is +0.021 m, so no land beside the lake dips below the water surface, and water can't appear outside the shoreline. The stage stops if this check ever fails.

**D23. Shoreline export.** The clean mask is blurred lightly (sigma 1 m, `shoreline_blur_sigma_m`) and contoured at 0.5. That puts the line halfway between water and land cells without 1 m stair steps. There is exactly one contour. It is simplified (Douglas–Peucker, 0.25 m tolerance, `shoreline_simplify_tol_m`) from 8,974 to 1,673 points, a closed line 7.33 km long (58.6 km real). It is written as a GeoJSON LineString in game metres: x east, y south, origin at the NW corner, ×100 for Unreal centimetres, with the water surface at Z = 0. Because the line isn't in latitude and longitude, it isn't standard geographic GeoJSON. The file's `properties` say so.

**D24. Profile direction.** "Straight out from Capernaum" is drawn as the straight line from Capernaum to the lake's deepest point (726 m long), starting 30 m inland (`profile_back_m`). Capernaum is 13 m from the water at game (1125.7, 588.9). The line runs almost straight out from the shore there: it is 2.006 m deep at 40 m out.

**D25. Outputs for later stages.** `data/game_height_lake.npy` (the grid with the carved bed) and `data/lake_mask.npy`. Both are rebuilt by `--stage 3` from the Stage 2 grid.

## Stage 4: Locations

**D26. Same transform as the terrain.** Places go through Stage 2's own lat/lon → UTM 36N → game transform (`game_transform`), so they can't drift from the grid. Ground height is read bilinearly from the carved grid (`data/game_height_lake.npy`), so the wreck's height is the lake bed's. Whether a point counts as water is read bilinearly from the clean lake mask (water at 0.5 or above). The places and their lat/lon are in `params.json` (`stage4.places`). The wreck is marked `"water": true`, and every other place is land.

**D27. Unreal values.** X = game x × 100, Y = game y × 100, Z = ground height × 100, all in centimetres, with the lake surface at Z = 0. The spec gives these exactly. Z is the ground height, so an actor placed there sits on the terrain.

**D28. One place moved: Lepers' camp.** Its coordinates (lat 32.8880, lon 35.6030) land at game (1450.7, 478.2), 42 m out in the lake off the north-east shore. As the spec says, it was moved to the nearest land cell, game (1451, 436), a 42.2 m move due north. Its ground height there is 0.09 m, so it now sits right at the water's edge, 1 m from the water. "Nearest correct cell" was taken literally. If the camp should sit further inland, its coordinates in `params.json` should change rather than the code. The move is also recorded in the place's `moved` field in `output/locations.json`. The wreck is on the lake bed as given, 6.82 m deep, and was not moved.

**D29. Three places re-sited (decided at the Stage 4 check-in).** The map plan's coordinates put three places at heights that didn't match their names. The spec only moves places that are on the wrong side of the shoreline, so these were raised at the check-in. New positions were worked out from the terrain, and both were approved:

| Place | Map plan (lat, lon) | Where that lands | New (lat, lon) | Where it lands now | How the new point was found |
| --- | --- | --- | --- | --- | --- |
| Hot springs (Hammat) | 32.7570, 35.5530 | 26.0 m up a steep slope, 87 m from the shore | 32.7596, 35.5586 | 1.7 m, at the shore, 12 m from the water | The nearest land 8–12 m from the water |
| Flooding wadi (mouth) | 32.8660, 35.5120 | 15.8 m up, 290 m inland | 32.8633, 35.5192 | 4.9 m, where the wadi meets the Gennesaret plain | The point where a downhill trace stops |
| Jordan outlet (south edge) | 32.7080, 35.5720 | 3.0 m up, 82 m south of the lake's tip | 32.7108, 35.5770 | 1.7 m, on the lake's south shore | The nearest land 8–12 m from the water |

How the points were found:
- **Hot springs and Jordan outlet:** the nearest land cell 8–12 m from the water, so the point sits at the shore without touching the water.
- **Wadi mouth:** a steepest-descent trace downhill from the map-plan point, on the grid lightly smoothed (sigma 4 m), so the trace isn't caught by small bumps. It stops where the wadi flattens onto the plain, 200 m from the lake. That point was chosen over the nearest lake shore (lat 32.8609, lon 35.5351), because a flooding wadi spreads out onto the plain where it leaves the hills.

The moves are 602 m, 738 m and 567 m in real distance (75, 92 and 71 game m). The new lat/lon, rounded to 4 decimals (about 10 m real), is in `params.json`. The map plan's originals are kept beside them as `map_plan_lat` and `map_plan_lon`, and are copied into `output/locations.json`, so the game's design doc can be updated to match. The heights in the table are the final values from `locations.json`.
**D30. Distances.** These are straight-line distances in the horizontal game plane (x, y), not along the ground. Capernaum to Tiberias is 1,492 m, as the spec expects (about 1.5 km). Capernaum to Magdala is 1,038 m, and Capernaum to Hippos is 1,720 m.

**D31. Two places added (TERRAIN.md updated on 19 Dec 2026).** Tel Kinrot (ruin mound), lat 32.8690, lon 35.5400, and Tel Bet Yerah (ruin mound), lat 32.7186, lon 35.5728, were added to the spec's Stage 4 table and to `params.json`. Both are land places, and both land on dry ground, so the code didn't need to move either:
- **Tel Kinrot:** game (720.2, 759.6), 10.9 m up, 31 m from the water, on the north-west shore between Tabgha and the wadi mouth.
- **Tel Bet Yerah:** the map plan's point (lat 32.7186, lon 35.5728) lands at game (1154.7, 2835.3), only 0.8 m up and 7 m from the water. That's low for a ruin mound, and is probably the mound's lakeside edge. **Re-sited to the mound's top (decided at the Stage 4 check-in):** lat 32.7170, lon 35.5724, game (1150.5, 2857.6), 4.41 m up and 21 m from the water. The top was found as the highest land within 40–80 m of the given point. The answer is the same at every radius in that range, and the point is a true peak: the highest point within 15 m all round, about 6 m above the lowest ground within 40 m. At larger radii the highest ground is the western hills rising away, not the mound. The move is 23 m (about 184 m real) to the south. The exact peak is 4.46 m, and rounding to 4 decimals puts the point 0.05 m below it. The original is kept as `map_plan_lat` and `map_plan_lon`, as in D29.
Nothing else in the update changed. The table still lists the map-plan coordinates for the three places re-sited in D29, and `params.json` keeps the approved new values. The Capernaum distances are unchanged.

## Stage 5: Export for Unreal

**D32. How Unreal reads the heights.** Unreal turns a 16-bit value v into a world height as Z location + (v − 32768) × Z scale ÷ 128 cm, so Z scale 100 spans 512 m. The export encodes each vertex as v = 32768 + (h × 100 − Z location) × 128 ÷ Z scale, rounded to the nearest whole value.

**D33. Z scale = 22.** The grid's heights run from −7.167 m (the deepest lake bed) to +97.520 m, a range of 104.69 m. With 5% headroom (`headroom_fraction`) that's 109.92 m, and 109.92 ÷ 512 × 100 = 21.47, which rounds up to 22. That spans 112.64 m, so the free headroom is 7.1% rather than exactly 5%: rounding up to a whole number can only add room. One height step is 22 ÷ 128 = 0.171875 cm (1.7 mm).

**D34. Z location = 4517.734375 cm.** "Lake surface at Z = 0" is taken to mean world Z, not the landscape's location. That way the Water Body can sit at Z = 0, and every height in `locations.json` (×100) is already a world Z. The Z location centres the height range in the 16-bit span: (−7.167 + 97.520) ÷ 2 = 45.18 m. It's then snapped to a whole number of steps (26,285 × 0.171875 cm), so game height 0 encodes as exactly value 6,483 with no rounding. If it weren't snapped, the shoreline would land up to half a step off Z = 0. The heights use values 2,312 to 63,220, well inside 0 to 65,535. X and Y location are 0, so vertex (i, j) is at world (i × 100, j × 100) cm, which matches `locations.json` and `shoreline.geojson`.

**D35. File formats.**
- `heightmap.png`: Pillow saves the uint16 grid as a 16-bit grayscale PNG. The check reads the PNG's IHDR chunk directly and confirms 2269 × 3151, bit depth 16, colour type 0 (grayscale).
- `heightmap.r16`: the same values as raw little-endian uint16, no header, row 0 first.
- `lake_mask.png`: 8-bit grayscale, 255 = water, 0 = land, the same size as the heightmap. It's Stage 3's clean mask, unchanged.
- All three are written with no metadata, so the bytes are the same on every run.

**D36. Checks.** Everything is read back from disk:
- The PNG's values equal the values written.
- The `.r16` equals the PNG.
- Decoded back to metres, the PNG's largest error against the grid is 0.000859 m, exactly half a step. That's the most rounding can give, and it's under one unit, as the spec requires.
- Value 6,483 decodes to exactly 0.000 m.
- The lake mask reads back equal to Stage 3's mask.

`renders/stage5_check.png` is decoded from `heightmap.png` and `lake_mask.png`, using only the values in `import_settings.json`, not the grid in memory.

**D37. Git and the 20 MB rule.** The largest output is `heightmap.r16`, at 14.3 MB. Nothing passes 20 MB, so all of `output/` is in Git, as the spec says.

## Stage 6: Look at it

**D38. Everything is read from the exports.** Stage 6 decodes `output/heightmap.png` using only `import_settings.json` (Z scale 22, Z location 4517.734375 cm), and reads `lake_mask.png` and `locations.json`. It never touches the build's `.npy` grids, so the renders show what Unreal will get.

**D39. The renderer.** It's a heightfield ray-caster in plain numpy, because matplotlib's 3D plots can't put a camera at eye height inside the scene. It works like this:
- One ray per screen column. The ray steps out from the eye, 0.1 m apart near the camera and gradually further apart further out (`step_base_m`, `step_growth`), out to 4.5 km.
- Heights and colours are sampled bilinearly at each step.
- Each sample is projected using its depth along the view axis, so there's no fisheye.
- Each pixel shows the nearest sample that rises above everything in front of it.

Lake cells are drawn at height 0, as the spec asks: the lake is filled. The images are 1600 × 800 with a 70° horizontal field of view. Land is coloured by height and lit by a low afternoon sun (azimuth 250°, altitude 35°), with no vertical exaggeration, so slopes look as they will in the game. Water is shaded a little darker over deeper water, so the shelf shows. There's distance haze (5 km) and a sky gradient. There are no textures and no noise.

**D40. Cameras.**
- **From Capernaum:** standing on Capernaum, eye 1.7 m above the ground (3.3 m), aimed at the Jordan outlet at the lake's far end. That's "south down the lake", and comes out as a heading of 178°.
- **From the lake looking at Arbel:** in a boat at game (800, 1470), about 300 m off the west shore, eye 1.5 m above the water, aimed at the Arbel place (heading 272°), pitched up 3°.
- **From Hippos:** standing on Hippos, eye 1.7 m above the ground (56.9 m), due west (270°), pitched down 4° so the water fills the lower half.

These are in `params.json` (`stage6.views`).

**D41. Renderer banding fixed by finer steps (not a terrain change).** The first renders used coarser steps (0.25 m, growing 0.4% per metre). They showed faint ribbing on Arbel's slopes and a jagged far skyline from Hippos. A test with steps four times finer made the ribbing disappear and the skyline mostly smooth, so these were sampling artefacts in the renderer, not terraces in the terrain. The final renders use the finer steps (0.1 m, growing 0.1%). The terrain wasn't changed.

**D42. Arbel's cliff drop is measured on a profile.** The code finds the steepest land cell within 200 m of the Arbel place: game (261, 1378), slope 63.8°. It runs a straight line through that cell along the slope's direction (±120 m). The top is the highest point on the uphill half, and the foot is the lowest on the downhill half. The cliff faces **north**, over the valley at its foot:
- top 64.42 m, at game (262.7, 1388.1);
- foot 7.16 m, at game (250.2, 1313.9);
- **drop 57.3 m** over 75.2 m horizontally, which fits the spec's "roughly 60 m";
- 37° on average, 64° at the steepest.

The profile is in `renders/stage6_arbel_profile.png`. The real cliff has sheer faces. In the game it reads as a very steep slope rather than a vertical wall, because 30 m data and the Stage 2 smoothing round off anything sharper. This is reported, not tuned.

**D43. Artefact checks.**
- **Spikes:** no land cell differs from the median of its 3 × 3 neighbours by more than 0.5 m. The largest difference is 0.474 m, on the steepest slopes.
- **Shoreline:** one water body, and no land beside it below the water (lowest +0.021 m). In all three views the waterline is continuous.
- **Terraces:** the land height histogram, in 0.1 m bins, has one strong spike: 2.8 times the local average, at 89.3–89.4 m. Most of it is a single 3,328 m², perfectly flat patch in the far south-west corner, at game x 65–193, y 3108–3150. That's lat 32.698–32.701, lon 35.479–35.490, mostly just south of the region's edge (the margin). The original Copernicus tile has the same exact value there, 321.5 m, so this is real data and not this build's processing. It is most likely a small reservoir that Copernicus flattened, the way it flattened the lake. It isn't filled with water here, because only the lake is. It is reported, not changed. The other histogram bins stay under 1.7 times the average, and no 30 m stepping shows in the renders.
- **Map edge:** at the far left of the Hippos view (bearing 235°), rays leave the grid at its south edge about 2 km out, so that stretch of skyline is the map's cut edge, not a hill.

## World rules (TERRAIN.md updated on 19 Dec 2026)

**D44. Spec update.** The new TERRAIN.md adds "Stage 7: The map's edges" and "World rules: joining future regions". It was moved from the Drive into this repo, like the last update. The Drive copy was based on the older text, so the four re-sited Stage 4 coordinates and the note about them (D29, D31) were re-applied. All 23 table rows were checked against `params.json` and match.

**D45. World origin and height zero recorded, no terrain rebuilt.** Stages 1 and 2 already computed both, so following the spec's last World rules line, they were only written into `params.json`:
- `world_origin`: lat 32.925, lon 35.480 in EPSG:32636, which is easting **731896.9317899564 m**, northing **3645701.408985734 m**, at full precision (pyproj 3.8.0, PROJ 9.8.1). It's the same point Stage 2 uses as its origin, and `renders/stage2_report.json` shows it rounded to 731896.93, 3645701.41.
- `world_height_zero_m`: **−214.5 m**, the lake surface Stage 1 found. That's the median of the flat lake patch in Copernicus GLO-30 (EGM2008 heights). It's the same value as `stage2.lake_surface_real_m`. From now on it's a fixed number for every region, not something each region measures.

The existing code still works out the origin from lat/lon and checks the lake surface against `stage2.lake_surface_real_m`. Both give exactly these values, so nothing in `output/` changes. A future region should read `world_origin` and `world_height_zero_m` directly rather than recomputing them.

**D46. Edges.** As decided at this check-in:

| Edge | Mark | Toward |
| --- | --- | --- |
| North | `joins_later` | Upper Galilee and the imperial road to Damascus |
| East | `permanent` | The Golan escarpment above the east shore |
| South | `joins_later` | The Jordan valley, toward Samaria and Judea |
| West | `joins_later` | Sepphoris and Lower Galilee, beyond Arbel |

The spec names only Samaria and Judea, which both lie south. North and west were added as joining later, and east was kept as the permanent border. For Stage 7, the steepening on the north, south and west edges is temporary and will be rebuilt away when those regions join. Real cliffs such as Arbel stay either way.

## Stage 7: The map's edges (first version, superseded)

> D47–D56 describe the first Stage 7, which steepened the edges into cliff walls and shaped Arbel into a sheer face. TERRAIN.md's Stage 7 was then rewritten, and that work was undone (D57). They are kept as a record only.

**D47. West wall: Option B, the ridge above Tiberias (assumed).** Two routes for the west wall were offered at this check-in (`renders/proposals/stage7_option_A_border.png`, `stage7_option_B_ridge.png`). The question went unanswered, so B was taken: it follows real high ground almost all the way (0.9 km of 9 km with under 4 m of real rise, against 1.9 km for A, plus 0.45 km in A where the land falls away outward). Cost: the south-west hill country beyond the ridge (about 13% of the grid) is scenery, not playable. All 23 places stay inside. Easy to revisit: it is the `route` settings in `params.json`.

**D48. Arbel's north face made a true sheer cliff (user request).** Asked for at the start of Stage 7: shape the upper two-thirds of the face near-vertical (80° or more), with one or two narrow ledges for caves, keeping the cliff top's line and the land below.
- The top line is found per column (where the ground starts falling faster than 30° north of the plateau), x 175–335, lightly smoothed. Nothing behind it changes (largest change 0.001 m, from encoding).
- Along its normals the face drops two-thirds of the real top-to-foot height in three near-vertical steps (88° as drawn), split by two ledges at about one-third and two-thirds of the way down (3.5 m wide as drawn, about 2–3 m measured; each runs along part of the face, so profiles have one or two). The steps' depths wobble a little along the face.
- Below the face a bench falls slowly, then faster, to rejoin the real slope where it has dropped 5 m below the face's foot, matching its height and slope there; past that (at most 68 m from the top) nothing changes. The valley floor is untouched. This is the one way the "land below" had to change: a vertical face at the old top line needs the slope under it cut back (deepest cut 32.6 m).
- The cliff's height fades to nothing over 40 m at each end, so it blends into the hillside.
- Measured from the exported heightmap: on the Stage 6 profile the face's two steps average 85.2° (before: 43.9° over the same height), and 95% of the sheer part's drop is on ground steeper than 80°. Along the whole full-height face the median is 85% (worst profile 65%: corners where a step meets a ledge fall on part of a 1 m cell). Steepest triangle 87.8° (before 64.2°).
- On a 1 m grid a near-vertical face shows fine vertical ribbing in close renders (`renders/stage7_arbel_face.png`). The caves and any rock meshes will hide it.
- Render: `renders/stage7_arbel_profile.png`, before and after.

**D49. Walls: where they run.** A least-cost route on a 4 m grid between the road gaps, preferring ground that rises outward, staying at least 40 m from the water, 30 m from the border (except where it meets a gap) and 40 m from every place, inside a search zone 400 m deep (1000 m on the west). Each leg is limited to the angle between its two gaps as seen from the map's centre, so it can't wrap round the wrong way. The line is smoothed (20 m) and wobbled sideways at two scales (3 m and 0.7 m), so it is never straight.

**D50. Walls: how they are shaped.** Across a 50 m band (25 m each side), the band's real rise is squeezed into one face at the line: the land inside is lowered and the land outside raised by up to half the face, the band's edges don't move, and the land keeps its own detail. Face height = 80% of the band's real rise, at least 5 m and at most 30 m. Faces up to about 9 m are one hard step between neighbouring vertices (any narrower slope would leave walkable vertices partway up on a 1 m grid); taller ones are drawn at 80°.
- Where the real rise is under 5 m, the face is built up to 5 m: 582 m of the east and north-east leg, 282 m of the south-west leg and 842 m of the north-west leg (1.7 km of 8.5 km). These are the places where the land has no real cliff to use.
- Arbel's reshaped face is left alone by the walls (0 cells touched).

**D51. Wall checks.** All read from the exported heightmap.
- Slope: along every metre of every wall, the steepest triangle within one cell is over 70° (lowest 77.5°). `renders/stage7_slope.png`.
- Proof no one can walk out: every triangle of the map is grouped with its walkable neighbours (slope 70° or less), for both ways Unreal can split a quad. No group reaches both inside and outside the walls. (The first full-map run found one shared group; it was the test, not a leak: the polygon used to mark "inside" was a cell off from the wall's step. The mask now uses the same rule as the step.)
- No water cell changed, no place's height changed (largest 0.001 m), all places are inside.

**D52. Road gaps.** The walls end at the border on each side of a gap, so the gap is the stretch of border between them (`output/edge_exits.json`):
- North, Imperial road toward Damascus: x 1560–1912 (352 m), east of the Jordan inlet's hills.
- West, road toward Sepphoris: y 1164–1308 (144 m), the Wadi Arbel pass between Mt Nitai and Arbel.
- South, Jordan valley: x 768–1988 (1220 m), the whole valley floor.
Each has a suggested marker point 30 m in from the border. The walkable ground runs up to the landscape's edge in each gap, so whatever goes there in Unreal (the caravan stop) has to meet the player before it.

**D53. Far terrain.** `output/far_terrain.png`, 505 × 568 vertices at 16 m (8 × 9 components of 63 quads), reaching 2.9–3.0 km beyond every border. It is the same Copernicus data at the same 1:8 / 1:6 scales and the same height zero, lightly blurred before the coarse sampling.
- It needed the next tile north: `Copernicus_DSM_COG_10_N33_00_E035_00_DEM.tif` from the same AWS bucket (approved), 29,293,414 bytes, SHA-256 `5c354a55aa89f068d837d5cdbae342702b35c2735866ff7f16873b2fe0e85b37`. Both tiles are verified on every run.
- Under the main map it is sunk 30 m out of sight. In a 16 m strip inside the border, and the first ring of vertices outside it, it is held under the main ground: each vertex takes the lowest main height within 16 m, minus 0.5 m. Checked at every main vertex: nowhere is the far terrain above the main ground (closest 0.03 m below).
- Own import values (`output/far_terrain_import_settings.json`): location X −289800, Y −296100, Z 9828.4375 cm; scale 1600 × 1600 × 56. Heights −37.2 to 233.7 m (Mt Meron is inside it, to the north-west).

**D54. Main heightmap re-exported.** Stage 7 overwrites `output/heightmap.png` / `.r16` with the walled terrain. The height range (−7.17 to 97.52 m) still fits Stage 5's import values, so they are kept: Z scale 22, Z location 4517.734375 cm. Nothing changes for Alex's import settings; `output/README.md` now also covers the walls, the gaps and the far terrain.

**D55. Views.** Edge renders from inside the map, with the far terrain beyond the border: north from Chorazin, the north gap from Bethsaida, east from the lake at the Golan wall, south from Tel Bet Yerah, west from Magdala up Wadi Arbel, and Arbel's face from the valley below.

**D56. The low walls look built.** Where the real rise is small (mostly the north and north-west hills, and short stretches on the east side where the wall crosses a gully), the 5–7 m wall is a fairly even band that follows the ground, which reads more like a built wall than a cliff (`renders/stage7_edge_north.png`). It does its job, but it doesn't fully meet "no flat walls". Options are left for review: more variation in face height along the line, or rock dressing in Unreal.

## Stage 7: The map's edges (as rewritten)

**D57. Spec update, and the first Stage 7 undone.** TERRAIN.md's Stage 7 was rewritten: no artificial cliffs or steepening anywhere. The player is stopped at a boundary with a message, built in Unreal. Arbel's face stays a smooth slope, with a mask for rock meshes. The new file was moved in from the Drive. As before, the Drive copy had the older Stage 4 table, so the four re-sited coordinates and their note (D29, D31) were re-applied; nothing else was changed. All the first version's terrain work is undone:
- Stage 5 was re-run, and `output/heightmap.png`, `.r16`, `import_settings.json`, `README.md` and `lake_mask.png` are byte-identical to the Stage 5/6 commit again.
- Stage 7 no longer writes the main heightmap at all; it reads it back and checks it.
- The first version's outputs that the new spec doesn't ask for are removed: `output/edge_exits.json`, the edge, gap and Arbel-profile renders, and `renders/proposals/`. They remain in Git history (commit c1fdc6a).
- The wall and Arbel-shaping settings are gone from `params.json`; the far-terrain settings and the N33 tile record are kept.

**D58. Boundary.** `output/boundary.json`: a rectangle 20 m inside the heightmap's edge (game x 20–2248, y 20–3130; Unreal cm ×100), clockwise from the north-west corner, split into four edges. Each edge has its message key, its status from `params.json` (`edges`), and two texts: the story version (naming the act) and the first-release version ("in a future update"). East is permanent and its text is the same in both. A plain rectangle was used because the spec asks for "about 20 m inside the heightmap's edge" and the land itself is left alone. Every place is inside (closest: Hippos, 108 m), and so is the whole lake (133 m clear).

**D59. Arbel's face: real shape kept.** The real face is already a smooth slope under the spec's "about 65°": steepest triangle 64.2°. The heightmap is left exactly as Stage 5 exported it. Stage 6's checks still hold on it (no spikes, no terracing beyond what Stage 6 approved, one water body).

**D60. Arbel cliff mask.** `output/cliff_mask_arbel.png`: 8-bit, same size and orientation as the heightmap, 255 = where rock cliff meshes go. It is the ground steeper than 45° in a search box round Arbel (game x 0–420, y 1250–1560), kept only where it joins the Stage 6 steepest cell (261, 1378). Small gaps are closed, holes filled, and it is widened 2 m so meshes can cover the face's top edge and foot. Result: 4,356 m², a band along the plateau's steep north edge, game x 87–306, y 1363–1470, mean slope 51°.
- 35° was tried first; it took in the whole hillside down into the valley, more than "the face".
- 54° kept only the steepest core and dropped the face's western half.

**D61. Far terrain.** Unchanged in method from D53, now built against the unmodified heightmap: 505 × 568 vertices at 16 m, about 2.9–3.0 km beyond each edge of the heightmap, heights −37.2 to 233.7 m. It stays under the main ground at every main vertex (closest 0.03 m below).

**D62. Checks.**
- Slope map (`renders/stage7_slope.png`): compared with Stage 6's terrain (Stage 5's 16-bit export of the Stage 3 grid), no quad anywhere is steeper. The comparison has to use the 16-bit version: against the unrounded grid, rounding alone shows up as increases of up to 0.14°.
- Edge views (`renders/stage7_edges.png`): one from 70 m inside each edge, boundary painted red, far terrain beyond.
- Arbel (`renders/stage7_arbel.png`): from the valley floor below the face, plain and with the mask tinted.
- The stage gives byte-identical files when run twice.

## Lepers' camp coordinates (after Stage 7)

**D63. Lepers' camp: the table now gives the position the build moved it to.** The map plan's coordinates (lat 32.8880, lon 35.6030) land 42 m out in the lake, and Stage 4 has always moved the camp to the nearest land cell, game (1451, 436) (D28). TERRAIN.md's Stage 4 table and `params.json` now give that position directly: lat 32.89104, lon 35.60311, which converts to game (1450.98, 436.07). The originals are kept as `map_plan_lat` / `map_plan_lon`, like the other four re-sited places.
- It needs 5 decimals. At 4 (32.8910, 35.6031) it converts to game (1450.88, 436.63), whose nearest cell is water, so the build would move it again.
- Stage 4 was then re-run (nothing else). In `output/locations.json` only the camp's entry changed: the new lat/lon, the `map_plan_*` fields, no `moved` record (no place needs moving now), and game (1450.98, 436.07), ground 0.079 m (was (1451, 436), 0.092 m). The Capernaum distances are unchanged. Stage 7's outputs, built from the old entry, differ by under 0.1 m for this one place and were not rebuilt.

## Towns (World rules)

**D64. Town size rule recorded, and Capernaum's footprint checked (read-only).** The decision is now rule 5 under World rules in TERRAIN.md. Buildings and streets are full size and only a town's footprint shrinks, most along the shore and less inland. Houses are packed wall to wall on 2–3 m lanes, with wide main streets only. Each town gets its own plan from its historical site. Capernaum is about 300 m along the shore (480 m real) by 140 m inland, about 55 house compounds, with a plan in the artifact linked in TERRAIN.md and README.md. Nothing was rebuilt and no output changed.

Earlier versions of the footprint were checked first:
- a 300 × 140 m east–west box, which ran 14% into the lake because the shore here rises about 29° north of east;
- a first shoreline outline, whose straight shore edge took in 916 m² of lake and left Capernaum's point 4.3 m outside.
The plan was then revised:
- its shore side now traces the real shoreline;
- its north edge moved back so the tombs are at least 50 cubits (about 25 m) from the town (Mishnah Bava Batra 2:9; now in the Towns rule).
This result replaces the earlier ones. Outline, game metres (x east, y south), 93 points, south side = the shore:
`[[1004,653],[983,626],[974,587],[980,546],[1004,512],[1037,483],[1076,463],[1114,433],[1152,412],[1194,423],[1228,453],[1254,498],[1254,506],[1252,508],[1249,511],[1245,512],[1244,512],[1242,514],[1241,515],[1237,516],[1230,522],[1226,523],[1222,526],[1221,528],[1220,532],[1217,536],[1216,540],[1214,542],[1213,544],[1212,547],[1212,548],[1208,549],[1206,550],[1204,552],[1200,553],[1196,556],[1189,557],[1188,557],[1186,559],[1184,561],[1182,563],[1180,565],[1179,566],[1176,569],[1175,573],[1167,582],[1166,582],[1162,583],[1160,585],[1158,587],[1155,590],[1151,591],[1150,591],[1148,593],[1144,594],[1136,601],[1134,602],[1103,602],[1102,602],[1098,605],[1091,606],[1090,606],[1088,608],[1087,608],[1076,608],[1075,608],[1073,606],[1072,606],[1062,606],[1060,604],[1058,602],[1057,602],[1053,605],[1046,606],[1045,606],[1043,608],[1037,614],[1036,622],[1033,626],[1032,630],[1030,633],[1030,634],[1029,644],[1026,648],[1025,652],[1018,660],[1017,667],[1017,668],[1015,670],[1013,672],[1011,674],[1009,676],[1007,676]]`
Checked read-only against `output/heightmap.png` and `output/lake_mask.png`:
- **Shape:** 36,950 m², no self-crossings; game x 974–1254, y 412–676.
- **Water:** 129 m² (0.35%), in thin slivers along the traced shore, none more than 1 m from land: the 1 m lake mask's cells along the line. The largest is 34 m² at x 1101–1134, y 602–603.
- **Slope (land):** mean 8.1°, steepest 19.9°. Ground 0.1–18.8 m. 805 m² (2.2%) is steeper than 15°, in six small patches:
  - 220 m² up to 19.9° at x 1104–1113, y 438–470;
  - 207 m² up to 17.8° at x 989–1018, y 611–635;
  - 113 m² up to 18.3° at x 1023–1035, y 597–617;
  - 85 m² up to 19.0° at the east tip, x 1237–1253, y 498–508;
  - 61 m² up to 16.1° at x 1090–1108, y 543–554;
  - 40 m² up to 17.2° at x 979–984, y 545–555.
- **Capernaum's point** in `locations.json` (1125.7, 588.9) is inside the outline, 13.1 m from its edge, on land.
- **Edge distances:** Tombs and olive groves 29.0 m (meets the 25 m minimum), Warm springs (Tabgha) 172 m, Lepers' camp 207 m, Chorazin 298 m, all outside.


## Stage 8: Roads

**D65. Roads follow the 1880 survey, not today's roads.** The old roads round the lake are the ones the Survey of Western Palestine mapped in the 1870s, before motor roads, and its maps are in the public domain, so no credit is needed. A first version used OpenStreetMap's modern roads (routes 90, 87, 92 and others); that was dropped because OpenStreetMap requires a credit and modern highways cut through hillsides and run through modern Tiberias, not the ancient city.
- **Source:** Sheet VI, published 1880 (Palestine Exploration Fund; C. R. Conder and H. H. Kitchener), scan `File:Survey_of_Western_Palestine_1880.06.jpg` on Wikimedia Commons, 7512 × 6588 px. The workspace can't download it (Wikimedia rate-limits this host), so it was viewed in a browser and the roads traced by eye into scan-pixel points in `sources/swp_roads.json`.
- **Georeferencing:** the sheet's printed graticule gives lat/lon (inner neat-line corners: x 527 px = 35°18′ E, x 6940 px = 35°40′ E, y 600 px = 32°55′ N, y 5778 px = 32°40′ N). An affine correction in game metres, stored in the same file, was then fitted to three identified sites (Tell Hum synagogue = Capernaum, Kh. el Kerak = Tel Bet Yerah, el Mejdel) and to the survey's shoreline matched against ours (the closest 35% of shoreline points). It puts the three sites within 4 m of their places here; along the shore, half the matched points lie within about 9 m of our shoreline.
- **What was traced:** the main road from Tell Hum along the shore past et Tabghah and Khan Minia, across el Ghuweir (the Gennesaret plain), through el Mejdel, along the shore through Tiberias and south past the hot springs toward Kh. el Kerak; and the road west from el Mejdel up Wady el Hamam under the Arbel cliffs.
- **What the survey doesn't give:** Sheet VI's east side is sketchy; its Jordan mouth lands about 250 m (game) west of ours, so the road from Capernaum to the Jordan crossing was not traced. The east shore (outside Western Palestine), Bethsaida and Chorazin (Sheet IV) are laid from the terrain alone.
- **How it steers:** within 12 m of a surveyed line, travel costs 0.4 of normal, so a road keeps to the surveyed line where one runs its way and finds its own way over the land where none does.

**D66. How a road is laid.** Waypoints are in `params.json` (`stage8.roads`). Between waypoints, the cheapest path is found on a 2 m grid (scipy's Dijkstra). A step costs its length × (1 + (grade ÷ soft grade)²). Steps steeper than the road's limit can't be taken, nor can water or Arbel's cliff face. Steps within 4 m of the water cost 3 times as much, so roads keep off the beach. The path is simplified (1 m), rounded once (Chaikin) and re-sampled every 10 m.

**D67. Kinds and limits.**

| Kind | Width | Steepest | Used for |
| --- | --- | --- | --- |
| main | 6 m | 15% | the shore road |
| road | 4 m | 20% | roads between towns |
| track | 2.5 m | 35% | farms, folds, caves, the inn lane, the Hippos stair |

The game's slopes are a third steeper than the real ones (1:8 across, 1:6 up), so these limits sit a little above real ancient road grades.

**D68. The road surface is graded.** On the 1 m heightmap a path that keeps within its limit step by step can still be steeper over a few metres between the 10 m points. So the road surface height is the ground averaged over 5 points along the road, then cut or filled down to the road's limit where it is still too steep (a forward and a backward pass). `roads.json` gives both the surface and the ground. The most cut or fill on any road is 1.58 m (Inn lane); on the shore road it is 0.91 m.

**D69. Choices in the network.**
- The Hippos main street runs along the plateau (D71), from the west end, where the stair arrives, to the east end by the saddle. The Hippos stair winds up the south-west side from the harbor (D98).
- The inn on the Tiberias road stands back from the shore road, so it has its own short lane instead of the road looping up to it.
- The shore road passes through Capernaum (a waypoint at 1126, 565) and through Magdala's main street (468, 1215), and through Tiberias's low city (790, 1960) to its south gate.
- The Arbel track follows the survey's Wady el Hamam road west from Magdala, then climbs to the foot of the cliffs (300, 1385).
- Places that sit off the road (Tabgha, the Gennesaret plain) are not waypoints: a waypoint off the road makes the road run out to it and back. The road follows the survey past them.
- The terrain has no Jordan channel, so the roads cross at the toll post with no bridge; the ford is built in Unreal.
- Found while georeferencing: the survey's Hammam Ibrahim Basha (the Hammath hot springs) lands at about game (869, 2151), about 160 m north-west of the map's "Hot springs (Hammat)" place (975, 2271). Moved there in D72.

**D70. Checks** (`renders/stage8_report.json`): every road stays within its limit; no point is on water.

| Road | Kind | Length | Steepest | Most cut/fill | On a surveyed road |
| --- | --- | --- | --- | --- | --- |
| Shore road | main | 3807 m | 15.0% | 0.91 m | 61% |
| Chorazin road | road | 421 m | 20.0% | 1.18 m | 0% |
| Bethsaida road | road | 227 m | 5.4% | 0.35 m | 0% |
| Bethsaida landing road | road | 436 m | 5.1% | 0.46 m | 0% |
| East shore road | road | 1541 m | 1.8% | 0.25 m | 0% |
| Tombs track | track | 34 m | 9.1% | 0.66 m | 0% |
| Chorazin hill track | track | 181 m | 35.0% | 1.06 m | 0% |
| Shepherds' track | track | 491 m | 16.8% | 0.93 m | 24% |
| Farmsteads track | track | 579 m | 19.8% | 0.71 m | 3% |
| Arbel track | track | 235 m | 35.0% | 1.21 m | 75% |
| Hippos stair | track | 186 m | 35.0% | 1.30 m | 0% |
| Hippos main street | road | 178 m | 0.0% | 0.00 m | 0% |
| Inn lane | track | 149 m | 26.4% | 1.58 m | 41% |

## Hippos plateau and the Hammath springs

**D71. The Hippos plateau** (its sides and ramp are replaced by D98) (Stage 3, `stage3.town_ground` in `params.json`). The town plan asks for a flat top about 200 by 70 m at about 55 m for the city, falling away steeply on the north, south and west, with the saddle on the east. The real ground there is a narrow knob, 40–50 m wide above 45 m, so Stage 3 now shapes it after carving the lake:
- The flat top is a rounded rectangle 200 by 70 m, set to 55.0 m, laid along the real ridge rather than square to the map: its long axis runs from game (2062, 1962) to (2253, 2020), west-north-west to east-south-east. Its corners are at about (2072, 1929), (2263, 1987), (2243, 2053) and (2052, 1995). Square to the map, the west end would sit 30–40 m above the ground below it.
- Round the top, the ground is only ever raised, up to a slope falling 0.9 m per m (about 42°), so the hill keeps its own shape wherever it is already steeper and higher. Bumps above 55 m on the top are cut down, by at most 3.7 m.
- A ramp 12 m wide runs from the west end down to the harbor at (1912, 2028), falling 0.33 m per m, so the stair can climb straight up it. Before this the stair had to wind round to the saddle.
- The edge of the new ground is smoothed (3 m). Lake cells never change.
- The change covers game x 1903–2268, y 1884–2055, and raises the ground by up to 37.9 m at the west end. Nothing outside that box changes: a full rebuild of Stages 1–5 without the plateau gives the old heightmap exactly.
- The Stage 6 view from Hippos now stands at the plateau's west end (2068, 1975), because from the middle of the flat top the plateau's edge hides the water.

**D72. The Hammath springs follow the survey.** "Hot springs (Hammat)" moves from 32.7596, 35.5586 (game 975, 2271) to the survey's Hammam Ibrahim Basha, 32.76843, 35.54984 (game 869, 2151, ground 1.87 m, on the shore). The shore road's waypoint there moves with it, to (865, 2165).

**D73. Stage 8 adds its own part of the README.** Stage 5 writes `output/README.md` and Stage 7 adds to it. Stage 8 now adds the two road files and the Landscape Splines section too, so a full rebuild keeps them.

## Capernaum moves inland

**D74. Capernaum stands 8 m inland, and the shore road moves with it.** In the build, six lakeside houses (H1, S1, S2, H2, H4 and H8) stood on or over the waterline. Matt chose to move the whole town straight inland, by game x −3.7, y −7.1 (Unreal X −370, Y −710 cm). The jetties, quay and market stalls stay where they are.
- **Why 8 m:** the nearest house wall ends up about 4 m from the water (H8) and the other five 5 to 9 m. The limit on the other side is the tombs: the nearest house is about 28 m from them, and the rule is at least 25 m, so the town can't go past about 10 m.
- **How it was measured:** house positions were read off a photo of the build's own map, lined up with the shoreline and the floor heights. They're good to 1 to 2 m. The road in that map matches `roads.json`, so both use the same axes.
- **Shore road:** the stretch through town moves by the same step and fades back onto the old line over 70 m at each end (`shift` in `params.json`). It still keeps to its 15% limit. Only points 40 to 97 change, counting from 0.
- **Chorazin road:** starts at (1106, 461), at the end of the moved main street, instead of (1110, 468).
- **Centurion's house:** centre (1146, 409), about 20 by 25 m, long side about east to west, with its door in the middle of the south wall at about (1148, 419), facing the town and the lake (Matt: the door is on the south side; the first version had it on the west). Its old spot (1107, 453) was on the Chorazin road itself. It's now at least 13 m from any house. A new road, Centurion's lane, runs 63 m from the Chorazin road at (1102, 446), up to the door from below, and stays 23 m from the tombs' marker point.
- **Benjamin's olive press:** centre (1054, 438), about 17 by 15 m, instead of (997, 488), where it would touch house U4. It's 14 m from the nearest house, 30 m from the tombs and nearly level (1.1 m of fall).
- The sizes of these two buildings are assumptions: the plan gives none, so they use the kit's two-court house and small house.
- **Boundary stones** move to the new edges of town, beside the roads: west (946, 611), east (1274, 477), north (1098, 449).
- The heightmap doesn't change. Map: `renders/capernaum_move.png`.
- This replaces the Shore road and Chorazin road rows in D70:

| Road | Kind | Length | Steepest | Most cut/fill | On a surveyed road |
| --- | --- | --- | --- | --- | --- |
| Shore road | main | 3806 m | 15.0% | 0.91 m | 58% |
| Chorazin road | road | 412 m | 20.0% | 1.15 m | 0% |
| Centurion's lane | road | 63 m | 6.1% | 0.71 m | 0% |

**D75. Judah's tannery goes further east.** The build now has the Roman post on the shore road just east of Capernaum, where the older town plan had the tannery. The tannery moves to centre (1376, 415), about 17 by 15 m, square to the map, with its door in the south wall toward the shore road.
- **Rule:** a tannery stands at least 50 cubits (about 25 m) from a town, and only on its east side (Mishnah, Bava Batra 2:9). This spot is about 109 m from the nearest house (H12) and about 50 m from the bathhouse.
- **Site:** 5 m from the shore road's edge at its nearest corner, 18 m from the lake across the road, on ground that falls 1.8 m (2.8 to 4.6 m above the lake). The lepers' camp is about 78 m further on.
- The size is an assumption (the kit's small house). The post and bathhouse were read from a photo of the build's map and are good to a few metres. No road or heightmap change.

**D76. The lepers' rocks move east, beside the lepers' camp.** The wayside marker (number 21 in the plan doc's Map tab) stood at (1300, 477). That is now on the edge of the moved shore road and about 8 m from the Roman post, and it was about 156 m from the camp, although the story treats the rocks and the camp as one place. It moves to (1426, 420).
- **Site:** on the lake side of the shore road, 2.5 m from its edge, about 13 m from the water, about 30 m from the camp (24 m since D77) and 41 m from the tannery.
- **Story check:** the quests and dialogue only call it the rocks on the Bethsaida road, outside town, so none of them depends on the old spot. The walk from town is about 135 m longer, which matters most in Old Friends, where the player carries Hannah out to the rocks.
- The marker is only in the plan doc, so no road, location or heightmap file changes. It's drawn on `renders/capernaum_move.png`.

**D77. The lepers' camp moves off the waterline.** D28 and D63 left it on the nearest land cell, game (1451, 436), 1 m from the water and 0.08 m above it. It moves about 16 m inland to game (1450, 420): lat 32.89220, lon 35.60306. This replaces the position in D63; the map plan's originals are kept as before.
- **Site:** about 13 m from the water, 12 m from the shore road's edge, 24 m from the lepers' rocks and 65 m from the tannery. The ground there is 0.54 m above the lake, and between 0.3 and 0.6 m within 6 m of the point, so anything with a floor should be set a little above the ground.
- **How it was built:** Stage 4 wasn't re-run, because its working data isn't kept in the repo. The camp's one entry in `output/locations.json` was worked out with Stage 4's own transform, and its ground height read from the exported heightmap. No other place changes. `renders/stage4_locations.png` and Stage 7's report still use the old point.
- No road or heightmap change. Map: `renders/capernaum_move.png`.

## Stage 9: farmland

**D78. Farm areas are drawn from the evidence, then cut to the ground.** Matt asked for farmland over the whole region, placed where it likely was. "The region" is this map, the land round the lake; the rest of Galilee isn't built yet. 53 areas are listed in `params.json` (`stage9.areas`), each with its reason and one of three strengths: strong, likely or guess. No source maps first-century fields round the lake, so every outline is ours, even where the crop is well attested.
- **Gennesaret plain:** walnuts, palms, figs, olives and grapes, watered by a strong spring (Josephus, War 3.516-521). U. Leibner's survey (Settlement and History in Hellenistic, Roman, and Byzantine Galilee) calls it the only place in the survey area where large-scale irrigation was possible, with dry farming beside it. So orchards and gardens go by the water and grain further back.
- **Western hills:** mainly olives and grapes, with grain or flax in pockets of soil (Leibner). The Yavne'el valley gets only 300-400 mm of rain, so it is grain.
- **Chorazin:** its wheat is praised in the Talmud (Menahot 85a), and a large oil press was found there.
- **Arbel:** a fertile valley (Jerusalem Talmud, Peah 7:4) known for linen (Genesis Rabbah 19:1), so grain and flax.
- **Bethsaida:** a winegrower's house with a cellar and sickles was dug up on the mound, so vines at its foot and grain on the plain.
- **East shore and south end:** the weakest evidence. Placed mostly by slope, soil and water.
- The Talmud, Genesis Rabbah and the Chorazin remains are later than AD 30.

**D79. What the farm areas keep clear of.** 6 m from the lake, 1.5 m from a road's edge, town outlines, the buildings placed since D74, the reeds of the inlet, and 14 m either side of the Jordan. The terrain has no Jordan channel, so its line from the north edge through the toll post to the inlet is assumed; move it in `stage9.rivers` once Alex has built the river. Smaller streams aren't cut out.
- Slope limits: gardens 10%, flax 12%, orchards 15%, grain 18%, vines 30%, olives 32%. Heights are 1:6 and distances 1:8, so slopes here are about a third steeper than the real ones.
- The plan's reaping fields at (520, 1040) and the tombs' olive groves are checked on every run.

**D80. About two fifths of the land is farmed.** The first version farmed a fifth. Matt asked for a good bit more, though not nearly everything, as Josephus describes Galilee. So each area now spreads past its outline over ground that suits its crop (`grow_m`, 35 m unless set), and eight areas were added. Grazing doesn't spread, and nothing is planted within 8 m of the map's edge. The hills north-west of the plain and the south of the high plateau stay wild on purpose (D81).

## Stage 10: settings and wild ground

**D81. Eleven settings.** Matt wants a decent variety of settings in each region, no region that feels the same throughout, and a sense of vastness in each. The land is split by its real character into 11 settings, from the garden plain to the high plateau; the lake makes a twelfth. Farmland was arranged to help: the largest open grain is kept to the south-west, orchards to the plain, vines and olives to broken slopes, and oak woodland to the wild hills and the plateau's south.

**D82. Vastness is checked, not assumed.** For every setting the build finds the point that sees the most ground and water. All reach more than 2 km on a map 2.3 by 3.2 km. The test uses the bare terrain and the lake surface, so trees, buildings and haze will shorten views in the game. The cliff-foot shore's viewpoint is held below 25 m, since its highest ground belongs to the plateau's look.

**D83. Wild cover is a rule, not a survey.** Steeper than 60% is rock, the delta's shore and inlet are reeds, 6 m either side of a traced stream is thicket, and the rest takes its setting's cover. Pollen shows olive groves replacing oak woods round the lake by this time, so oak is kept to the rougher hills. The straight borders between settings are meant to be blended in Unreal.

**D84. Settings and regions bleed into each other.** Matt approved Stages 9 and 10 and asked that, from here on, each region's environment bleeds into the next with no obvious line. The rule covers settings inside a region and the joins between regions. Plants, ground colour, stone, sound and haze change over a wide band and at different places, never all on one line. A later region repeats the plants and ground of its neighbour along the join and thins them out inward. The masks from Stage 10 keep their hard borders for now, as the guide the blending starts from.

**D85. Soft versions of the setting and wild cover masks (Stage 11, approved).** Follows D84. One 8-bit weight image per setting (11) and per wild cover (6), in `output/blend/`. Setting weights add up to 255 on every metre of land; cover weights add up to 255 on wild ground and are 0 on fields and in the lake. The fade between settings averages about 85 m, and the largest change between two neighbouring metres is 5 of 255. The bends and widths are picks to be tuned in the game (`params.json`, `stage11`). The hard masks stay, for sound and weather areas and anything that needs one answer. The Tiberias strip loses the most, about 13% of its weight, because it is narrow. Joins with later regions are not made here: they need the neighbour's own map.

## Stage 12: plots, and the Jordan

**D86. Every field is plotted here, not in Unreal (approved).** Matt: "This is our job. He will render and skin it. We have to plot." Stage 12 divides the farmland into about 2,800 plots with walls, gates, lanes, works and trees.

- What the sources give: a beit se'ah is 784 m² and a day's plowing about 1,176 m²; dry stone fences were about 1 m high and 0.75 m thick; a private road was 2 m wide; threshing floors stood at least 25 m from town, in the wind; ten olive trees to a beit se'ah ([land management in ancient Israel](https://www.encyclopedia.com/religion/encyclopedias-almanacs-transcripts-and-maps/agricultural-land-management-methods-and-implements-ancient-erez-israel), [Jerusalem Talmud, Sheviit 1.3](https://prod.sefaria.org.il/Jerusalem_Talmud_Sheviit.1.3)).
- What is ours: no first-century field plan from Galilee was found, so the exact plots, tree spacing, floor and tower sizes, and where the works stand are picks. The middle plot is about 500 m², smaller than the real ones, to suit distances of 1:8.
- Area outlines now bend, and fields stop at uneven distances (up to about 10 m) short of valley rims, roads and the shore, so the edges aren't ruler-straight even where the land is. To make up for the ground this costs, areas spread further than in D80 (`grow_m`, 80 m unless set); 38% of the land is farmed, against 40% before. Four area centres moved (G4, E2, S2, B4).
- `params.json` held two `stage9` blocks. JSON keeps the last one, so the unused first one was removed.

**D87. The Jordan's course (approved).** Matt asked for the river's path into and out of the lake to be researched and mapped. This replaces the assumed line in D79.

- *Out of the lake (strong):* until about the 12th century the river left the lake north of Tel Bet Yerah and ran round the north and west of the mound ([acoustic imaging study](https://www.sciencedirect.com/science/article/abs/pii/S0169555X0600242X), [Khirbet Kerak](https://en.wikipedia.org/wiki/Khirbet_Kerak)). Today's outlet, south of the mound, is later. The old channel still shows in the terrain. So the Jordan outlet place moved from game (1207, 2942) to (1121, 2790).
- *Into the lake (likely):* the terrain has two troughs in the delta. The western one, under the hills, is the Jordan, and the eastern one is the Meshushim stream; the assumed line followed the wrong one. No source maps the exact first-century bed, and delta channels shift ([Bet Zayda trenches](https://www.tau.ac.il/~shmulikm/Publications/BetZayda_trenches-EPSL.pdf)).
- The toll post moved from game (1692, 306) to (1526, 379), on Antipas's bank beside the ford. The roads did not move.
- Widths, depths and the three fords are picks. The known bridge at the outlet is from the Crusader period, so the crossing there is a ford.

## Stage 13: shape the land

**D88. Rivers and road beds are cut into the heightmap here (approved).** Matt: "We cut the river channel. We do all plotting and land modeling." This replaces D87's and D69's plan of shaping the ground with splines in Unreal. The roads were included because the plan had Alex raise and lower the ground for them.

- About 80,000 m² of ground changes. The deepest cut is 5.6 m, where the Lower Jordan passes a rise at the map's south edge. River cuts are mostly 0.7 to 3.8 m deep, bed included.
- The import settings (Z scale 22, Z location 4517.734375 cm) stay the same, but the heightmap has to be imported again.
- The Meshushim stream began in mid-field. It now runs from the map's north edge, down the floor of its real gorge, to the lake (873 m).
- River widths, depths, bank slopes and verges are picks (`stage13` and `stage9.rivers` in `params.json`).
- `load_heights` now reads the uncut land from `data/`, so Stages 1 to 3 have to be run once on a new copy of the repo.
- Terrace steps are not cut. On a 1 m grid a step under 2 m high turns into a short slope, so the terrace walls still stand on sloping ground.

## Stage 14: terraces

**D89. The steps of the terraces are cut into the heightmap (tried on area C5, approved).** Matt: "lets try it. i would like the terraced land to look realistic." It is tried on the olive hill west of Capernaum first.

- The plots of D86 were blocks with straight sides, which is not how terraces look. Here each wall keeps to one height round the hill, so walls curve with the ground, crowd together where it is steep and spread out where it is gentle. Walls stop at paths, at boundary walls and where the hill flattens.
- Terraces with dry stone walls and levelled soil behind them are well attested in the hills of Israel. Many walls standing today were rebuilt later, and we found no published plan or measurements for a first-century terrace near Capernaum. Wall heights (about 1.2 m, 1.5 m at most), spacing and the slight fall of the soil are picks.
- On a 1 m grid a step takes about 1 m, not zero. The step is set back 0.4 m so that a wall 0.8 m thick covers most of it. Checked in 3D at eye level.
- About 0.9 m is the most ground cut or filled, and the two nearly balance.
- Lanes that zigzagged along plot edges on this hill are replaced by paths that take the easiest way up. Stone steps in the walls let people climb between terraces.

## The east edge, and terraces everywhere

**D90. The map runs further east, and real hillsides close it (plan approved by Matt).** Matt wants the player kept in bounds with no walls, invisible walls or messages: "i want it to appear as though the world just keeps going." On the plan: "Try and give the player as much area as possible to explore and use as much natural obstacles, meaning real unclimbable hillsides as possible", "including impassable gorges". This replaces the edge messages of Stage 7.

- **Size.** The heightmap grew from 2269 to 3781 columns, all on the east. The new land comes from the same elevation data at the same scales. The old part is resampled on its own, so its heights, roads and places did not move. The new land reaches higher, so the Z scale is now 27 (was 22) and the Z location 5838.328125 cm.
- **The rule.** Ground steeper than 35° that climbs away from the player can't be climbed. The angle is a pick. Unreal's usual walkable angle is about 45°, so the character has to be set to 35°. A steep slope that falls away doesn't count as closed, because a player can slide down it.
- **The line.** A minimum cut finds the line with the least open ground, with a small pull towards more land. 76% of its 5.0 km is real slope. It adds about 325 hectares of game land and follows the walls of four real gorges.
- **What is added, not real.** On two flat necks between gorge heads (about 730 m together) nothing in the land stops anyone. Belts of thorn thicket and basalt boulders close them. Loose basalt really does cover much of the Golan, but thicket this dense is invented. Shorter breaks get boulders. The road out of the gorge is buried by an invented rockslide.
- **Settings.** Five new ones (12 to 16): Gamla's gorges, dolmen upland, Samakh canyon, Golan grassland and Yarmuk ravines. The plants follow the [Gamla reserve leaflet](https://static-en.parks.org.il/wp-content/uploads/2019/09/gamla_eng-for-internet.pdf).
- **Water and roads.** The Yarmuk now crosses the south-east corner. "Hippos east road" runs from the city's east gate over the plateau. The [paved Roman road there](https://www.biblicalarchaeology.org/daily/ancient-cultures/ancient-israel/the-golans-roman-road/) is later than our story, so ours is a plain road, and its line is a pick. The small streams of the other gorges are marked as thicket, with no water cut.
- **Gamla.** The hill of Gamla stands inside the new land at about game (3055, 236). Built later: see D94.
- **The other edges:** see D93.
- Plots east of area E6 in the build order were divided again with new random numbers, by the same rules, so some fields differ from D86.

**D91. Every steep farm hillside is terraced (asked for by Matt).** "Go ahead and do farm terraces everywhere that away as well. It looks good." The method of D89 now runs on every group of plots of 10% slope or more and at least 900 m²: 70 hills, 56 hectares, 42 km of wall. The 10% and the 900 m² are picks. Paths are found by the build, and lanes or gates the change cut off are joined up again. Flatter plots keep the layout of D86.

**D92. Chorazin's threshing floors.** The plan has the village's floors on the ridge above it, but Stage 12 skipped them, because it took the plan's marker for floors already built. Three shared floors now stand on the level crest at game (1016, 29), (1034, 29) and (1052, 29), with a lane down to the fields. The marker moved from (1070, 60), which is inside the village outline and on a 15% slope. The floors are about 10 m from the village outline, not the 25 m of the Mishnah, because the crest is only that wide.

**D93. North, west and south keep a message for now (Matt, 2026-12-26).** "North, South, and West we will keep as a message for now until we merge with the next region." `boundary.json` has the message key and both texts of D58 again for those three edges. The east keeps none. When a region joins, its edge and message go.

**D94. Gamla (asked for by Matt).** "Let's add the town of Gamla and the roads and buildings supporting it to the map."
- **Sources:** the final report on the digs, *Gamla II: The Architecture* (IAA Reports; chapters 2 to 4 at https://publications.iaa.org.il), the *New Encyclopedia of Archaeological Excavations*, "Gamala" (https://library.biblicalarchaeology.org), and Josephus, *War* 4.1.
- **From the dig:** terraces cut into the southern slope, with houses stepped up it; streets along the slope joined by stepped alleys; the synagogue at the east end with a ritual bath beside it; the round tower on the crest; the press, square, mill and hall in the west; the quarter below the crest that was left about AD 10; the way in over the saddle from the plateau, and a possible second one along the Daliyot stream.
- **No town wall.** It was made for the revolt in AD 66, by filling gaps between houses.
- **Size.** The real town would cover about 2,200 m² at 1:8. Buildings are full size, so the town here is about 150 m long and spreads some 50 m past the saddle, where the slope is gentler. The hill keeps its real shape: only the floors and lanes are cut, by 1.7 m on average, and by up to 7 m at one spot behind the terrace houses west of the synagogue.
- **Picks:** which house stands where, the farms, the olive terraces across the stream, folds, tombs, stone tables and the line of the roads. The synagogue lies along the slope; its real long axis runs north-east to south-west. The hill track is too steep for carts.
- **Levels and doors.** A house takes its floor from the lane it stands by, so its door opens on the lane, on the ground beside it, or on its own roof, which is level with the lane above. The file says which (`way_in`). Dry stone walls hold the ground where a lane is cut in or built up.
- **The east edge moved** up to about 70 m east beside Gamla, so the player can come in by the real approach with room to spare. That stretch is flat, so a third belt of thicket and boulders, about 160 m long, closes it. 74% of the whole east edge is real slope now (it was 76%).

**D95. Arbel village (approved by Matt).** Asked "Should I plan a small village of 12 to 15 households there, and shape level ground and a path for it?", he said yes. It stands at the Wadi Hamam dig, game (141, 1352): rows on the hill's foot, with the synagogue on its own level terrace, and the larger house, folds and floor on the gentle ground across the little stream. A track comes in along the stream from the plain, and a donkey path climbs the gorge to fields A1 to A3. Positions are picks; the households are The Witness plan doc's.

**D96. Terraced rows and joined paths in both towns (asked for by Matt).** "Looks like both will need terraced buildings", "Arbel has some terrain errors under the path and Gamla has roads that aren't connected."
- **Rows.** The strips between neighbours in a row used to keep the old hillside, which stood up as spikes. Each row is now one terrace, with a wall across the front of every strip.
- **Drops.** The grid needs about a metre for a sharp step. That metre is now always covered: by a 0.9 m wall in the strip between a path and the house below it, or by the floor of a house on its downhill side. The rows below a lane moved about a metre downhill to make room for the wall.
- **Gamla's paths.** The upper lane and the tower lane are one lane. New steps join the lower lane to the main street at the east end, and the west end of the main street to the spring and the Daliyot path. Footpaths lead to the tombs, the cistern and both olive farms. R3, R4 and the tower moved about 3 to 4 m uphill, behind the joined lane.
- **Arbel village's paths.** Steps join the street to the donkey path and to the spring lane, and a footpath leads to the tombs. The houses beside the steps moved up to about a metre.
- **New check.** Stage 16 fails if a path in a town ends anywhere but on another path, on a road or at a building.
- The plateau farms, huts and folds have no footpath of their own: the ground there is open and nearly level.
- **The way in** makes a wider bend below the rim, past the first olive farm. The straighter line came out steeper than the 35% limit for tracks once the main street reached out to meet it.

**D97. Every way walked and mended (Stages 13 and 17, asked for by Matt).** "I want you to walk every road and path in the game an fix any errors you see in the road or terrain." Measured on the finished files, every half metre, the ways had these faults:
- **Field lanes** were about 18,000 to 33,000 short pieces, some side by side, lying on unlevelled ground. About 10 km leaned sideways more than 15%, 4 km had bumps over 12 cm, and walls stood in or across them in about 1,500 places. Stage 17 makes about 1,000 clean lanes of them, levels a bed under each, moves walls, trees, stones and field edges off, and opens a wall that crosses one.
- **Steep stretches.** Where the hill climbs more than 42% even after levelling, the way becomes a flight of steps, in the lanes and on the town footpaths.
- **Road corners** came from the 1 m routing grid, with turns up to 116°. Stage 13 now rounds each corner (by 2.5 to 4 m of smoothing, by kind) and evens the climb to 87% of the limit, so the finished road stays under it. `roads.json` has points up to 5 m apart and closer in bends, so a spline through them stays on the bed. `planned_line_m` keeps the line as routed.
- **Junctions.** Where two ways of different heights meet, the ground is smoothed across both until nobody leans or stumbles. A road with nothing wrong is left as it is, and the lane is fitted to it.
- **The east edge.** Lanes stop at the boulders and thorn that close the map.
- **The check** fails on any fault longer than 2 m: climb over the limit, a bump over 12 cm, or a lean over 15%. The last 2 m of a way are not checked for lean, because there it lies on the way it joins, and the inside of a sharp climbing bend may lean up to 25%. A house corner may stand up to 0.6 m into a street in the hill towns, and the rockslide on the Gorge road is meant to block it.

**D98. The hill of Hippos gets its own slopes back (asked for by Matt; replaces the sides and ramp of D71).** He marked the hill on the map: "What is this here on the map? It looks unnatural". It was a rectangle with one even slope all round and a straight ramp to the harbor.
- **The top** stays as D71 has it: 200 by 70 m at 55 m, so the city plan still fits. Its outline is no longer a clean rectangle (up to about 9 m of irregularity).
- **The sides** are the real hillside. The real summit's outline is paired with the new one, and every point round it takes its height from the real ground closer in, so spurs and gullies move outward with the wider top. The shift fades out within 140 m. The saddle on the east stays where it is, and lake cells never change.
- **The stair** no longer climbs a ramp. It leaves the harbor eastward, winds up the south-west side and enters at the west end: about 280 m, never steeper than 35%. Its line is given in `params.json`, because the router's own line zigzagged on the grid.

**D99. Holes under the wells come as a mask, and the heightmap stays as it is (now Stage 19).** The released well needs its shaft open in the land, and plotting is our job (Matt, 2026-12-25).
- **The spot** of the town well is the one in Alex's published town layout (Rev 04), moved 0.6 m so that the shaft sits in the middle of a 1 m grid square. The well turns with the town, 29 degrees.
- **The size.** The four corners of that square are marked. Drawn, the hole is about 1.7 m across: wider than the shaft (0.94 m) and hidden by the paving, which has no gaps out to 1.8 m (measured on the model). If the engine opens every square that touches a marked point, one corner could reach 2.1 m. That strip is narrower than the player.
- **The clay pit has no hole.** Its rim is only about 30 cm wide, and a hole on a 1 m grid cannot follow it: land would show in the pit or a gap would show round it. The pit is 27 cm deep, so the ground can dip under it instead. That is done when the yard's ground is levelled.
- **Not done yet: level ground.** The land rises about 0.5 m across the well's paving and more across the potter's yard. Levelling it changes the heightmap, so it waits until all of Capernaum's buildings are placed, and Alex imports the land once.
- **The other wells** (the inn, Magdala, Bethsaida, Hammath) get theirs when those places are laid out: one entry each in `params.json`.
- How Unreal takes the mask is not tested, and we found no official page on importing the Visibility layer from a file. `holes.json` therefore also gives the exact grid points to paint by hand.

**D100. Capernaum stands on level steps cut for its real buildings (Stage 18).** Matt asked for the finished buildings to be plotted and the ground fixed under them so it looks right (2026-12-26). The plan of who lives where comes from the design work and is kept in `layouts/capernaum.json`.
- **Why level.** The finished models are built on flat ground: their walls start only about 14 cm below it. The town slopes about 3 m across a normal lot, so unlevelled houses would be buried at the back and hang in the air at the front.
- **Floor heights** follow the lane at the street door, moved up to 1.2 m by doorsteps where that saves a cut deeper than 2.6 m. The deepest cut inside a lot is 4.8 m; the highest fill is 4.3 m, at the storehouse W1b, which stands on a stone base above the harbour.
- **Walls:** see D101.
- **Main street added.** The plan's lanes end on a street from the Chorazin road down to the Shore road that no file held. It is now drawn, 4 m wide.
- **Small moves:** the harbour (P1) 5 m toward the lake, so that its front stands in water; the lepers' camp (P7) 5 m, off the Shore road; the boatyard (P9) 1.5 m toward the lake, with its path coming in from the side.
- **The clay pit** in the potter's yard: the ground dips 45 cm under it (see D99).
- **The Centurion's lane** ends at the south door of the house (Matt chose the south side).
- Wall heights, step sizes and floor heights are our choices, not from a dig. Not tested in Unreal.

**D101. The buildings hold the hill themselves (Stage 18).** Matt, 2026-12-27: retaining walls on the front side only; at the back and sides the building's own wall is the retaining wall, with no separate wall and no space between.
- **Earth mesh.** The grid has one point per metre, so the land cannot rise right at a wall. The last 1 to 3 metres are a mesh, `output/towns/capernaum_earth.glb`: one strip of earth per building, from the wall face to the land behind.
- **How high.** At most 1.45 m up a house wall, 1.1 m on the other buildings and 2.4 m on the closed lower walls of the terraced homes. It stays at least 35 cm below every window and off every door. Where the hill is higher, it slopes up from there.
- **Stone walls** stay on the downhill side, at side drops of more than 1 m, and along lanes that need one.
- **Five terraced homes** (W4, U4, W5, U2, U5) stand on two levels 2.994 m apart. The street-level models have solid stone side walls along the whole depth of the house, from the lower floor to the upper one, so no wall of ours stands there. A check makes sure the ground never drops below them.
- **Left alone:** the shelter over the well (P2), the camp (P7) and the threshing floor (F1) have no walls that could hold earth.
- The heights are our choices. Not tested in Unreal.

**D102. Every building that is not a home gets its place and its ground (Stage 20).** Matt, 2026-12-27: place them all over the map, Capernaum first, fix the ground, and fix or draw the paths. The positions come from the design work; this stage fits the land to them. 459 things in ten lists, in `layouts/placed/`.
- **Moving aside.** What stood on a street, a house or in the water moved by up to 5 m (up to 14 m in the country). Rows of shops move as one.
- **The two smugglers' coves** lay across the Shore road and the East shore road. They moved along the shore, to (549, 1556) and (1925, 1655), the nearest stretches with room between road and water.
- **Caves keep their hill.** Where the hill is at least about 60% as high as the model's rock, only the ground in front is levelled. The land above stays, and opens only where the rock itself should show. Where the hill is lower (Philip's tomb, two tombs each at Chorazin and Magdala), earth is banked up against the rock.
- **Ground:** as in D101: level under the building, earth against its back and sides, stone walls on the downhill side. A bank follows the slope of the hill it is cut into.
- **Hill towns.** The public buildings of Gamla and Arbel village replace the plain stand-ins on the terraces made in Stage 16. Their terraces meet at steps of up to 8 m, closer than a 1 m grid can follow. Where the land would come up through a floor, it opens and a patch closes the edge. The street beside Arbel's synagogue is laid again.
- **The climb to the palace** above Tiberias is a new road, never steeper than 24%. It takes a long loop, because the straight way is too steep for a litter.
- **Roads through gates** at Tiberias are level inside the gate. No other road changed.
- **Magdala's quay** has open water along its whole front. The old shoreline wandered in front of it, which left strips of land in the water. About 3,000 m² beside the quay changed, and `lake_mask.png` and `shoreline.geojson` changed with it. This is the only place where the shoreline moved.
- **Paving in front of a building** (gates, markets, the temple, the stadium) is as level as the building itself.
- **Steps** are never steeper than 48°. A path to a high door climbs all along instead of in one leap, and five tombs, baths and presses in the hill towns stand 1 to 4 m lower so that people can reach them. Gamla's synagogue has its own flight of steps down from the upper lane.
- **Field works** that a building covers are gone, and lanes that ran through one end there or go round it.
- Sizes of steps and walls are our choices. Not tested in Unreal.

**D103. The homes outside Capernaum get their ground (Stage 21).** 164 homes in six lists: Magdala (47), Tiberias (33), Hippos (30), Chorazin (21), Bethsaida with the landing (25) and the farms (8). Matt, 2027-01-01, said yes to plotting them. Which family lives where comes from the design work; this stage fits the land to the homes, by the rules of D101 and D102.
- **Codes** start with `home_`, because other buildings in the same town use the same letters and numbers.
- **Moving aside.** 28 homes stand up to 4 m from their planned spot, to clear a street, a neighbour or steep ground. None is within 3.5 m of the water.
- **Two changes at Tiberias.** Theudas's home (G2) is the mirrored corner house instead of the hillside house: that model is entered from its upper side, and beside the lake its floor would have been under the water. The next home, D1, turns to face Dyers lane.
- **Two lanes.** "Dyers court" is not needed any more. The Ridge lane at Hippos goes round the potter's yard instead of through it.
- **Terraced homes** stand on two levels, as in D101.
- **Ways in.** A farm home opens on its field lane. Earlier walls, along a street or round a field, now open where a new door needs the way (10 places).
- Where a home has its own wall in front and the street already had one, two walls stand side by side, for example on Hill street at Tiberias.
- Wall heights, steps and floor heights are our choices. Not tested in Unreal.

**D104. The finished Greek homes and large town houses replace their stand-ins (2027-01-02).** 25 homes: 16 at Hippos, 7 at Tiberias, 2 at Magdala. They went into the lists of Stage 21, which was run again from the start.
- **Outlines, windows and doors** come from the models' own files. Their whole front stays free of earth.
- **Earth still rests on blank parts of the back and side walls,** by the rule of D101 (the house's own wall holds the hill). It stays at least 35 cm under every window.
- **Moved to fit:** at Hippos A1 by 2.7 m, A2 by 3 m and A3 by 1.5 m; at Tiberias H8 by 1 m and C7 by 1.5 m. The other 20 stand where they were planned.
- **Hegesias's home (A2, Hippos)** has 1.5 m of level ground along its sides and back, because the hill is cut up to 7 m high beside its windows.
- **Extra doors.** Shop, store and work doors, and shop counters, now get steps to the street too, where the street is higher or lower than the floor.
- **Ritual bath.** Shealtiel's house (N3, Magdala) has an opening in the land under it.
- Not tested in Unreal.
