# TERRAIN.md: lake region heightmap for The Witness

Read this whole file before each stage. Do one stage at a time, stop at the end of it, show the checks, and wait for a go-ahead before the next stage.

## Goal

Build the terrain for the game's first-release map: the Sea of Galilee and its shores, from real elevation data, shrunk to the game's scale, exported as a heightmap that Unreal Engine 5.9's Landscape tool imports directly. Also export the lake, its shoreline and the map's locations in Unreal coordinates.

This project only makes files. It never opens, edits or writes into the Unreal project. Alex imports the results.

## Fixed decisions (don't change these without asking)

| Setting | Value | Meaning |
| --- | --- | --- |
| Horizontal scale | 1:8 | 8 m of real land = 1 m in the game |
| Vertical scale | 1:6 | 6 m of real height = 1 m in the game. Slopes come out about a third steeper than real |
| Region | lat 32.700 to 32.925 N, lon 35.480 to 35.670 E | The whole first-release map. NW corner is the origin |
| Height zero | the lake's surface | Game height 0 m = water level. Everything else is measured from it |
| Landscape grid | 1 m between vertices | Unreal Landscape X/Y scale 100 |

Put every value above, and every value you choose, in `params.json`. Write each assumption you make where this file is silent into `DECISIONS.md`, with the reason, the way the peters-house-capernaum repo does.

## Project setup

- A new folder and Git repo named `witness-terrain`.
- Python 3.11 or later in a virtual environment. Packages: numpy, scipy, rasterio, pyproj, pillow, matplotlib. Pin versions in `requirements.txt`.
- One entry point: `python build_terrain.py --stage N`. Each stage can be re-run on its own and gives the same result every time (fixed random seed).
- Folders: `data/` for downloads (not in Git), `output/` for the files Unreal imports, `renders/` for check images (in Git), `terrain/` for the code.
- `.gitignore`: `data/`, large `output/` files over 20 MB, Python caches.

## Stage 1: Get the elevation data

- Download the Copernicus GLO-30 DEM tile that covers the region: `Copernicus_DSM_COG_10_N32_00_E035_00_DEM.tif`, from the public AWS bucket at `https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N32_00_E035_00_DEM/Copernicus_DSM_COG_10_N32_00_E035_00_DEM.tif`. It's free, about 30 m resolution, and needs no account. If that address fails, stop and tell me; don't swap in another source on your own.
- Save it in `data/`. Record its file size and a checksum in `DECISIONS.md`.
- Crop it to the region plus a 1 km margin, and reproject to UTM zone 36N (EPSG:32636) so distances are in metres.
- **Checks:** a hillshade render of the cropped real terrain (`renders/stage1_real.png`) with the lake visible. Report the lowest and highest heights, and the lake surface height (the large flat area at around −210 m).

## Stage 2: Shrink to game scale

- Origin: the region's NW corner (lat 32.925, lon 35.480) in UTM. Game X = (easting − origin easting) ÷ 8. Game Y = (origin northing − northing) ÷ 8, so **+Y points south**, matching image rows and Unreal's Landscape import.
- Game height = (real height − lake surface) ÷ 6.
- Resample to a 1 m grid. Use a grid size Unreal accepts: **3781 × 3151 vertices** (X × Y), which is 30 × 25 components of 2 × 2 sections of 63 quads. That covers about 3.78 × 3.15 km. It was 2269 wide until the map was extended east to real gorges (D90). The first 2269 columns are resampled on their own, so nothing in them changed.
- Use bicubic resampling, then a light Gaussian smooth (sigma about 1.5 m) to remove the 30 m data's stepping. Don't add noise yet.
- **Checks:** `renders/stage2_game.png`, a hillshade of the game grid. Report the game's lowest and highest heights.

## Stage 3: The lake

- Make a lake mask from the flat water area of the real data at the lake's surface height. Clean it (fill holes, drop specks smaller than 50 m² in game).
- The data has no lake bed (water is one flat surface), so carve one: depth grows with distance from the shore, shallow near the shore and deepest in the middle. Use a smooth curve that reaches the real maximum of about 43 m at the deepest point, divided by 6, so about **7 m in the game**. Keep a gentle shelf about 2 m deep for the first 40 m from shore, so boats can be beached and the shore can be waded.
- Export the shoreline as a polyline in game metres (`output/shoreline.geojson`) for Unreal's water body.
- **Town ground.** Flatten ground where a town needs it (`stage3.town_ground`): the Hippos plateau, a flat top 200 by 70 m at 55 m laid along the ridge (D71). Its sides are the real hill's own slopes and gullies, moved outward to make room for the top (D98). The lake never changes.
- **Checks:** `renders/stage3_lake.png` with the mask outline, and a cross-section from Capernaum straight out into the lake (`renders/stage3_profile.png`).

## Stage 4: Locations

Convert these points to game metres and to Unreal centimetres (X = game X × 100, Y = game Y × 100, Z = ground height × 100 at that point). Write `output/locations.json`, one record per place with name, lat, lon, game x/y, ground height, and Unreal x/y/z.

| Place | Lat | Lon |
| --- | --- | --- |
| Capernaum | 32.8806 | 35.5750 |
| Tombs and olive groves | 32.8930 | 35.5720 |
| Warm springs (Tabgha) | 32.8733 | 35.5492 |
| Chorazin | 32.9114 | 35.5636 |
| Shepherds' hills | 32.9000 | 35.5350 |
| Lepers' camp | 32.89220 | 35.60306 |
| Toll post at the Jordan | 32.8950 | 35.6096 |
| Bethsaida | 32.9100 | 35.6309 |
| Reeds of the inlet | 32.8930 | 35.6360 |
| Old Malluch's wreck (lake bed) | 32.8620 | 35.5850 |
| Gennesaret plain | 32.8500 | 35.5270 |
| Flooding wadi (mouth) | 32.8633 | 35.5192 |
| Farmsteads | 32.8800 | 35.5000 |
| Magdala | 32.8250 | 35.5156 |
| Arbel cliffs and caves | 32.8197 | 35.4990 |
| Inn on the Tiberias road | 32.8000 | 35.5280 |
| Hill of the crucified | 32.7890 | 35.5330 |
| Tiberias | 32.7760 | 35.5450 |
| Hot springs (Hammat) | 32.76843 | 35.54984 |
| Hippos | 32.7787 | 35.6587 |
| Jordan outlet (south edge) | 32.7219 | 35.5700 |
| Tel Kinrot (ruin mound) | 32.8690 | 35.5400 |
| Tel Bet Yerah (ruin mound) | 32.7170 | 35.5724 |

Six places have moved from the map plan, so their names match the terrain: Flooding wadi (mouth), Jordan outlet and Tel Bet Yerah were re-sited at the Stage 4 check-in, Hot springs (Hammat) was re-sited then and moved again to the 1880 survey's position (D72), and Lepers' camp was moved off the lake, then 16 m further inland so it isn't at the waterline (D77). The Jordan outlet moved again, and the toll post moved for the first time, when the Jordan was mapped (D87). The table gives their new positions. The map plan's originals are kept in `params.json` (`map_plan_lat`, `map_plan_lon`) and in `output/locations.json`, and the reasons are in `DECISIONS.md` (D28, D29, D31, D63, D72, D77, D87).

- If a land place lands in the lake mask, or the wreck lands on land, move it to the nearest correct cell, and log the move in `DECISIONS.md`.
- **Checks:** `renders/stage4_locations.png`, the game hillshade with every place dotted and labelled. Report the straight-line game distances Capernaum to Tiberias (expect about 1.5 km), Capernaum to Magdala, and Capernaum to Hippos.

## Stage 5: Export for Unreal

- `output/heightmap.png`: 16-bit grayscale PNG, 3781 × 3151, row 0 = north edge.
- `output/heightmap.r16`: the same data as raw 16-bit little-endian.
- `output/lake_mask.png`: 8-bit, white = water.
- Choose the Landscape Z scale and Z location so the game's height range fits the 16-bit range with about 5% headroom, and so the lake surface lands at Z = 0. In Unreal, a Z scale of 100 covers 512 m (−256 to +256 m), so Z scale = range in metres ÷ 512 × 100, rounded up.
- `output/import_settings.json` and `output/README.md`: the exact Unreal import values (X/Y scale 100, Z scale, location, section size 63 quads, 2 × 2 sections per component, 30 × 25 components), and what each file is.
- **Checks:** read the PNG back and compare it to the in-memory grid (max difference under one height unit). Render `renders/stage5_check.png` from the exported file, not from memory.

## Stage 6: Look at it

- Render three perspective views from the exported heightmap with the lake filled at height 0: from Capernaum looking south down the lake, from the lake looking west at Arbel, and from Hippos looking west across the water.
- Report Arbel's cliff drop in game metres (expect roughly 60 m) and whether anything looks wrong: spikes, terraces from the 30 m data, a broken shoreline.
- Stop there. Don't tune anything further until I've seen the renders.

## Stage 7: The map's edges (only after the Stage 6 renders are approved)

The edges keep the land's real shape: **no artificial cliffs or steepening anywhere.** On the east, which never opens, the player is not stopped by a wall, an invisible wall or a message: the world should seem to keep going. North, west and south use a message until their regions join (D93).

- **The playable land.** `output/playable_mask.png` and `output/boundary.json`. On the east side the line is a minimum cut: of every line that could close off the map, the one with the least open ground, with a small pull towards more land for the player. Ground steeper than 35° that climbs away from the player counts as closed. The character's walkable floor angle in Unreal has to be 35° (D90). Stage 15 closes what is left open.
- **North, west and south** join later regions. For now the line stands 21 m inside the heightmap there. The player stops at the line and sees its message from `boundary.json`: `story` names the act in which the land beyond opens, and `first_release` is the text until then. The game never turns the player around.
- **Land past the edge.** Export a separate, low-detail heightmap of the land 2–3 km (game scale) beyond each edge, from the same data at the same scales, for distant scenery only (`output/far_terrain.png`, with its own import settings). It is never walkable.
- **Arbel's face.** A heightmap can't hold a sheer cliff: steepening it to near-vertical only stretches the grid into vertical stripes. So keep Arbel's face in the heightmap as a smooth, steep slope (no steeper than about 65°, no stripes, no terraces), and export a mask of the face (`output/cliff_mask_arbel.png`) marking where rock cliff meshes go in Unreal. The sheer rock, the ledges and the caves are built from those meshes, not from the heightmap.
- **Checks:** a render of each edge from inside the map (`renders/stage7_edges.png`), a render of Arbel's face from the valley below it (`renders/stage7_arbel.png`), and a slope map showing that no cell anywhere outside real terrain is steeper than it was in Stage 6.

## Stage 8: Roads

Lay out the first-release road network as lines for Unreal Landscape Splines. The heightmap doesn't change here (the Hippos plateau is shaped in Stage 3).

- **Follow the old roads.** Before cars, the roads round the lake were the ancient ones. Use the main roads of the 1880 Survey of Western Palestine, Sheet VI (public domain), traced from the scan into `sources/swp_roads.json` and georeferenced to this map, as a guide: a road follows the surveyed line wherever one runs its way, and finds its own way over the land where none does (the survey's Sheet VI covers the west and north-west shores; the north-east, the east shore and Chorazin are laid from the terrain alone).
- **Waypoints** in `params.json` (`stage8.roads`) say where each road must pass: town edges, gates and the places on the map.
- **Three kinds,** each with a width and a steepest grade: main (the shore road), road (between towns) and track (to farms, folds, caves and the Hippos stair).
- **Outputs:** `output/roads.geojson` (lines in game metres) and `output/roads.json` (spline points, in game metres and Unreal cm, with the road surface height and the ground height under it).
- **A road can move with its town.** A `shift` on a road in `params.json` moves one stretch of it by a fixed step and fades back onto the old line at both ends. The shore road uses it at Capernaum (D74).
- **Checks:** for every road, its length, steepest grade, the most cut or fill the road surface needs, how much of it follows a surveyed road, and its nearest water. Renders of the whole map and two close-ups (`renders/stage8_*.png`).

## Stage 9: Farmland

Mark where crops grew round the lake, as areas to plant in Unreal. The heightmap doesn't change here.

- **From sources first.** Each area in `params.json` (`stage9.areas`) gives its crop, who farms it, why it is there and how strong the evidence is: `strong` (a text or a dig names that crop at that place), `likely` (it fits the soil, slope, water and what is known of the region) or `guess`. The sources are listed in D78.
- **Then cut to the ground.** An outline loses any part that is in the lake, on a road, in a town, on a placed building, in or beside a river, or steeper than its crop allows (from 10% for watered gardens to 32% for olives on terraces). The area listed first keeps ground that two outlines share. Each area then spreads a set distance over ground that suits its crop, until it meets its neighbour.
- **No ruler-straight edges.** Outlines are bent by noise, and each area spreads further in some places than in others.
- **Areas, not single fields.** Stage 12 divides every area into finished plots.
- **Rivers.** The Jordan above and below the lake, and the Meshushim stream, are laid out here from `stage9.rivers`, because the fields have to keep clear of them (D87). Stage 13 cuts them into the land.
- **Outputs:** `output/farmland.json` (areas in game metres and Unreal cm), `output/farmland.geojson`, `output/farmland_mask.png` (one crop number per Landscape vertex) and `output/rivers.json`.
- **Checks:** size and slope of every area, no overlaps, and the plan's fixed farm places inside the right area. Renders: `renders/stage9_farmland*.png`.

## Stage 10: Settings and wild ground

Give the region a variety of settings, each with room to feel vast. The heightmap doesn't change here.

- **Settings:** 16 outlines in `params.json` (`stage10.settings`) split the land by its real character. Every metre belongs to one.
- **Wild cover:** ground nobody farms gets one of six covers: rock on steep faces, reeds on the marshy shore, thicket along streams, and otherwise the setting's own cover.
- **No obvious lines.** Settings, and whole regions when they join, bleed into each other. The masks hold hard borders only as a guide; Stage 11 makes the soft versions. See D84.
- **Viewpoints:** for each setting, the spot that sees the most ground and water, with its longest view.
- **Outputs:** `output/settings_mask.png`, `output/wild_cover_mask.png`, `output/settings.json`. Run it after Stage 9. Renders: `renders/stage10_*.png`.

## Stage 11: Soft blends

Turn Stage 10's hard masks into weight maps, so no setting ends at a visible line. The heightmap doesn't change here.

- **Settings:** borders are bent by noise and by the shape of the ground, then blurred, more on flat open land. The fade averages about 85 m wide.
- **Wild cover:** oak, scrub and dry grass are bent and blurred separately, with clumps, so plants change at a different place from the setting. Rock, reeds and thicket get a soft edge of a few metres.
- **Sharp on purpose:** fields and the shoreline.
- **Outputs:** `output/blend/setting_*.png` and `output/blend/wild_*.png`, 8-bit weights. Run it after Stage 10. Renders: `renders/stage11_*.png`.

## Stage 12: Plots

Lay out every field, so nothing in the farmland is left to be plotted in Unreal. Alex renders and skins it. The heightmap doesn't change here.

- **Plots:** every farm area is divided into plots sized for its crop. On slopes they run long along the contour, as terraces do. Each has a use for the spring of Act 1, with a little under half the grain land resting.
- **Edges:** terrace walls, stone fences, lines of cleared stones or earth banks, by crop and slope, each with a height. Every plot has a gate or a way in through its neighbour.
- **Lanes:** 2 m wide, joined to the roads.
- **Works and trees:** threshing floors, winepresses, watchtowers, stone heaps, and every olive and fruit tree.
- **Outputs:** `output/plots/`. Run it after Stage 9. Renders: `renders/stage12_*.png`.
- **Checks:** no plots overlap or stand in the lake, every tree is inside its plot, every lane reaches a road, and no lane crosses a river.

## Stage 13: Shape the land

Cut the rivers and road beds into the heightmap, so nothing is left to sculpt in Unreal. Run it after Stage 12: Stages 8 to 12 plan on the uncut land from Stage 3, and this stage sets everything they placed down on the finished ground.

- **Rivers:** a rounded bed below the water, and banks that rise to the real ground. The water never climbs, and the banks always hold it.
- **Roads:** a level bed at each road's surface height, with verges that fade back to the real ground. Corners are rounded and climbs evened out first (D97). Side roads meet main roads at the same height.
- **Fords:** the road runs down through the bank and across a raised bar in the bed, at the ford's depth.
- **Real land first.** Shaping fades out within 16 m of a river's edge and 10 m of a road's. On a cliff the verge is steep, so the face stays.
- **Outputs:** the finished `output/heightmap.png` and `.r16`, `output/river_mask.png`, and new ground heights in every file that places something.
- **Checks:** water depth along each river, no bank below the water, each road within 3 points of its steepest grade, and the shoreline unchanged. Renders: `renders/stage13_*.png`.

## Stage 14: Terraces

Turn every steep farm hillside into real stepped terraces. Run after Stage 13. To run it again, run Stages 12 and 13 first.

- **Where:** plots of 10% slope or more, joined into hills of at least 900 m². C5, west of Capernaum, was the trial hill and keeps its hand-placed paths.
- **Walls** keep to one height round the hill, about 1.2 m high, with the soil nearly level behind them. The steps are in the heightmap.
- **Paths** replace the lanes on each hill and join the lanes outside. Stone steps in the walls link the terraces. Any lane or gate the change cut off is joined up again.
- **Outputs:** the finished `output/heightmap.png` and `.r16`, and new plots, walls, lanes, works and trees in `output/plots/`. Renders: `renders/stage14_*.png`.

## Stage 15: Close the east edge

Run it after every stage that shapes the land. The land doesn't change here.

- **The exact line** is found on the finished heightmap, at 1 m, within 30 m of Stage 7's line.
- **What closes the gaps:** belts of thorn thicket and basalt boulders on the open upland, boulders in short breaks in a slope, and a rockslide on the Gorge road. Each has a core about 5 m deep that nobody fits through, and loose stones and bushes that thin out on both sides.
- **Outputs:** `output/edge/obstacles.csv` (every boulder and bush) and `output/edge/gaps.json`.
- **Checks:** the map is walked like a player, with slides down steep slopes allowed. Nothing outside the line can be reached, and every place the player can slide into has a way out. Renders: `renders/stage15_*.png`.

## Stage 16: The hill towns

Gamla and Arbel village stand on real slopes, so their ground is part of the terrain.

- **The layout** is in `params.json` (`hill_towns`): a main street along the slope, rows of houses parallel to it, lanes and stairs. Stage 3 cuts one level floor for every building and levels each lane across; everything between keeps the real slope. Stage 8 leads the roads round the houses.
- **Outputs:** `output/towns/gamla.json` and `output/towns/arbel_village.json`, with every building's corners, floor heights, how deep its walls go and which side its door can be on, plus dry stone walls where the ground steps beside a lane.
- **Checks:** floors are level, nothing overlaps, every building has a side (or roof) level with the ground for a way in, and a walker from the nearest road gets to every building. Renders: `renders/stage16_*.png`.

## Stage 17: Walk every way

Run it last. It turns the field lanes into ways a person can walk, then walks every road, lane, path and stair on the finished files.

- **Lanes:** pieces that run side by side become one line, corners are rounded, and loose ends within 6 m are carried on to the next way.
- **Ground:** a level bed 2 m wide under every lane and town footpath, with bumps taken out. Where the hill is steeper than 42% even so, the way becomes a flight of steps.
- **Clearing:** walls, trees, stones and field edges stand back from every way, and a wall that crosses one gets an opening.
- **Checks:** climb, bumps, sideways lean, water, things standing in the way, and whether everything is one network. It fails on any fault. Renders: `renders/stage17_*.png`.

## Stage 18: The ground under Capernaum

Fits the land to the town plan in `layouts/capernaum.json`: 80 buildings and the lanes between them. It works on the finished files of Stage 17, so Stages 12 to 17 have to run again before it can run a second time.

- **Floors:** one level floor per building, two for the five terraced homes, close to the lane at its street door. Steps climb to the door where that saves a deep cut. Neighbours that touch share a level.
- **Ground:** level under every building and just beyond its walls. Between buildings the hillside stays. Uphill, the earth rests against the building's own walls as a mesh; downhill, a dry stone wall holds the level ground (D101). The shoreline and the older roads keep their heights.
- **Clearing:** field plots, field walls, trees and old field lanes make way for the lots and lanes.
- **Outputs:** `output/towns/capernaum.json`, `output/towns/capernaum_earth.glb`, and new heights in every file that places things on the ground.
- **Checks:** floors level, no wall base in the air, no earth over a window or door, the lake unchanged, and every way in the region walked again as in Stage 17. Renders: `renders/stage18_*`.

## Stage 19: Holes under the wells

Opens the land under a well so its shaft shows. It reads the heightmap but never changes it, so it can run at any time after Stage 18.

- **On the grid:** a landscape opens only on its own 1 m grid. Each well is set down with its shaft in the middle of a grid square.
- **Outputs:** `output/holes.json` (spot, turn and hole for each well) and `output/holes_mask.png`.
- **Checks:** the whole shaft shows, the edge of the hole stays under the well's paving, and the hole is clear of ways and water.

## Stage 20: The other buildings

Places every building that is not a home, from the lists in `layouts/placed/`, and fits the land to them (D102). It works on the finished files of Stages 18 and 19 and runs once on them: to run it again, restore `output/` from before it first.

- **Lists:** `tools/placed_layout.py` turns the design work's lists and the building plans into `layouts/placed/*.json`. `layouts/placed/turned.json` holds what we turned or moved by hand.
- **Ground, walls, earth, openings:** as in Stages 18 and 19. Rooms cut in the rock keep the hill above them.
- **Paths:** one from every building that needs it to the nearest way, with steps where it is steep.
- **Outputs:** one file per area in `output/towns/`, some with an earth mesh, and new heights, holes, field files and trees.
- **Checks:** floors level, nothing on a road, nothing without a way in, older buildings and roads undisturbed, the lake unchanged except along the front of the quay at Magdala, and every way in the region walked again as in Stage 17. Renders: `renders/stage20_*`.

## Stage 21: The homes outside Capernaum

Places the homes of Magdala, Tiberias, Hippos, Chorazin, Bethsaida and the farms, and fits the land to them (D103). It uses the code of Stage 20 on Stage 20's finished files and runs once on them: to run it again, restore `output/` from commit 15b7f9b first, and remove the `*_homes` files.

- **Lists:** `tools/home_layout.py` turns the design work's lists and the house models into `layouts/placed/*_homes.json`.
- **Ground:** as in Stage 20. Terraced homes get two levels. Shop, store and work doors get steps of their own (D104).
- **Outputs:** `output/towns/<area>_homes.json` and `output/towns/<area>_homes_earth.glb`, and new heights, field files and trees.
- **Checks:** those of Stage 20. Renders: `renders/stage21_*`.

## World rules: joining future regions

Later regions (Samaria, Judea) will be built with copies of this spec and joined to this map into one world. So:

1. **Same scales everywhere:** 1:8 horizontal, 1:6 vertical.
2. **One shared origin:** this region's NW corner (lat 32.925, lon 35.480) in UTM 36N is the origin for the whole country. Record its exact easting and northing in `params.json` as `world_origin`. Future regions use it too, even if their coordinates come out negative.
3. **One fixed height zero:** record the lake surface height found in Stage 1 in `params.json` as `world_height_zero_m`, as a fixed number. Every future region uses that same number rather than measuring its own.
4. **Temporary edges:** mark each edge in `params.json` as `permanent` (east) or `joins_later` (north, west, south). When a region joins on, that edge's boundary and its message are removed and the land simply continues.
5. **Towns:** buildings and streets are full size; only a town's footprint shrinks.
   - Towns shrink most along the shore, where they sit close together, and less inland.
   - Houses are packed wall to wall along narrow 2–3 m lanes; only the main streets are wide.
   - Each town gets its own plan, based on its historical site.
   - Graves stay at least 50 cubits (about 25 m) from a town, per Mishnah Bava Batra 2:9.
   - Houses keep clear of the lake: at Capernaum, the nearest wall is about 4 m from the water (D74). Leave the same gap when the other shore towns are laid out.
   - Capernaum: about 300 m along the shore (480 m in reality) and 140 m inland, about 55 house compounds. Plan: https://claude.ai/artifact/RLx7LWJLZeaVWY29EyEfw9
     Its outline traces the real shoreline on its south side and keeps the tombs at least 25 m away (game metres, x east, y south): `[[1004,653],[983,626],[974,587],[980,546],[1004,512],[1037,483],[1076,463],[1114,433],[1152,412],[1194,423],[1228,453],[1254,498],[1254,506],[1252,508],[1249,511],[1245,512],[1244,512],[1242,514],[1241,515],[1237,516],[1230,522],[1226,523],[1222,526],[1221,528],[1220,532],[1217,536],[1216,540],[1214,542],[1213,544],[1212,547],[1212,548],[1208,549],[1206,550],[1204,552],[1200,553],[1196,556],[1189,557],[1188,557],[1186,559],[1184,561],[1182,563],[1180,565],[1179,566],[1176,569],[1175,573],[1167,582],[1166,582],[1162,583],[1160,585],[1158,587],[1155,590],[1151,591],[1150,591],[1148,593],[1144,594],[1136,601],[1134,602],[1103,602],[1102,602],[1098,605],[1091,606],[1090,606],[1088,608],[1087,608],[1076,608],[1075,608],[1073,606],[1072,606],[1062,606],[1060,604],[1058,602],[1057,602],[1053,605],[1046,606],[1045,606],[1043,608],[1037,614],[1036,622],[1033,626],[1032,630],[1030,633],[1030,634],[1029,644],[1026,648],[1025,652],[1018,660],[1017,667],[1017,668],[1015,670],[1013,672],[1011,674],[1009,676],[1007,676]]`. Checked against the terrain in `DECISIONS.md` (D64).

If Stage 1 or 2 already computed the origin and height zero, don't redo any terrain: just write the two values into `params.json` and note it in `DECISIONS.md`.

## Rules for every stage

- Never write into the Unreal project or any repo but this one.
- Never invent elevation data. Real data first; only the lake bed, the river channels, the beds of roads and lanes, terraces, and the ground of Hippos and the two hill towns are shaped.
- We do all plotting and land modeling. Alex renders and skins it. Nothing is left to lay out or sculpt in Unreal.
- Keep code plain and commented. No hidden manual steps: everything comes from `build_terrain.py`.
- Commit at the end of each stage with a short message saying what it did.
- If a check fails or looks wrong, stop and say so rather than working around it.

## Sources

- Road alignments: Survey of Western Palestine, Sheet VI (Palestine Exploration Fund, C. R. Conder and H. H. Kitchener, 1880). Public domain; scan from Wikimedia Commons. No credit is required.

- Copernicus GLO-30 DEM, © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018, provided under COPERNICUS by the European Union and ESA. Free to use; credit it in the game's credits.
- Map plan: the Lake region map plan (in the game's design doc) gives the same locations and the 1:8 scale.
