# Unreal import files: lake region

Built by `python build_terrain.py --stage 5` (landscape, lake), `--stage 7` (boundary, cliff mask, far terrain), `--stage 8` (roads), `--stage 9` (farmland), `--stage 10` (settings, wild ground), `--stage 11` (soft blends) and `--stage 12` (plots). Don't edit these files by hand: re-run the stage.

## Files

| File | What it is |
| --- | --- |
| `heightmap.png` | Landscape heightmap. 16-bit grayscale PNG, 3781 × 3151. Row 0 is the north edge |
| `heightmap.r16` | The same heights as raw 16-bit little-endian, for importers that want `.r16` |
| `lake_mask.png` | 8-bit, same size. White (255) = water, black = land. Use as a weight-map or mask for the lake area |
| `shoreline.geojson` | The lake's shoreline as one closed line, in game metres (×100 for Unreal cm). Use it for the Water Body Lake spline. Water surface at Z = 0 |
| `locations.json` | Every named place in game metres and Unreal cm (X, Y and ground Z) |
| `import_settings.json` | The values below, in machine-readable form |
| `boundary.json` | The outline of the playable land, split into four edges |
| `playable_mask.png` | 8-bit, same size as the heightmap. White = the player can get there |
| `edge/obstacles.csv` | Every boulder and thorn bush that closes a gap in the east edge: a Data Table with position, radius, height and turn |
| `edge/gaps.json` | Each closed gap, and the ways out of ground that can be slid into but not walked out of |
| `towns/gamla.json`, `towns/arbel_village.json` | Every house, public building, lane and stair of the two hill towns, with corners and floor heights |
| `towns/capernaum.json` | Where every building of Capernaum stands: model, location, turn and floor height, with the lanes, doorsteps and stone walls |
| `towns/<area>_homes.json` | The homes of Magdala, Tiberias, Hippos, Chorazin, Bethsaida and the farms round them |
| `towns/*_more.json`, `towns/<area>.json` | The other buildings and small things, area by area: model, location, turn, with their paths and walls |
| `cliff_mask_arbel.png` | 8-bit, same size as the heightmap. White = Arbel's cliff face, where rock cliff meshes go |
| `far_terrain.png` / `.r16` | Low-detail land round the map, for distant scenery only (never walkable) |
| `far_terrain_import_settings.json` | Import values for the far terrain |
| `roads.json` | Every road as Landscape Spline points up to 5 m apart, closer in the bends: game metres and Unreal cm (X, Y, road surface Z), plus each road's kind and width and the ground height under each point |
| `roads.geojson` | The same roads as lines in game metres (×100 for Unreal cm), for viewing or other tools |
| `farmland.json` | Every farm area: crop, who farms it, how strong the evidence is, and its outline in game metres and Unreal cm |
| `farmland.geojson` | The same outlines in game metres, for viewing or other tools |
| `farmland_mask.png` | 8-bit, same size as the heightmap. Each pixel is a crop number, 0 = not farmed (see Farmland below). It looks almost black in an image viewer |
| `settings_mask.png` | 8-bit, same size as the heightmap. Each pixel is a setting number, 0 = lake |
| `wild_cover_mask.png` | 8-bit, same size. What grows where nobody farms, 0 = lake or farmed |
| `settings.json` | Each setting's size, height, farmed share, wild cover and viewpoint, and the cover numbers |
| `blend/setting_*.png` | 8-bit, same size, one image per setting. How strongly that setting applies, 0 to 255. Soft version of `settings_mask.png` |
| `blend/wild_*.png` | 8-bit, same size, one image per wild cover. Soft version of `wild_cover_mask.png` |
| `plots/plots.json` | Every plot: its crop, what it holds this year, its outline, gate and row direction |
| `plots/walls.json` | Every wall, terrace, stone line and earth bank as a line of points, with its height. Gates are already left open |
| `plots/lanes.json` | The farm lanes, and the paths that join them to the roads |
| `plots/features.json` | Threshing floors, winepresses, watchtowers and stone heaps |
| `plots/trees.csv` | Every olive and fruit tree: kind, position, scale and turn |
| `plots/plots_mask.png` | 16-bit, same size as the heightmap. Each pixel is a plot's place in `plots.json`, counted from 1, 0 = none |
| `rivers.json` | The Jordan above and below the lake, and the Meshushim stream: water surface, bed, width and road crossings |
| `river_mask.png` | 8-bit, same size as the heightmap. White (255) = river water, black = everything else. The lake is in `lake_mask.png` |
| `holes.json` | Where the land is open under a well: the exact spot and turn of the building, and the size of the hole |
| `holes_mask.png` | 8-bit, same size as the heightmap. White = hole, for the landscape's Visibility layer |

## Landscape import (New Landscape → Import from File)

| Setting | Value |
| --- | --- |
| Heightmap file | `heightmap.png` |
| Section size | 63 × 63 quads |
| Sections per component | 2 x 2 |
| Number of components | 30 × 25 |
| Overall resolution | 3781 × 3151 |
| Location (cm) | X 0, Y 0, Z 5838.328125 |
| Rotation | 0, 0, 0 |
| Scale | X 100, Y 100, Z 27 |

Use these exact values. The Z location is the only one that isn't round: it puts the lake surface exactly at world Z = 0.

## How heights are stored

- world Z (cm) = Z location + (value − 32768) × 27 ÷ 128, so each step is 0.2109375 cm.
- The lake surface is value 5090, which is world Z = 0. Put the Water Body Lake at Z = 0.
- The file's heights run from -7.1667 m (deepest lake bed) to 123.9336 m, as values 1692–63844.
- These settings could hold anything from -10.737 m to 127.501 m, which leaves room to sculpt.

## The edges of the playable land

The land keeps its real shape everywhere. **East:** no message and no invisible wall. Hillsides steeper than 35° stop the player, so set the character's walkable floor angle to 35°, and Stage 15 closes the gaps between them (see `edge/`). **North, west and south** join later regions. Until then the player stops at the line and sees the message in `boundary.json`: use `first_release` in the first release and `story` once the acts are in. When a region joins, take its line and message away.

`playable_mask.png` is the same size as the heightmap: white = the player can get there. `boundary.json` holds its outline, split into the four edges.

## Arbel's cliff

The heightmap keeps Arbel's face as the real, smooth slope (steepest 64.2°). `cliff_mask_arbel.png` marks the face (4,355 m², game x 88–306, y 1363–1470): place rock cliff meshes there for the sheer rock, the ledges and the caves. It is the same size and orientation as the heightmap, so it can be imported as a landscape layer or read as a placement mask.

## Far terrain (distant scenery)

A second, separate Landscape (or a static mesh made from it), imported with these values:

| Setting | Value |
| --- | --- |
| Heightmap file | `far_terrain.png` |
| Section size | 63 × 63 quads |
| Sections per component | 1 x 1 |
| Number of components | 10 × 9 |
| Overall resolution | 631 × 568 |
| Location (cm) | X -315000, Y -296100, Z 9824.500000 |
| Rotation | 0, 0, 0 |
| Scale | X 1600, Y 1600, Z 56 |

It is 16 m between vertices and reaches about 2961–3150 m beyond each edge of the heightmap. Under the main map it sits below the main ground everywhere (sunk 30 m out of sight away from the edges), so it never shows through. Give it no collision.

## Coordinates

Vertex (col i, row j) is at world X = i * 100 cm, Y = j * 100 cm. +Y is south. Game (0, 0) is the region's NW corner (lat 32.925, lon 35.480). Places in `locations.json` use the same frame, so their `unreal_x_cm`, `unreal_y_cm` and `unreal_z_cm` values can be used as they are once the landscape is at location X 0, Y 0.

## Credit

Copernicus GLO-30 DEM, © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018, provided under COPERNICUS by the European Union and ESA.

## Roads (Landscape Splines)

`roads.json` holds one entry per road: `name`, `kind` (main, road or track), `width_m` (6, 4 or 2.5) and `points_unreal_cm`, a list of [X, Y, Z] control points along the road, up to 5 m apart and closer where it bends. Z is the road surface: the ground, smoothed along the road and cut or filled to keep within the road's steepest grade (15%, 20% or 35%), never by more than about 1.8 m. The heightmap already has every road bed and verge shaped in it, so use the points to place the road's surface only, and turn off anything that raises or lowers the terrain. `planned_line_m` is the line as first planned, before its corners were rounded: don't build from it.

## Rivers

`rivers.json` holds each river as spline points about 5 m apart, in Unreal centimetres, in the direction the water flows. Z is the water surface, `bed_z_cm` the planned river bed and `ground_z_cm` the finished ground, which is higher at the fords. The heightmap already has the channels, banks and fords cut in it, so lay the water with `width_m` and turn off anything that carves the ground. `river_mask.png` marks the water. `crossings` gives the place and depth of each ford.

## Farmland

`farmland_mask.png` lines up with the heightmap pixel for pixel. Its values are 1 wheat and barley, 2 vegetable gardens, 3 flax, 4 fruit orchards, 5 vineyards, 6 olive groves, 7 grazing. Split it into one mask per value to paint Landscape layers or to drive foliage (PCG).

`farmland.json` has one entry per area. `patches_unreal_cm` holds its outlines (`outer`, and any `holes` that are too steep to farm). The areas stop short of roads, buildings and the shore, and are divided into finished plots, walls and lanes in `plots/` (see Plots below).

## Settings and wild ground

Together `farmland_mask.png` and `wild_cover_mask.png` cover every metre of land exactly once. Wild cover values are 1 cliff and bare rock, 2 reeds and marsh, 3 streamside thicket, 4 open oak woodland, 5 thorny scrub and spring grass, 6 dry grass and low shrubs. The plants that belong to each are in the plan doc.

`settings_mask.png` gives the 16 settings, for choosing foliage, sound, light and weather. Its borders are hard lines. The soft version is in `blend/` (see Soft blends below).

Each viewpoint in `settings.json` was found on the bare terrain, without trees or buildings. Keep tall things out of its longest view.

## Soft blends

Use the images in `blend/` to paint and plant, so that no setting ends at a visible line. Use `settings_mask.png` and `wild_cover_mask.png` only where one clear answer is needed, such as which sound or weather area the player is in.

- The 16 `setting_*` weights add up to 255 everywhere on land. Use them to mix ground colour, grass, light and haze.
- The 6 `wild_*` weights add up to 255 on wild ground, and are 0 on fields and in the lake. Use them as Landscape layer weights or as foliage density.
- Fields keep the sharp edges in `farmland_mask.png`, because walls and terraces are sharp in life too.

## Plots

`plots/` holds the finished layout of the farmland, so nothing needs laying out by hand. Everything is in Unreal centimetres with the ground height as Z.

- **Walls** are centre lines, meant for a spline mesh. `height_m` is how tall to build each one. A terrace wall holds up the ground on its uphill side. The steps are cut into the heightmap. `points_unreal_cm` is the foot of the wall and `top_unreal_z_cm` its top at each point; build it 0.8 m thick, so it covers the short slope behind it. `terrace_steps` in `features.json` are stone steps to set into a wall, climbing toward `uphill_deg`.
- **Lanes** are 2 m wide centre lines, `lane` or `steps`. The ground under a lane is already level from side to side. Where `kind` is `steps` the hill is too steep for a path, so build a flight of rough stone steps along the line. Plots, walls and trees already stand back from both.
- **Trees** can be read as a data table, or by a script that places foliage. X, Y and Z are the foot of the trunk.
- **Rows**: `row_direction_deg` is the way furrows and vines run, measured from east (X) toward south (Y).
- **This year's use** is for the spring of Act 1. Fallow plots are plowed earth or weeds.

## The east edge

Nothing invisible stops the player on the east side. Slopes over 35° can't be climbed, and `edge/obstacles.csv` closes every gap between them. Sizes and positions are in Unreal centimetres. `Radius` is half the width of a boulder or bush. Rows with `Core` = 1 have to stay where they are and need solid collision; the others are loose dressing. `Gap` is the number of the gap in `edge/gaps.json`.

`ways_out` in `gaps.json` are lines from the bottom of a gorge or hollow up to ground the player can walk away from. Set rough stone steps along each one, which the player can climb.

## Hill towns

`towns/gamla.json` and `towns/arbel_village.json` say where everything stands. The heightmap already has a level floor cut for every building with `ground_is_level`, so set each house at its `floor_z_cm`. Within a metre of a downhill wall the ground drops away under the floor, so every house needs its own floor slab. A building over two or three levels has one entry in `floors` for each. The back wall of a house stands against the cut hillside, and the roof is about level with the ground behind it. Build stone steps along every line in `stairs`: the ground under them is a plain slope. `lane_walls` are dry stone walls beside the lanes and steps and along the fronts of the terraces, each with a bottom line and a top line down its middle. Build them `lane_walls_thick_m` thick: they hide the metre of slope the grid needs for every sharp step. Each floor's `foundation_bottom_z_cm` says how far down its walls must go so they meet the ground on the downhill side. `code` matches the household lists in the plan doc.

## Capernaum

`towns/capernaum.json` places all 80 buildings. Put every part of a `model` at `location_unreal_cm`, turned by `yaw_deg`; that is the model's own origin, and its Z is the floor. The heightmap is already level under each one, so shape nothing by hand. `release` names the download the model is in. Build stone steps along every line in `stairs`, from the street door to the lane. Five homes have two models: put `model_upper` at `upper_location_unreal_cm` with the same turn.

`towns/capernaum_earth.glb` is the earth that lies against the uphill walls, one mesh per building. The land has one point per metre and cannot reach a wall by itself. Import the file at the location under `earth` (metres become centimetres, X east, Y south), give it the landscape's ground material, and use the mesh itself for collision. The building's own wall holds this earth, so build no other wall there. `lane_walls` are dry stone walls that hold the ground between levels, each with a bottom line and a top line down its middle, `lane_walls_thick_m` thick. The quay, Zebedee's jetty and the boatyard stand on the shore, where the ground slopes under them as their models expect.

## Holes under the wells

`holes_mask.png` lines up with the heightmap pixel for pixel, and the heightmap itself does not change. The landscape material needs a *Landscape Visibility Mask* node wired to its Opacity Mask, or no hole shows.

1. Load the mask into the landscape's Visibility layer. We found no official page on importing that layer from a file. If your import tool does not offer it, use the Visibility tool in Sculpt mode and paint the four grid points in `grid_points`: it is one small hole per well.
2. Put every part of the building at `building_location_unreal_cm` with the yaw in `building_yaw_deg`. The shaft is then in the middle of the hole, and the paving hides the hole's edge. Do not move one without the other.

The land around the well is level. Not yet tested in Unreal.

## Buildings placed after the towns

Each file in `towns/` listed under `placed_after` in `import_settings.json` covers one part of the map. Put every part of a `model` at `location_unreal_cm`, turned by `yaw_deg`. The land is already shaped for each one, so shape nothing by hand.

- `when` says if a building only stands for part of the story.
- `type` `small` is a single thing, such as a bench or a trough. `gate` stands across a road or lane.
- `mirrored` true means the mirrored model. `leans_along_its_length_deg` is the slope of a street drain: tilt the model by it.
- `foundation_bottom_z_cm`, in the hill towns, is how far down the stone base under the walls has to reach.
- An `earth` file goes in as described under Capernaum. It also holds the patches of ground that close the edges round every opening.
- Openings for wells, pools and rooms cut in the rock are in `holes_mask.png` and, one by one, in `holes.json`. Where the hill is high enough it stays over a cave; the model's own rock shows in front.
- In Gamla and Arbel village the public buildings are now in `towns/gamla_more.json` and `towns/arbel_more.json`, with their real models. The older files keep the homes.

## Homes outside Capernaum

The `towns/*_homes.json` files have the same fields as the other lists above. `release` names the download that holds the model.

- Codes start with `home_`, because some letters and numbers are also used by other buildings in the same town.
- A home with `model_upper` has an upper floor as a second model. Put the second one at `upper_location_unreal_cm` with the same turn.
- Cut the opening in `holes_mask.png` under Shealtiel's house at Magdala (`home_N3`) for the ritual bath.
- Shop, store and work doors have their own lines in `stairs`, named after the same home.
