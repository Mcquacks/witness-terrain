# witness-terrain

Terrain for The Witness's lake region (the Sea of Galilee and its shores), built from real elevation data at the game's scale and exported for Unreal Engine 5.9's Landscape tool. The full spec is in [TERRAIN.md](TERRAIN.md). Assumptions are in [DECISIONS.md](DECISIONS.md), and every value used is in [params.json](params.json). Capernaum's town plan: [Capernaum plan](https://claude.ai/artifact/RLx7LWJLZeaVWY29EyEfw9).

This project only makes files. It never touches the Unreal project. The files to import, and how to import them, are in [output/](output/) and [output/README.md](output/README.md).

## Scale

| Setting | Value |
| --- | --- |
| Region | lat 32.700–32.925 N, lon 35.480–35.670 E. The NW corner is the origin, in UTM zone 36N |
| Horizontal scale | 1:8 (8 m of real land = 1 game m) |
| Vertical scale | 1:6 (6 m of real height = 1 game m) |
| Height zero | the lake surface, −214.5 m real |
| Landscape | 3781 × 3151 vertices, 1 m apart (Unreal X/Y scale 100) |

## Setup

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

## Build

Run the stages in order. Each one reads `params.json`, can be re-run on its own, and gives the same result every time.

```powershell
.\.venv\Scripts\python build_terrain.py --stage 1
```

| Stage | What it does | Main results |
| --- | --- | --- |
| 1 | Downloads the Copernicus GLO-30 elevation tile, then crops and reprojects it to UTM 36N at 30 m | `data/dem_utm36n_crop.tif`, `renders/stage1_real.png` |
| 2 | Shrinks it to game scale on the 1 m Landscape grid | `data/game_height.npy`, `renders/stage2_game.png` |
| 3 | Finds the lake, cleans its outline and carves a lake bed | `data/game_height_lake.npy`, `output/shoreline.geojson` |
| 4 | Converts the map's 23 places to game metres and Unreal centimetres | `output/locations.json`, `renders/stage4_locations.png` |
| 5 | Exports the 16-bit heightmap, the lake mask and the Unreal import settings | `output/heightmap.png` / `.r16`, `output/lake_mask.png`, `output/import_settings.json` |
| 6 | Renders views from the exported heightmap and checks for artefacts | `renders/stage6_*.png` |
| 7 | Finds the playable land, and exports it with Arbel's cliff mask and the far terrain. The land itself is left as it is | `output/boundary.json`, `output/playable_mask.png`, `output/cliff_mask_arbel.png`, `output/far_terrain.png` |
| 8 | Lays out the roads as Landscape Spline points | `output/roads.json`, `renders/stage8_*.png` |
| 9 | Marks the farmland, by crop, and lays out the Jordan | `output/farmland.json`, `output/rivers.json`, `output/farmland_mask.png`, `renders/stage9_*.png` |
| 10 | Splits the land into settings, fills in wild ground and finds viewpoints | `output/settings_mask.png`, `output/wild_cover_mask.png`, `renders/stage10_*.png` |
| 11 | Softens the borders between settings | `output/blend/`, `renders/stage11_*.png` |
| 12 | Divides the farmland into plots with walls, gates, lanes, works and trees | `output/plots/`, `renders/stage12_*.png` |
| 13 | Cuts the rivers and road beds into the land | `output/heightmap.png`, `output/river_mask.png`, `renders/stage13_*.png` |
| 14 | Terraces every steep farm hillside. Run Stages 12 and 13 again before running it a second time | `output/heightmap.png`, `output/plots/`, `renders/stage14_*.png` |
| 15 | Closes the gaps in the east edge and tests that nobody can walk out | `output/edge/`, `renders/stage15_*.png` |
| 16 | Builds Gamla and Arbel village on the shaped ground | `output/towns/`, `renders/stage16_*.png` |
| 17 | Walks every road, lane and path and mends them. Run Stages 12 to 16 again before running it a second time | `output/heightmap.png`, `output/plots/`, `renders/stage17_*.png` |
| 18 | The ground under Capernaum: a level floor for each of its 80 buildings, lanes, doorsteps and stone walls. Run Stages 12 to 17 again before running it a second time | `output/heightmap.png`, `output/towns/capernaum.json`, `output/towns/capernaum_earth.glb`, `renders/stage18_*` |
| 19 | Holes in the land under the wells. Leaves the heightmap alone | `output/holes.json`, `output/holes_mask.png` |
| 20 | The ground, paths and holes for every building that is not a home. Restore `output/` from before it first if you run it again | `output/heightmap.png`, `output/towns/`, `renders/stage20_*` |
| 21 | The ground and lanes for the homes outside Capernaum. Restore `output/` from before it first if you run it again | `output/heightmap.png`, `output/towns/*_homes.json`, `renders/stage21_*` |

The first time it runs, Stage 1 downloads its elevation tile (44 MB) into `data/`, and Stage 7 downloads three neighbouring tiles (106 MB) for the far terrain. Both are checked against the size and checksum in `params.json` on every run.

## Folders

| Folder | What it holds | In Git |
| --- | --- | --- |
| `data/` | Downloaded elevation tiles and in-between rasters | No: the build recreates them |
| `layouts/` | Town plans that stages read: which finished building stands where | Yes |
| `output/` | The files Unreal imports, and their instructions | Yes |
| `renders/` | Check images and a JSON report for each stage | Yes |
| `terrain/` | Build code, one module per stage | Yes |

## Status

Stages 1–7 are done and approved, and the Stage 8 roads are merged. Stages 9 (farmland) and 10 (settings) are approved. Stages 11 (soft blends), 12 (plots) and 13 (shaped land) and the course of the Jordan are approved. Stages 14 (terraces) and 15 (east edge) are approved and merged. Stage 16 (the hill towns, Gamla and Arbel village) is merged. Stage 17 walks every road, lane and path and mends them, which Matt asked for. Stage 18 levels the ground under Capernaum and Stage 19 opens the land under its well; both are approved and merged. Stage 20 places every other building on the map, and is approved and merged. Stage 21 does the same for the homes outside Capernaum, and is waiting for approval. Later regions (Samaria, Judea) will join this map using the same scales, origin and height zero. See "World rules" in [TERRAIN.md](TERRAIN.md).

## Credit

Copernicus GLO-30 DEM, © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018, provided under COPERNICUS by the European Union and ESA.
