# Unreal import files: lake region

Built by `python build_terrain.py --stage 5`. Don't edit these files by hand: re-run the stage.

## Files

| File | What it is |
| --- | --- |
| `heightmap.png` | Landscape heightmap. 16-bit grayscale PNG, 2269 × 3151. Row 0 is the north edge |
| `heightmap.r16` | The same heights as raw 16-bit little-endian, for importers that want `.r16` |
| `lake_mask.png` | 8-bit, same size. White (255) = water, black = land. Use as a weight-map or mask for the lake area |
| `shoreline.geojson` | The lake's shoreline as one closed line, in game metres (×100 for Unreal cm). Use it for the Water Body Lake spline. Water surface at Z = 0 |
| `locations.json` | Every named place in game metres and Unreal cm (X, Y and ground Z) |
| `import_settings.json` | The values below, in machine-readable form |

## Landscape import (New Landscape → Import from File)

| Setting | Value |
| --- | --- |
| Heightmap file | `heightmap.png` |
| Section size | 63 × 63 quads |
| Sections per component | 2 x 2 |
| Number of components | 18 × 25 |
| Overall resolution | 2269 × 3151 |
| Location (cm) | X 0, Y 0, Z 4517.734375 |
| Rotation | 0, 0, 0 |
| Scale | X 100, Y 100, Z 22 |

Use these exact values. The Z location is the only one that isn't round: it puts the lake surface exactly at world Z = 0.

## How heights are stored

- world Z (cm) = Z location + (value − 32768) × 22 ÷ 128, so each step is 0.171875 cm.
- The lake surface is value 6483, which is world Z = 0. Put the Water Body Lake at Z = 0.
- The file's heights run from -7.1667 m (deepest lake bed) to 97.5197 m, as values 2313–63222.
- These settings could hold anything from -11.143 m to 101.496 m, which leaves room to sculpt.

## Coordinates

Vertex (col i, row j) is at world X = i * 100 cm, Y = j * 100 cm. +Y is south. Game (0, 0) is the region's NW corner (lat 32.925, lon 35.480). Places in `locations.json` use the same frame, so their `unreal_x_cm`, `unreal_y_cm` and `unreal_z_cm` values can be used as they are once the landscape is at location X 0, Y 0.

## Credit

Copernicus GLO-30 DEM, © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018, provided under COPERNICUS by the European Union and ESA.
