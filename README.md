# witness-terrain

Terrain for The Witness's lake region (the Sea of Galilee and its shores), built from real elevation data at the game's scale and exported for Unreal Engine 5.9's Landscape tool. The full spec is in [TERRAIN.md](TERRAIN.md). Assumptions are in [DECISIONS.md](DECISIONS.md), and every value used is in [params.json](params.json).

This project only makes files. It never touches the Unreal project.

## Setup

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

## Run

```powershell
.\.venv\Scripts\python build_terrain.py --stage 1
```

Each stage can be re-run on its own and gives the same result every time.

| Folder | What it holds | In Git |
| --- | --- | --- |
| `data/` | Downloaded DEM and intermediate rasters | No |
| `output/` | Files Unreal imports | Yes, unless over 20 MB |
| `renders/` | Check images and per-stage reports | Yes |
| `terrain/` | Build code | Yes |

## Credit

Copernicus GLO-30 DEM, © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018, provided under COPERNICUS by the European Union and ESA.
