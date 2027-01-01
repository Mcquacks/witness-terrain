"""Stage 21: the ground and the lanes for the homes outside Capernaum.

The same work as Stage 20, on its finished files, for the homes of Magdala,
Tiberias, Hippos, Chorazin, Bethsaida and the farms round them. The lists are
layouts/placed/*_homes.json, made by tools/home_layout.py. What already stands
keeps its ground. Terraced homes get two levels, as in Stage 18.

Outputs: changes what Stage 20 changes; writes towns/<area>_homes.json and
towns/<area>_homes_earth.glb.
Checks: renders/stage21_report.json and renders/stage21_<area>_homes.png.
"""

from . import stage20


def run():
    stage20.run(21)
