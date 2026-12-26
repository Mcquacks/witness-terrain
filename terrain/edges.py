"""Where the player can go: the east side ends at real slopes (D90).

Finds the edge of the playable land on the east. Every way out costs its
width in metres, except where the ground beyond climbs too steeply to walk,
which costs almost nothing. A minimum cut then gives the line with the least
open ground in it, and `reward` per square metre tips it toward the larger
area. Stage 7 runs this and Stage 15 closes the open stretches.

A slope only counts where it is more than a couple of metres across, and only
where it climbs away from the player: a slope that falls away can be slid down.
"""

import maxflow
import numpy as np
from PIL import Image
from scipy import ndimage

from .common import OUTPUT


def too_steep(h, limit_deg):
    """Ground the player can't walk up, leaving out strips under 3 m across."""
    gy, gx = np.gradient(h)
    return ndimage.binary_opening(np.degrees(np.arctan(np.hypot(gx, gy))) >= limit_deg, np.ones((3, 3)))


def find_playable(h, cfg, inset):
    """True where the player can go."""
    k, x0 = cfg["cell_m"], cfg["search_from_x_m"]
    ny, nx = h.shape[0] // k, (h.shape[1] - x0) // k

    def blocks(a):
        return a[:ny * k, x0:x0 + nx * k].reshape(ny, k, nx, k).mean((1, 3))

    ground = blocks(h)
    steep = blocks(too_steep(h, cfg["steepest_walk_deg"]).astype(np.float32)) > 0.6
    graph = maxflow.Graph[float](ny * nx, ny * nx * 8)
    ids = graph.add_grid_nodes((ny, nx))
    for dy, dx, w in ((0, 1, 1), (1, 0, 1), (1, 1, 0.7), (1, -1, 0.7)):
        a = (slice(0, ny - dy), slice(max(0, -dx), nx - max(0, dx)))
        b = (slice(dy, ny), slice(max(0, dx), nx + min(0, dx)))
        wall, up = steep[a] | steep[b], ground[b] > ground[a]
        w = w * k / 1.7
        graph.add_edges(ids[a].ravel(), ids[b].ravel(), np.where(wall & up, cfg["slope_cost"], 1).ravel() * w,
                        np.where(wall & ~up, cfg["slope_cost"], 1).ravel() * w)
    inside = np.full((ny, nx), cfg["reward"] * k * k)
    outside = np.zeros((ny, nx))
    inside[:, :(cfg["always_in_to_x_m"] - x0) // k] = 1e6
    reach = cfg.get("always_in_reach_m", 0) // k
    for x, y in cfg.get("always_in", []):
        r, c = y // k, (x - x0) // k
        inside[r - reach:r + reach + 1, c - reach:c + reach + 1] = 1e6
    inside[:, -(inset // k):], outside[:, -(inset // k):] = 0, 1e6
    graph.add_grid_tedges(ids, inside, outside)
    graph.maxflow()
    part = ~graph.get_grid_segments(ids)
    out = np.ones(h.shape, bool)
    big = np.repeat(np.repeat(part, k, 0), k, 1)
    big = np.pad(big, ((0, h.shape[0] - big.shape[0]), (0, h.shape[1] - x0 - big.shape[1])), mode="edge")
    out[:, x0:] = ndimage.gaussian_filter(big.astype(np.float32), 1.5) > 0.5
    labels, _ = ndimage.label(out)
    out = ndimage.binary_fill_holes(labels == labels[h.shape[0] // 2, 5])
    out[:inset] = out[-inset:] = out[:, :inset] = out[:, -inset:] = False
    return out


def load_playable():
    return np.asarray(Image.open(OUTPUT / "playable_mask.png")) > 127
