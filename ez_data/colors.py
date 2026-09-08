import numpy as np
import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap
from typing import List, Tuple

def _register_cmap(
    name: str,
    colors: List[Tuple[float, float, float]],
    N: int = 512,
) -> Tuple[LinearSegmentedColormap, LinearSegmentedColormap]:
    cmap = LinearSegmentedColormap.from_list(name, colors, N=N)
    cmap_r = cmap.reversed(name=f'{name}_r')
    mpl.colormaps.register(cmap=cmap)
    mpl.colormaps.register(cmap=cmap_r)
    return cmap, cmap_r

# Reconstructed from Yoo PhD thesis (EECS 2021) pages 36
# Tunneling current colormap: black → navy → teal → cyan → yellow → red
_yoo_rainbow, _yoo_rainbow_r = _register_cmap(
    'yoo_rainbow',
    [
        (0.027, 0.043, 0.055),   # near-black (low)
        (0.055, 0.059, 0.180),   # dark navy
        (0.035, 0.196, 0.384),   # dark blue
        (0.035, 0.361, 0.494),   # steel blue
        (0.090, 0.533, 0.608),   # dark teal
        (0.200, 0.667, 0.690),   # teal
        (0.408, 0.800, 0.753),   # cyan-teal
        (0.584, 0.847, 0.878),  # light cyan
        (0.733, 0.894, 0.918),   # pale cyan
        (0.804, 0.910, 0.843),   # mint
        (0.859, 0.922, 0.737),   # yellow-green
        (0.902, 0.937, 0.612),   # light yellow
        (1.000, 0.871, 0.522),   # yellow-orange
        (0.996, 0.733, 0.529),   # peach-orange
        (0.969, 0.612, 0.541),   # salmon
        (0.941, 0.376, 0.376),   # light red
        (0.925, 0.145, 0.157),   # bright red
        (0.835, 0.122, 0.118),   # red
        (0.616, 0.090, 0.086),   # dark red (high)
    ],
    512,
)

# Pixel-sampled from Zhou et al. 2021 (arXiv:2106.07640) Fig. S3
# Structure: yellow → orange → red → black (mid) → navy → blue → cyan
_young_cap, _young_cap_r = _register_cmap(
    'young_cap',
    [(r/255, g/255, b/255) for r, g, b in [
        (245, 222,  32),   # yellow (low)
        (255, 171,   2),   # amber
        (252, 106,   0),   # orange
        (247,  50,   0),   # orange-red
        (236,   3,   0),   # red
        (179,   3,   5),   # dark red
        (120,   5,   0),   # very dark red
        ( 69,   4,   2),   # near-black red
        (  0,   2,  35),   # near-black (midpoint)
        (  1,   0,  94),   # dark navy
        (  0,   2, 143),   # navy
        (  0,   1, 200),   # dark blue
        (  1,  10, 237),   # blue
        (  3,  62, 252),   # bright blue
        (  6, 133, 248),   # medium blue
        (  0, 191, 255),   # cyan-blue (high)
    ]],
    512,
)