"""flopy-rs against FloPy on a DISV model: python benches/compare.py MODEL.disv

Best of three for flopy-rs, one run for FloPy. RAYON_NUM_THREADS sets the threads.
"""
import sys
import time
import warnings

import flopy
import numpy as np
import shapely

import flopyrs

warnings.filterwarnings("ignore")


def timed(label, run, times=1):
    best = np.inf
    for _ in range(times):
        start = time.perf_counter()
        out = run()
        best = min(best, time.perf_counter() - start)
    print(f"{label:34s} {best:9.4f} s", flush=True)
    return out


vertices, centers, offsets, iverts = timed("flopyrs  read DISV geometry", lambda: flopyrs.read_disv(sys.argv[1]), 3)
index = timed("flopyrs  index", lambda: flopyrs.GridIndex(vertices, offsets, iverts), 3)
low, high = vertices.min(0), vertices.max(0)
mid, tall = (low + high) / 2, high[1] - low[1]
angle = np.linspace(0, 2 * np.pi, 400, endpoint=False)
radius = np.random.default_rng(0).uniform(0.2, 0.45, 400) * tall
shapes = {
    "circle": shapely.Point(*mid).buffer(0.3 * tall, quad_segs=64),
    "400-point star": shapely.Polygon(np.c_[radius * np.cos(angle), radius * np.sin(angle)] + mid),
}
xy = np.random.default_rng(1).uniform(low, high, (100_000, 2))
ours = {name: timed(f"flopyrs  {name}", lambda: index.intersect_polygon(s), 3) for name, s in shapes.items()}
at = timed("flopyrs  locate 100 000 points", lambda: index.locate(xy), 3)
if "--ours" in sys.argv:
    raise SystemExit

n = len(centers)
grid = flopy.discretization.VertexGrid(
    nlay=1, top=np.ones(n), botm=np.zeros((1, n)), vertices=[[i, *v] for i, v in enumerate(vertices)],
    cell2d=[[i, *c, b - a, *iverts[a:b]] for i, (c, a, b) in enumerate(zip(centers, offsets, offsets[1:]))],
)
ix = timed("FloPy    index", lambda: flopy.utils.GridIntersect(grid))
for name, shape in shapes.items():
    theirs = timed(f"FloPy    {name}", lambda: ix.intersect(shape, geo_dataframe=False))
    cells, areas = ours[name]
    kept = np.isin(theirs.cellid, cells)
    print(f"  cells {len(cells)} vs {len(theirs)}; only flopyrs {len(np.setdiff1d(cells, theirs.cellid))}; "
          f"largest area FloPy keeps alone {theirs.areas[~kept].max(initial=0):.2e}; "
          f"largest area difference {np.abs(areas - theirs.areas[kept]).max():.2e}")
found = timed("FloPy    locate 100 000 points", lambda: ix.strtree.query(shapely.points(xy), predicate="intersects"))
lowest = np.full(len(xy), n)
np.minimum.at(lowest, *found)
print("  points equal:", np.array_equal(np.where(lowest == n, -1, lowest), at))
