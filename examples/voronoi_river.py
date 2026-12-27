"""A river, a lake and wells on a Voronoi grid of about a million cells.

    python examples/voronoi_river.py                 # about a million cells
    python examples/voronoi_river.py --finest 20     # larger cells, so fewer of them
    python examples/voronoi_river.py --flopy         # time FloPy on the same problem too
    python examples/voronoi_river.py --plot out.png  # draw it (needs matplotlib)

Needs scipy and shapely. The basin is made up; the grid is the kind MODFLOW 6
takes as DISV, with small cells along the river, the shore and the wells.
"""
import argparse
import time

import numpy as np
import shapely
from scipy.spatial import Voronoi, cKDTree

import flopyrs

SIZE = np.array([12_000.0, 7_500.0])
WELLS = np.array([(2300, 5900), (3650, 1500), (6500, 6100), (8300, 1750), (10350, 5650)], dtype=float)


def timed(label, run):
    start = time.perf_counter()
    out = run()
    print(f"{label:28s} {time.perf_counter() - start:9.4f} s", flush=True)
    return out


def meander(start, end, bends, swing, seed):
    """A river course from start to end: its direction swings like a sine along its length."""
    rng = np.random.default_rng(seed)
    s = np.linspace(0, 1, 1500)
    phase = 2 * np.pi * bends * (s + 0.035 * np.sin(2 * np.pi * (1.7 * s + rng.random())))
    angle = swing * (0.75 + 0.25 * np.sin(2 * np.pi * (2.3 * s + rng.random()))) * np.sin(phase)
    path = np.r_[0, np.exp(1j * angle)[:-1].cumsum()]
    a, b = complex(*start), complex(*end)
    path = a + path * (b - a) / path[-1]
    return np.c_[path.real, path.imag]


def basin():
    """``(river, lake)``: a main stem with two tributaries, and a lake."""
    stem = meander((0, 3000), (12_000, 4300), 9, 1.25, 3)
    north = meander((3900, 7500), stem[640], 5, 1.0, 5)
    south = meander((8900, 0), stem[1130], 4, 1.0, 8)
    a = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    r = 1 + 0.16 * np.sin(2 * a + 0.6) + 0.10 * np.sin(3 * a + 2) + 0.05 * np.sin(7 * a) + 0.025 * np.sin(13 * a + 1)
    lake = np.c_[950 * r * np.cos(a), 560 * r * np.sin(a)] + [6000, 1500]
    return shapely.MultiLineString([stem, north, south]), shapely.Polygon(lake)


def voronoi(points):
    """The Voronoi cells of points in the basin's rectangle: (vertices, offsets, iverts)."""
    # Mirrored across each side, the points nearby make that side a cell edge.
    mirrored = [points]
    for axis in (0, 1):
        for side in (0.0, SIZE[axis]):
            near = points[np.abs(points[:, axis] - side) < 500]
            near[:, axis] = 2 * side - near[:, axis]
            mirrored.append(near)
    v = Voronoi(np.concatenate(mirrored))
    rings = [v.regions[r] for r in v.point_region[: len(points)]]
    return v.vertices, np.cumsum([0] + [len(r) for r in rings]), np.concatenate(rings)


def measure(vertices, offsets, iverts):
    """``(centroids, areas)`` of the cells."""
    first = offsets[:-1]
    following = np.arange(1, len(iverts) + 1)
    following[offsets[1:] - 1] = first
    origin = np.repeat(vertices[iverts[first]], np.diff(offsets), axis=0)
    a, b = vertices[iverts] - origin, vertices[iverts[following]] - origin
    cross = a[:, 0] * b[:, 1] - b[:, 0] * a[:, 1]
    doubled = np.add.reduceat(cross, first)
    moment = np.add.reduceat((a + b) * cross[:, None], first)
    return origin[first] + moment / (3 * doubled[:, None]), np.abs(doubled) / 2


def refined_mesh(finest, river, lake, levels=5):
    """Cells about ``finest`` wide on the river, the shore and the wells, doubling away from them."""
    lines = shapely.segmentize(shapely.GeometryCollection([river, lake.exterior]), 10)
    features = cKDTree(np.concatenate([shapely.get_coordinates(lines), WELLS]))
    points = []
    for level in range(levels):
        h = finest * 2**level
        x, y = np.meshgrid(np.arange(h / 4, SIZE[0], h), np.arange(h / 2, SIZE[1], h * np.sqrt(3) / 2))
        x[1::2] += h / 2
        xy = np.c_[x.ravel(), y.ravel()]
        xy = xy[(xy < SIZE).all(axis=1)]
        away = np.maximum(features.query(xy, workers=-1)[0], 1)
        wanted = np.clip(np.floor(np.log2(away / (9 * finest)) + 1), 0, levels - 1)
        points.append(xy[wanted == level])
    points = np.concatenate(points)
    # Moving each point to its cell's centre evens out the cells where the size changes.
    for _ in range(4):
        points = measure(*voronoi(points))[0]
    return voronoi(points)


def plot(path, finest, mesh, river, lake, crossed, covered, share):
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import to_rgb

    vertices, offsets, iverts = mesh
    water, warm = "#1f66bd", "#d9572b"
    # Lake cells by the share the lake covers; river cells in one darker blue.
    white, pale = np.ones(3), np.array(to_rgb("#bcd8f5"))
    color = np.tile(white, (len(offsets) - 1, 1))
    color[covered] = white + share[:, None] * (pale - white)
    color[crossed] = to_rgb("#7fb3ec")
    corner = vertices[iverts[offsets[:-1]]]

    fig, axes = plt.subplot_mosaic([["whole", "whole"], ["river", "lake"]], figsize=(14, 16),
                                   height_ratios=[1.25, 1], layout="constrained", facecolor="white")
    square = np.array([75, 75]) * finest
    views = {
        "whole": (f"{len(offsets) - 1:,} Voronoi cells, refined along the rivers, the lake shore and five wells (dots)", SIZE / 2, SIZE),
        "river": ("Where two rivers meet: the cells they cross", np.array(river.geoms[1].coords[-1]), square),
        "lake": ("The shore: darker where the lake covers more of the cell", np.array(lake.exterior.coords[200]), square),
    }
    for name, (title, center, size) in views.items():
        ax, low, high, close = axes[name], center - size / 2, center + size / 2, name != "whole"
        seen = np.flatnonzero(((corner > low - 20 * finest) & (corner < high + 20 * finest)).all(axis=1))
        rings = [vertices[iverts[offsets[i]:offsets[i + 1]]] for i in seen]
        ax.add_collection(PolyCollection(rings, facecolors=color[seen], edgecolors="#8b969e",
                                         linewidths=0.6 if close else 0.04))
        for line in (*river.geoms, lake.exterior):
            ax.plot(*line.xy, color=water, lw=1.8 if close else 1.5)
        ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), xticks=[], yticks=[], aspect="equal")
        ax.set_title(title, color="#1f2933", fontsize=14, loc="left")
        if close:
            axes["whole"].add_patch(plt.Rectangle(low, *size, fill=False, color=warm, lw=1.8, zorder=5))
    axes["whole"].plot(*WELLS.T, "o", ms=8, color=warm, mec="white", mew=1.5)
    fig.savefig(path, dpi=130)


def compare(mesh, river, lake, crossed, lengths, covered, areas):
    import flopy

    vertices, offsets, iverts = mesh
    n = len(offsets) - 1
    grid = flopy.discretization.VertexGrid(
        nlay=1, top=np.ones(n), botm=np.zeros((1, n)),
        vertices=[[i, *v] for i, v in enumerate(vertices.tolist())],
        cell2d=[[i, 0.0, 0.0, b - a, *iverts[a:b].tolist()] for i, (a, b) in enumerate(zip(offsets, offsets[1:]))],
    )
    ix = timed("FloPy     index", lambda: flopy.utils.GridIntersect(grid))
    line = timed("FloPy     river", lambda: ix.intersect(river, geo_dataframe=False))
    area = timed("FloPy     lake", lambda: ix.intersect(lake, geo_dataframe=False))
    for name, cells, ours, theirs, amount in (("river", crossed, lengths, line.cellid, line.lengths),
                                              ("lake", covered, areas, area.cellid, area.areas)):
        gap = np.abs(np.bincount(cells, ours, n) - np.bincount(theirs, amount, n)).max()
        print(f"  {name}: {len(np.unique(cells)):,} cells here, {len(np.unique(theirs)):,} in FloPy; "
              f"largest difference in a cell {gap:.1e}")


def main():
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("--finest", type=float, default=1.25, help="width of the smallest cells, in metres")
    args.add_argument("--flopy", action="store_true")
    args.add_argument("--plot")
    args = args.parse_args()

    river, lake = basin()
    mesh = timed("scipy     make the grid", lambda: refined_mesh(args.finest, river, lake))
    print(f"{len(mesh[1]) - 1:,} cells")

    index = timed("flopy-rs  index", lambda: flopyrs.GridIndex(*mesh))
    crossed, starts, ends = timed("flopy-rs  river", lambda: index.intersect_line(river))
    covered, areas = timed("flopy-rs  lake", lambda: index.intersect_polygon(lake))
    wells = timed("flopy-rs  wells", lambda: index.locate(WELLS))
    print(f"  river: {len(crossed):,} reaches, {(ends - starts).sum():,.3f} m of {river.length:,.3f} m")
    print(f"  lake: {len(covered):,} cells, {areas.sum():,.3f} m2 of {lake.area:,.3f} m2")
    print(f"  wells in cells {wells.tolist()}")

    if args.flopy:
        compare(mesh, river, lake, crossed, ends - starts, covered, areas)
    if args.plot:
        plot(args.plot, args.finest, mesh, river, lake, crossed, covered, areas / measure(*mesh)[1][covered])


if __name__ == "__main__":
    main()
