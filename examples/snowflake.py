"""Ten million warped cells against a Koch snowflake.

    python examples/snowflake.py                 # 3200 x 3200 cells
    python examples/snowflake.py --side 1000     # fewer cells
    python examples/snowflake.py --flopy         # time FloPy on the same problem too
    python examples/snowflake.py --plot out.png  # draw it (needs matplotlib)
"""
import argparse
import time

import numpy as np
import shapely

import flopyrs


def timed(label, run):
    start = time.perf_counter()
    out = run()
    print(f"{label:28s} {time.perf_counter() - start:9.3f} s", flush=True)
    return out


def warped_mesh(n, size=10_000.0):
    """n x n four-sided cells whose grid lines bend: (vertices, offsets, iverts)."""
    u = np.linspace(0, 1, n + 1)
    x, y = np.meshgrid(u, u)
    bend = 0.035
    vertices = size * np.c_[
        (x + bend * np.sin(2 * np.pi * y) * np.sin(3 * np.pi * x)).ravel(),
        (y + bend * np.sin(2 * np.pi * x) * np.sin(3 * np.pi * y)).ravel(),
    ]
    corner = (np.arange(n)[:, None] * (n + 1) + np.arange(n)).ravel()
    iverts = np.c_[corner, corner + 1, corner + n + 2, corner + n + 1].ravel()
    return vertices, np.arange(0, 4 * n * n + 1, 4), iverts


def snowflake(center, radius, depth):
    """A Koch snowflake: 3 * 4**depth vertices."""
    z = radius * np.exp(1j * (np.pi / 2 - np.arange(3) * 2 * np.pi / 3))
    for _ in range(depth):
        step = (np.roll(z, -1) - z) / 3
        z = np.c_[z, z + step, z + step + step * np.exp(1j * np.pi / 3), z + 2 * step].ravel()
    return shapely.Polygon(np.c_[z.real, z.imag] + center)


def plot(path, n, vertices, iverts, shape, cells, share):
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    outline = shapely.get_coordinates(shape)
    fig, (whole, near) = plt.subplots(1, 2, figsize=(14, 7.6), constrained_layout=True)
    look = {"cmap": "Blues", "clim": (0, 1.15)}

    # Left: every cell, averaged in blocks so the picture stays drawable.
    b = max(1, n // 400)
    m = n // b
    grid = np.zeros(n * n)
    grid[cells] = share
    blocks = grid.reshape(n, n)[: m * b, : m * b].reshape(m, b, m, b).mean(axis=(1, 3))
    corners = vertices.reshape(n + 1, n + 1, 2)[: m * b + 1 : b, : m * b + 1 : b]
    whole.pcolormesh(corners[..., 0], corners[..., 1], blocks, **look, rasterized=True)
    lines = vertices.reshape(n + 1, n + 1, 2)[:: max(1, n // 32), :: max(1, n // 32)]
    whole.plot(lines[..., 0], lines[..., 1], color="0.6", lw=0.4)
    whole.plot(lines[..., 0].T, lines[..., 1].T, color="0.6", lw=0.4)
    whole.set_title(f"{n * n:,} cells, {len(outline) - 1:,}-vertex polygon: {len(cells):,} cells covered\n"
                    f"(grid lines: 1 in {max(1, n // 32)})")

    # Right: the real cells around one tip, shaded by the share of each that is covered.
    span = 28 * 10_000 / n
    tip = outline[np.argmax(outline[:, 0])] - [0.45 * span, 0]
    rings = vertices[iverts.reshape(-1, 4)]
    seen = np.flatnonzero((np.abs(rings.mean(axis=1) - tip) < 0.55 * span).all(axis=1))
    near.add_collection(PolyCollection(rings[seen], array=grid[seen], edgecolors="0.45", linewidths=0.5, **look))
    near.plot(*outline.T, color="#c2410c", lw=1.3)
    near.set(xlim=tip[0] + np.array([-0.5, 0.5]) * span, ylim=tip[1] + np.array([-0.5, 0.5]) * span)
    near.set_title("One tip, cell by cell\n(darker: more of the cell is covered; the box at left is 8 times wider)")
    whole.add_patch(plt.Rectangle(tip - 4 * span, 8 * span, 8 * span, fill=False, color="#c2410c", lw=1.3))
    for ax in (whole, near):
        ax.set_aspect("equal")
        ax.set_axis_off()
    fig.savefig(path, dpi=130, bbox_inches="tight", facecolor="white")


def main():
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("--side", type=int, default=3200, help="cells per side")
    args.add_argument("--depth", type=int, default=7, help="snowflake iterations")
    args.add_argument("--flopy", action="store_true")
    args.add_argument("--plot")
    args = args.parse_args()

    n = args.side
    vertices, offsets, iverts = warped_mesh(n)
    shape = snowflake(np.array([5000.0, 5000.0]), 4400.0, args.depth)
    print(f"{n * n:,} cells, {shapely.get_num_coordinates(shape) - 1:,}-vertex polygon")

    index = timed("flopy-rs  index", lambda: flopyrs.GridIndex(vertices, offsets, iverts))
    cells, areas = timed("flopy-rs  intersect", lambda: index.intersect_polygon(shape))
    print(f"  {len(cells):,} cells covered; their areas add up to the polygon's within "
          f"{abs(areas.sum() / shape.area - 1):.1e}")

    if args.flopy:
        import flopy

        grid = flopy.discretization.VertexGrid(
            nlay=1, top=np.ones(n * n), botm=np.zeros((1, n * n)),
            vertices=[[i, *v] for i, v in enumerate(vertices.tolist())],
            cell2d=[[i, 0.0, 0.0, 4, *c] for i, c in enumerate(iverts.reshape(-1, 4).tolist())],
        )
        ix = timed("FloPy     index", lambda: flopy.utils.GridIntersect(grid))
        theirs = timed("FloPy     intersect", lambda: ix.intersect(shape, geo_dataframe=False))
        same = np.isin(theirs.cellid, cells)
        print(f"  {len(theirs):,} cells covered; {len(cells) - same.sum()} only in flopy-rs, {(~same).sum()} only in FloPy; "
              f"largest area difference {np.abs(theirs.areas[same] - areas).max():.1e}")

    if args.plot:
        x, y = vertices[iverts.reshape(-1, 4)].transpose(2, 0, 1)
        size = np.abs((x * np.roll(y, -1, 1) - np.roll(x, -1, 1) * y).sum(axis=1)) / 2
        plot(args.plot, n, vertices, iverts, shape, cells, areas / size[cells])


if __name__ == "__main__":
    main()
