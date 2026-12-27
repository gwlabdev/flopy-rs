# flopy-rs

Multicore Rust versions of the slow parts of [FloPy](https://github.com/modflowpy/flopy), usable from Python or Rust: MODFLOW 6 file readers and grid intersection.

It is a companion to FloPy, not a replacement, and is not affiliated with the FloPy developers or the USGS. It does not build models, write input files or plot. Every result is tested against FloPy's.

**Status: 0.1, early.** The API can change.

![A river, a lake and wells on a Voronoi grid of 957,694 cells](docs/voronoi_river.png)

A Voronoi grid of 957,694 cells, refined along 24 km of rivers, a lake shore and five wells. Same cells as FloPy 3.12.0, and the same lengths and areas to 1e-11:

| | FloPy | flopy-rs, all cores |
|---|---:|---:|
| Build the intersection index | 5.3 s | 0.05 s |
| Rivers: 24,957 reaches | 0.80 s | 0.004 s |
| Lake over 69,354 cells | 1.1 s | 0.005 s |

Try it: [`examples/voronoi_river.py`](examples/voronoi_river.py).

## Speed

A synthetic DISV mesh of 900 x 900 squares (810,000 cells), on an Apple M5 Pro with 18 cores, FloPy 3.10.0:

| | FloPy | flopy-rs, 1 thread | flopy-rs, all cores |
|---|---:|---:|---:|
| Build the intersection index | 4.4 s | 0.10 s | 0.040 s |
| Circle over 230,028 cells | 2.0 s | 0.008 s | 0.003 s |
| 400-point star over 300,386 cells | 7.5 s | 0.037 s | 0.006 s |
| Locate 100,000 points (batched) | 0.16 s | 0.11 s | 0.009 s |

Run the table with `python benches/compare.py`, or on your own model with `python benches/compare.py model.disv`.

Budget files open without reading their arrays, which is much faster than FloPy on large ones. Reading the arrays takes about the same time: FloPy already uses NumPy there.

## Install

Not on PyPI yet. Compiled packages for Windows, macOS and Linux are on the [releases page](https://github.com/gwlabdev/flopy-rs/releases), so you do not need Rust:

```bash
pip install flopy-rs --find-links https://github.com/gwlabdev/flopy-rs/releases/expanded_assets/v0.1.0
```

Python 3.10 or newer. To build from source instead, install [Rust](https://rustup.rs) and run `pip install git+https://github.com/gwlabdev/flopy-rs`.

`intersect_line` and structured grids are newer than 0.1.0: build from source to get them.

`intersect_polygon` and `intersect_line` take [shapely](https://shapely.readthedocs.io) shapes; the rest only needs NumPy.

## Use

```python
import flopyrs
import shapely

grid = flopyrs.GridIndex.from_disv("model.disv")   # or .from_modelgrid(gwf.modelgrid) for DIS and DISV
cells, areas = grid.intersect_polygon(shapely.box(0, 0, 500, 500))
cells, starts, ends = grid.intersect_line(shapely.LineString([(0, 0), (900, 400)]))  # reaches, in order along the line
cells = grid.locate([(120.0, 80.0), (300.0, 40.0)])  # -1 off the grid

heads = flopyrs.HeadFile("model.hds")
heads.times, heads.shape          # (nlay, nrow, ncol); DISV has nrow == 1
heads.get(-1)                     # last saved step
heads.series([10, 2500])          # hydrographs at 0-based nodes

budget = flopyrs.BudgetFile("model.bud")
budget.records[0]                 # {'text': 'FLOW-JA-FACE', 'kper': 0, ...}
budget.get(0)

vertices, centers, offsets, iverts = flopyrs.read_disv("model.disv")
k = flopyrs.read_reals("k_layer1.dat")
grb = flopyrs.read_grb("model.disv.grb")
```

## Where it differs from FloPy

- **Areas** agree to about 1e-9 of a cell, not to the last bit: FloPy uses GEOS and this does not.
- **Slivers.** A cell covered by less than 1e-9 of its area is left out. FloPy may keep it.
- **Non-convex cells.** When clipping leaves an area plus a loose edge in two or more cells, FloPy 3.10.0 gives each the sum of all their areas. Here each cell gets its own. See `test_non_convex_cells_get_their_own_area`.
- **Lines** come back as reaches in order along the line, one per visit to a cell, where FloPy gives one row per cell. Along an edge shared by two cells the lowest one takes the length; FloPy may pick the other.
- **Files** must be MODFLOW 6 output in double precision. A truncated file is an error.
- `from_disv` does not apply XORIGIN, YORIGIN or ANGROT. `from_modelgrid` uses FloPy's real-world coordinates.

## Not done yet

DISU grids, SFR package data from the reaches, list-based package input, and writing files.

## Develop

```bash
pip install maturin
maturin develop --release --extras test
pytest
```

MIT license.
