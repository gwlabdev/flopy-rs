# flopy-rs

Multicore Rust versions of the slow parts of [FloPy](https://github.com/modflowpy/flopy), usable from Python or Rust: MODFLOW 6 file readers and grid intersection.

It is a companion to FloPy, not a replacement, and is not affiliated with the FloPy developers or the USGS. It does not build models, write input files or plot. Every result is tested against FloPy's.

**Status: 0.1, early.** The API can change.

## Speed

One DISV model with 813,495 cells per layer, on an Apple M5 Pro with 18 cores, FloPy 3.10.0:

| | FloPy | flopy-rs, 1 thread | flopy-rs, all cores |
|---|---:|---:|---:|
| Build the intersection index | 10.6 s | 0.21 s | 0.11 s |
| Circle over 351,521 cells | 6.2 s | 0.025 s | 0.014 s |
| 400-point star over 431,663 cells | 20.8 s | 0.090 s | 0.032 s |
| Locate 100,000 points (batched) | 0.25 s | 0.21 s | 0.030 s |

Opening a 661 MB budget file takes 5 ms instead of 7.2 s. Reading its arrays takes about the same time as FloPy, which already uses NumPy there.

Try it on your own model: `python benches/compare.py model.disv`

## Install

Not on PyPI yet. With [Rust](https://rustup.rs) installed:

```bash
pip install git+https://github.com/gwlabdev/flopy-rs
```

`intersect_polygon` takes [shapely](https://shapely.readthedocs.io) polygons; the rest only needs NumPy.

## Use

```python
import flopyrs
import shapely

grid = flopyrs.GridIndex.from_disv("model.disv")   # or .from_modelgrid(gwf.modelgrid) for DISV
cells, areas = grid.intersect_polygon(shapely.box(0, 0, 500, 500))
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
- **Files** must be MODFLOW 6 output in double precision. A truncated file is an error.
- `from_disv` does not apply XORIGIN, YORIGIN or ANGROT. `from_modelgrid` uses FloPy's real-world coordinates.

## Not done yet

Line intersection (SFR, rivers), DIS and DISU grids, list-based package input, and writing files.

## Develop

```bash
pip install maturin
maturin develop --release --extras test
pytest
```

MIT license.
