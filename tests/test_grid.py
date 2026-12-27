"""Grid intersection against FloPy's GridIntersect (GEOS)."""
import flopy
import numpy as np
import pytest
import shapely
from scipy.spatial import Voronoi

import flopyrs

ORIGIN = np.array([362_000.0, 6_301_000.0])  # UTM-sized coordinates, where rounding bites


def voronoi_grid(n=3000, seed=0):
    """Irregular convex cells inside a 1000 x 1000 square."""
    points = np.random.default_rng(seed).uniform(0, 1000, (n, 2))
    v = Voronoi(points)
    vertices, number, cells = [], {}, []
    for region in v.point_region:
        ring = v.regions[region]
        if not ring or -1 in ring or np.abs(v.vertices[ring] - 500).max() > 500:
            continue
        for k in ring:
            if k not in number:
                number[k] = len(vertices)
                vertices.append(v.vertices[k] + ORIGIN)
        cells.append([number[k] for k in ring])
    return np.array(vertices), cells


def squares(n=20):
    """n x n unit cells: every neighbour shares a whole edge exactly."""
    vertices = np.array([(i, j) for j in range(n + 1) for i in range(n + 1)], dtype=float) + ORIGIN
    cells = [[a := j * (n + 1) + i, a + 1, a + n + 2, a + n + 1] for j in range(n) for i in range(n)]
    return vertices, cells


def both(vertices, cells):
    offsets = np.cumsum([0] + [len(c) for c in cells])
    ours = flopyrs.GridIndex(vertices, offsets, np.concatenate(cells))
    grid = flopy.discretization.VertexGrid(
        nlay=1, top=np.ones(len(cells)), botm=np.zeros((1, len(cells))),
        vertices=[[i, *xy] for i, xy in enumerate(vertices)],
        cell2d=[[i, *vertices[c].mean(axis=0), len(c), *c] for i, c in enumerate(cells)],
    )
    return ours, flopy.utils.GridIntersect(grid)


def assert_same(ours, theirs, geom):
    cells, areas = ours.intersect_polygon(geom)
    expected = theirs.intersect(geom, geo_dataframe=False)
    size = shapely.area(theirs.geoms[expected.cellid])
    # FloPy keeps rounding slivers; below 1e-9 of the cell we count none.
    real = expected.areas > 1e-9 * size
    assert cells.tolist() == expected.cellid[real].tolist()
    np.testing.assert_allclose(areas, expected.areas[real], rtol=0, atol=1e-9 * size.max(initial=0))


def star(center, radius, points, seed):
    r = np.random.default_rng(seed).uniform(0.3, 1.0, points) * radius
    a = np.linspace(0, 2 * np.pi, points, endpoint=False)
    return shapely.Polygon(np.c_[r * np.cos(a), r * np.sin(a)] + center)


@pytest.mark.parametrize("seed", range(12))
def test_irregular_polygons_on_irregular_cells(seed):
    ours, theirs = both(*voronoi_grid(seed=seed))
    c = ORIGIN + 500
    assert_same(ours, theirs, star(c, 480, 60, seed))
    assert_same(ours, theirs, star(c, 480, 60, seed).difference(star(c, 150, 20, seed + 1)))
    assert_same(ours, theirs, shapely.MultiPolygon([star(c - 250, 200, 9, seed), star(c + 250, 200, 9, seed)]))


@pytest.mark.parametrize("box", [(0, 0, 20, 20), (3, 4, 9, 7), (-5, 2, 4, 30), (2.5, 2.5, 6.5, 3.5), (30, 30, 40, 40), (-9, -9, 99, 99)])
def test_boxes_along_cell_edges_do_not_pick_up_neighbours(box):
    ours, theirs = both(*squares())
    assert_same(ours, theirs, shapely.box(*(np.array(box).reshape(2, 2) + ORIGIN).ravel()))


def test_a_polygon_inside_one_cell():
    ours, theirs = both(*squares())
    assert_same(ours, theirs, shapely.Point(*(ORIGIN + [4.5, 4.5])).buffer(0.2))


def test_non_convex_cells_get_their_own_area():
    """FloPy 3.10 gives both cells the sum of the two areas here (4.0 each)."""
    ell = np.array([(0, 0), (3, 0), (3, 3), (2, 3), (2, 1), (0, 1)], dtype=float)
    ours = flopyrs.GridIndex(np.concatenate([ell, ell + [10, 0]]), [0, 6, 12], np.arange(12))
    cells, areas = ours.intersect_polygon(shapely.box(-1, 1, 20, 5))
    assert cells.tolist() == [0, 1]
    assert areas.tolist() == [2.0, 2.0]


def test_points_take_the_lowest_cell_that_holds_them():
    for vertices, cells in (voronoi_grid(), squares()):
        ours, theirs = both(vertices, cells)
        inside = np.random.default_rng(1).uniform(-50, 1050, (400, 2)) + ORIGIN
        points = np.concatenate([inside, vertices[:300], (vertices[:300] + vertices[1:301]) / 2])
        expected = np.full(len(points), len(cells))
        at, cell = theirs.strtree.query(shapely.points(points), predicate="intersects")
        np.minimum.at(expected, at, cell)
        assert ours.locate(points).tolist() == [c if c < len(cells) else -1 for c in expected]


def test_an_invalid_polygon_is_refused():
    ours, _ = both(*squares())
    with pytest.raises(ValueError, match="Self-intersection"):
        ours.intersect_polygon(shapely.Polygon(np.array([(1, 1), (9, 9), (9, 1), (1, 9)]) + ORIGIN))


def test_only_polygons_have_areas():
    ours, _ = both(*squares())
    with pytest.raises(TypeError, match="LineString"):
        ours.intersect_polygon(shapely.LineString([(0, 0), (1, 1)]))


def test_index_from_flopy_modelgrid_and_disv_file(tmp_path):
    vertices, cells = squares(5)
    _, theirs = both(vertices, cells)
    lines = ["BEGIN VERTICES", *(f"{i + 1} {x!r} {y!r}" for i, (x, y) in enumerate(vertices.tolist())), "END VERTICES", "BEGIN CELL2D"]
    lines += [f"{i + 1} 0 0 {len(c)} " + " ".join(str(v + 1) for v in c) for i, c in enumerate(cells)] + ["END CELL2D"]
    (tmp_path / "m.disv").write_text("\n".join(lines))
    shape = shapely.box(*(ORIGIN + 0.5), *(ORIGIN + 3.5))
    for index in (flopyrs.GridIndex.from_disv(tmp_path / "m.disv"), flopyrs.GridIndex.from_modelgrid(theirs.mfgrid)):
        assert_same(index, theirs, shape)
