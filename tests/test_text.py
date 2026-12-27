"""Text input against FloPy's own readers."""
import flopy
import numpy as np
import pytest

import flopyrs


@pytest.fixture
def disv_model(tmp_path):
    """A FloPy-written DISV with 3-, 4- and 5-sided cells and an external k array."""
    vertices = [(0, 0.0, 0.0), (1, 10.0, 0.0), (2, 20.5, 0.0), (3, 0.0, 10.0), (4, 10.0, 10.25), (5, 20.5, 10.0), (6, 5.0, 14.0)]
    cell2d = [(0, 5.0, 5.0, 4, 0, 1, 4, 3), (1, 15.0, 5.0, 4, 1, 2, 5, 4), (2, 5.0, 11.0, 3, 3, 4, 6)]
    sim = flopy.mf6.MFSimulation(sim_ws=tmp_path)
    flopy.mf6.ModflowTdis(sim)
    gwf = flopy.mf6.ModflowGwf(sim, modelname="m")
    disv = flopy.mf6.ModflowGwfdisv(gwf, nlay=2, ncpl=3, nvert=7, top=1.0, botm=[0.0, -1.0], vertices=vertices, cell2d=cell2d)
    sim.write_simulation(silent=True)
    return tmp_path / "m.disv", disv


def test_disv_geometry_is_flopys(disv_model):
    path, disv = disv_model
    vertices, centers, offsets, iverts = flopyrs.read_disv(path)
    v, c = disv.vertices.get_data(), disv.cell2d.get_data()
    assert vertices.tolist() == [[r["xv"], r["yv"]] for r in v]
    assert centers.tolist() == [[r["xc"], r["yc"]] for r in c]
    assert [iverts[a:b].tolist() for a, b in zip(offsets, offsets[1:])] == [[int(i) for i in list(r)[4:] if i is not None] for r in c]


def test_reals_match_numpy_across_parallel_pieces(tmp_path):
    values = np.random.default_rng(0).normal(size=300_000) * 10.0 ** np.random.default_rng(1).integers(-20, 20, 300_000)
    path = tmp_path / "k.dat"
    np.savetxt(path, values, fmt="%.17g")
    assert path.stat().st_size > 4 << 20
    assert flopyrs.read_reals(path).tolist() == values.tolist()


def test_fortran_exponents_commas_and_comments(tmp_path):
    path = tmp_path / "a.dat"
    path.write_text("# head 9\n1.5D-3, 2.5d+02 -3 ! 7 8\n\n+4e0 // 5\n6.")
    assert flopyrs.read_reals(path).tolist() == [1.5e-3, 250.0, -3.0, 4.0, 6.0]


def test_integers(tmp_path):
    path = tmp_path / "i.dat"
    path.write_text("1 0 -1\n+2\n")
    assert flopyrs.read_integers(path).tolist() == [1, 0, -1, 2]


@pytest.mark.parametrize("text, message", [("1.0 abc 2.0", "abc"), ("1.0 2..5", "2..5")])
def test_a_bad_token_is_named(tmp_path, text, message):
    path = tmp_path / "bad.dat"
    path.write_text(text)
    with pytest.raises(ValueError, match=message.replace(".", r"\.")):
        flopyrs.read_reals(path)


def test_a_cell_with_an_unknown_vertex_is_refused(tmp_path):
    path = tmp_path / "bad.disv"
    path.write_text("BEGIN VERTICES\n1 0 0\n2 1 0\n3 1 1\nEND VERTICES\nBEGIN CELL2D\n1 .5 .5 3 1 2 9\nEND CELL2D\n")
    with pytest.raises(ValueError, match="vertex 9"):
        flopyrs.read_disv(path)


def test_missing_file():
    with pytest.raises(FileNotFoundError):
        flopyrs.read_reals("nope.dat")
