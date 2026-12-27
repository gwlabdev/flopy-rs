"""Binary output against FloPy's readers, on files both open."""
import struct

import flopy
import numpy as np
import pytest

import flopyrs


def head_file(path, nlay=3, nrow=1, ncol=700, steps=5):
    rng = np.random.default_rng(2)
    with open(path, "wb") as f:
        for s in range(steps):
            for k in range(nlay):
                f.write(struct.pack("<iidd16siii", s % 2 + 1, s // 2 + 1, s % 2 + 1.0, s + 1.0, b"            HEAD", ncol, nrow, k + 1))
                f.write(rng.normal(size=nrow * ncol).astype("<f8").tobytes())
    return path


def budget_file(path, steps=4):
    """FLOW-JA-FACE (dense) and a DRN list with one auxiliary column per step."""
    rng = np.random.default_rng(4)
    listed = np.dtype([("node", "<i4"), ("node2", "<i4"), ("q", "<f8"), ("CONC", "<f8")])
    with open(path, "wb") as f:
        for s in range(steps):
            clock = struct.pack("<ddd", 1.0, s + 1.0, s + 1.0)
            f.write(struct.pack("<ii16siiii", 1, s + 1, b"    FLOW-JA-FACE", 50, 1, -1, 1) + clock)
            f.write(rng.normal(size=50).astype("<f8").tobytes())
            n = 5 + s
            rows = np.zeros(n, listed)
            rows["node"], rows["node2"] = np.arange(1, n + 1), np.arange(n, 0, -1)
            rows["q"], rows["CONC"] = rng.normal(size=n), rng.normal(size=n)
            f.write(struct.pack("<ii16siiii", 1, s + 1, b"             DRN", 50, 1, -1, 6) + clock)
            f.write(b"M".ljust(16) + b"M".ljust(16) + b"M".ljust(16) + b"DRN_1".ljust(16))
            f.write(struct.pack("<i", 2) + b"            CONC" + struct.pack("<i", n) + rows.tobytes())
    return path


@pytest.mark.parametrize("shape", [(3, 1, 700), (2, 30, 40)], ids=["disv", "dis"])
def test_heads_are_flopys(tmp_path, shape):
    path = head_file(tmp_path / "m.hds", *shape)
    ours, theirs = flopyrs.HeadFile(path), flopy.utils.HeadFile(path)
    assert ours.shape == shape
    assert ours.times.tolist() == theirs.get_times()
    assert ours.kstpkper.tolist() == [[int(a), int(b)] for a, b in theirs.get_kstpkper()]
    for i, time in enumerate(theirs.get_times()):
        assert np.array_equal(ours.get(i), theirs.get_data(totim=time))
    assert np.array_equal(ours.get_all(), theirs.get_alldata())


def test_head_series_is_flopys(tmp_path):
    path = head_file(tmp_path / "m.hds")
    theirs = flopy.utils.HeadFile(path).get_ts([(0, 0, 3), (2, 0, 699)])
    assert np.array_equal(flopyrs.HeadFile(path).series([3, 2 * 700 + 699]), theirs[:, 1:])
    with pytest.raises(IndexError):
        flopyrs.HeadFile(path).series([2100])


def test_budget_records_are_flopys(tmp_path):
    path = budget_file(tmp_path / "m.bud")
    ours, theirs = flopyrs.BudgetFile(path), flopy.utils.CellBudgetFile(path)
    assert [r["text"] for r in ours.records] == [r["text"].decode().strip() for r in theirs.recordarray]
    for i, record in enumerate(ours.records):
        data, expected = ours.get(i), theirs.get_record(i)
        if record["text"] == "DRN":
            assert record["package"] == "DRN_1"
            assert data.dtype.names == ("node", "node2", "q", "CONC")
            assert all(np.array_equal(data[n], expected[n]) for n in data.dtype.names)
        else:
            assert np.array_equal(data, np.ravel(expected))


def test_grb_is_flopys(tmp_path):
    names = {
        "NCELLS": ("INTEGER", 6), "NLAY": ("INTEGER", 2), "XORIGIN": ("DOUBLE", 1.5),
        "TOP": ("DOUBLE", np.array([1.0, 2.0, 3.0])), "IAVERT": ("INTEGER", np.array([1, 5, 9])),
        "IA": ("INTEGER", np.array([1, 3, 5])), "JA": ("INTEGER", np.array([1, 2, 2, 1])),
    }
    path = tmp_path / "m.disv.grb"
    with open(path, "wb") as f:
        for line in ("GRID DISV", "VERSION 1", f"NTXT {len(names)}", "LENTXT 100"):
            f.write(line.ljust(49).encode() + b"\n")
        for name, (kind, value) in names.items():
            dims = f"NDIM 1 {len(value)}" if np.ndim(value) else "NDIM 0"
            f.write(f"{name} {kind} {dims}".ljust(99).encode() + b"\n")
        for kind, value in names.values():
            f.write(np.asarray(value, "<i4" if kind == "INTEGER" else "<f8").tobytes())
    ours, theirs = flopyrs.read_grb(path), flopy.mf6.utils.MfGrdFile(str(path))._datadict
    assert ours.pop("GRID") == "DISV"
    assert set(ours) == set(names)
    for name, value in ours.items():
        assert np.array_equal(value, theirs[name])


@pytest.mark.parametrize("reader, build", [(flopyrs.HeadFile, head_file), (flopyrs.BudgetFile, budget_file)])
def test_a_truncated_file_is_refused(tmp_path, reader, build):
    path = build(tmp_path / "cut")
    path.write_bytes(path.read_bytes()[:-9])
    with pytest.raises(ValueError, match="truncated"):
        reader(path)
