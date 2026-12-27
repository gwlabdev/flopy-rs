"""Polygons and points against a grid's cells."""
from __future__ import annotations

import numpy as np

from . import _core


class GridIndex:
    """The cells of a plan-view grid, indexed once and intersected many times.

    Cell ``i`` is the ring ``vertices[iverts[offsets[i]:offsets[i + 1]]]``.
    """

    def __init__(self, vertices, offsets, iverts):
        self._core = _core.GridIndex(
            np.asarray(vertices, dtype=np.float64),
            np.asarray(offsets, dtype=np.int64),
            np.asarray(iverts, dtype=np.int64),
        )

    @classmethod
    def from_disv(cls, path) -> GridIndex:
        """From a DISV package file. Its XORIGIN, YORIGIN and ANGROT are not applied."""
        vertices, _centers, offsets, iverts = _core.read_disv(path)
        return cls(vertices, offsets, iverts)

    @classmethod
    def from_modelgrid(cls, modelgrid) -> GridIndex:
        """From a FloPy ``VertexGrid``, in its real-world coordinates."""
        rings = [np.asarray(modelgrid.get_cell_vertices(i), dtype=float) for i in range(modelgrid.ncpl)]
        offsets = np.cumsum([0] + [len(r) for r in rings])
        return cls(np.concatenate(rings), offsets, np.arange(offsets[-1]))

    def __len__(self) -> int:
        return len(self._core)

    def intersect_polygon(self, polygon):
        """``(cells, areas)`` a shapely Polygon or MultiPolygon covers, in cell order.

        A cell the polygon only touches is left out, and so is one covered by
        less than 1e-9 of its area. Raises ``ValueError`` on an invalid polygon.
        """
        import shapely
        from shapely.validation import explain_validity

        if polygon.geom_type not in ("Polygon", "MultiPolygon"):
            raise TypeError(f"a Polygon or MultiPolygon is needed, got {polygon.geom_type}")
        if not polygon.is_valid:
            raise ValueError(f"invalid polygon: {explain_validity(polygon)}")
        return self._core._intersect_rings([
            [shapely.get_coordinates(ring) for ring in (part.exterior, *part.interiors)]
            for part in shapely.get_parts(polygon) if not part.is_empty
        ])

    def locate(self, xy):
        """The lowest cell holding each ``(x, y)`` row, edges included; -1 off the grid."""
        return self._core._locate(np.asarray(xy, dtype=np.float64).reshape(-1, 2))
