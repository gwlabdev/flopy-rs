"""Polygons, lines and points against a grid's cells."""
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
        """From a FloPy ``StructuredGrid`` or ``VertexGrid``, in its real-world coordinates.

        Cells of a structured grid are numbered ``row * ncol + column``.
        """
        if modelgrid.grid_type == "structured":
            x, y = modelgrid.xvertices, modelgrid.yvertices
            rows, columns = x.shape
            corner = (np.arange(rows - 1)[:, None] * columns + np.arange(columns - 1)).ravel()
            iverts = np.c_[corner, corner + 1, corner + columns + 1, corner + columns]
            return cls(np.c_[x.ravel(), y.ravel()], np.arange(0, iverts.size + 1, 4), iverts.ravel())
        if modelgrid.grid_type != "vertex":
            raise TypeError(f"a StructuredGrid or VertexGrid is needed, got {type(modelgrid).__name__}")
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

    def intersect_line(self, line):
        """``(cells, starts, ends)``: the reaches of a shapely LineString or MultiLineString.

        In order along the line, with ``starts`` and ``ends`` as distances along it
        (running on from one part of a MultiLineString to the next). A line that
        comes back to a cell gets a reach per visit. Along an edge between two
        cells the lowest one takes it. A cell only touched is left out.
        """
        import shapely

        if line.geom_type not in ("LineString", "LinearRing", "MultiLineString"):
            raise TypeError(f"a LineString or MultiLineString is needed, got {line.geom_type}")
        if not np.isfinite(shapely.get_coordinates(line)).all():
            raise ValueError("line coordinates must be finite")
        return self._core._intersect_lines([shapely.get_coordinates(p) for p in shapely.get_parts(line)])

    def locate(self, xy):
        """The lowest cell holding each ``(x, y)`` row, edges included; -1 off the grid."""
        return self._core._locate(np.asarray(xy, dtype=np.float64).reshape(-1, 2))
