//! The `flopyrs` Python module.

use crate::binary::{self, BudgetLayout, GrbValue};
use crate::error::Error;
use crate::{grid, text};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
};
use pyo3::exceptions::{PyIndexError, PyOSError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};
use std::path::PathBuf;

impl From<Error> for PyErr {
    fn from(e: Error) -> PyErr {
        match e {
            Error::Io(path, io) if io.kind() == std::io::ErrorKind::NotFound => {
                pyo3::exceptions::PyFileNotFoundError::new_err(path)
            }
            Error::Io(..) => PyOSError::new_err(e.to_string()),
            Error::Format(message) => PyValueError::new_err(message),
        }
    }
}

fn pairs(py: Python<'_>, rows: Vec<[f64; 2]>) -> PyResult<Bound<'_, PyArray2<f64>>> {
    let n = rows.len();
    rows.into_flattened().into_pyarray(py).reshape([n, 2])
}

fn ints(py: Python<'_>, values: Vec<usize>) -> Bound<'_, PyArray1<i64>> {
    values
        .into_iter()
        .map(|v| v as i64)
        .collect::<Vec<_>>()
        .into_pyarray(py)
}

/// Every number of a free-format text array, as float64.
#[pyfunction]
fn read_reals(py: Python<'_>, path: PathBuf) -> PyResult<Bound<'_, PyArray1<f64>>> {
    Ok(py.detach(|| text::read_reals(&path))?.into_pyarray(py))
}

/// Every integer of a free-format text array, as int64.
#[pyfunction]
fn read_integers(py: Python<'_>, path: PathBuf) -> PyResult<Bound<'_, PyArray1<i64>>> {
    Ok(py.detach(|| text::read_integers(&path))?.into_pyarray(py))
}

/// `(vertices, centers, offsets, iverts)` of a DISV package file, 0-based.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn read_disv(
    py: Python<'_>,
    path: PathBuf,
) -> PyResult<(
    Bound<'_, PyArray2<f64>>,
    Bound<'_, PyArray2<f64>>,
    Bound<'_, PyArray1<i64>>,
    Bound<'_, PyArray1<i64>>,
)> {
    let grid = py.detach(|| text::read_disv(&path))?;
    Ok((
        pairs(py, grid.vertices)?,
        pairs(py, grid.centers)?,
        ints(py, grid.offsets),
        ints(py, grid.iverts),
    ))
}

/// `{name: value}` of a binary grid file, plus `GRID`: its type.
#[pyfunction]
fn read_grb(py: Python<'_>, path: PathBuf) -> PyResult<Bound<'_, PyDict>> {
    let (grid, variables) = py.detach(|| binary::read_grb(&path))?;
    let out = PyDict::new(py);
    out.set_item("GRID", grid)?;
    for v in variables {
        match (v.value, v.dims.is_empty()) {
            (GrbValue::Text(text), _) => out.set_item(v.name, text)?,
            (GrbValue::Integers(a), true) => out.set_item(v.name, a[0])?,
            (GrbValue::Doubles(a), true) => out.set_item(v.name, a[0])?,
            (GrbValue::Integers(a), false) => out.set_item(v.name, a.into_pyarray(py))?,
            (GrbValue::Doubles(a), false) => out.set_item(v.name, a.into_pyarray(py))?,
        }
    }
    Ok(out)
}

fn step_index(i: isize, n: usize) -> PyResult<usize> {
    let at = if i < 0 { i + n as isize } else { i };
    usize::try_from(at)
        .ok()
        .filter(|&at| at < n)
        .ok_or_else(|| PyIndexError::new_err(format!("{i} is outside 0..{n}")))
}

/// Heads or concentrations, memory mapped.
#[pyclass(frozen)]
struct HeadFile(binary::HeadFile);

#[pymethods]
impl HeadFile {
    #[new]
    fn new(py: Python<'_>, path: PathBuf) -> PyResult<Self> {
        Ok(HeadFile(py.detach(|| binary::HeadFile::open(&path))?))
    }
    /// `(nlay, nrow, ncol)`; DISV has `nrow == 1`.
    #[getter]
    fn shape(&self) -> (usize, usize, usize) {
        self.0.shape
    }
    /// Simulation time of each saved step.
    #[getter]
    fn times<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.0
            .steps
            .iter()
            .map(|s| s.2)
            .collect::<Vec<_>>()
            .into_pyarray(py)
    }
    /// 0-based `(kstp, kper)` rows, as FloPy counts them.
    #[getter]
    fn kstpkper<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<i64>>> {
        let n = self.0.steps.len();
        let flat: Vec<i64> = self
            .0
            .steps
            .iter()
            .flat_map(|s| [s.0 as i64 - 1, s.1 as i64 - 1])
            .collect();
        flat.into_pyarray(py).reshape([n, 2])
    }
    /// The `(nlay, nrow, ncol)` array of saved step `index`.
    fn get<'py>(&self, py: Python<'py>, index: isize) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let step = step_index(index, self.0.steps.len())?;
        let (k, i, j) = self.0.shape;
        let mut out = vec![0.0; k * i * j];
        py.detach(|| self.0.read(step, &mut out));
        out.into_pyarray(py).reshape([k, i, j])
    }
    /// Every saved step: `(nstep, nlay, nrow, ncol)`.
    fn get_all<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, numpy::PyArray4<f64>>> {
        let (k, i, j) = self.0.shape;
        let n = self.0.steps.len();
        let mut out = vec![0.0; n * k * i * j];
        py.detach(|| self.0.read(0, &mut out));
        out.into_pyarray(py).reshape([n, k, i, j])
    }
    /// Values at 0-based `nodes`, counted over all layers: `(nstep, len(nodes))`.
    fn series<'py>(
        &self,
        py: Python<'py>,
        nodes: Vec<usize>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        match py.detach(|| self.0.series(&nodes)) {
            Some(values) => values
                .into_pyarray(py)
                .reshape([self.0.steps.len(), nodes.len()]),
            None => Err(PyIndexError::new_err("a node is outside the grid")),
        }
    }
}

/// Cell-by-cell flows, memory mapped.
#[pyclass(frozen)]
struct BudgetFile(binary::BudgetFile);

#[pymethods]
impl BudgetFile {
    #[new]
    fn new(py: Python<'_>, path: PathBuf) -> PyResult<Self> {
        Ok(BudgetFile(py.detach(|| binary::BudgetFile::open(&path))?))
    }
    /// One dict per record; `kstp` and `kper` are 0-based, as FloPy counts them.
    #[getter]
    fn records<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let out = PyList::empty(py);
        for r in &self.0.records {
            let d = PyDict::new(py);
            d.set_item("kstp", r.kstp - 1)?;
            d.set_item("kper", r.kper - 1)?;
            d.set_item("totim", r.totim)?;
            d.set_item("text", &r.text)?;
            d.set_item("package", &r.package)?;
            d.set_item("len", r.len)?;
            out.append(d)?;
        }
        Ok(out)
    }
    /// Record `index`: a float64 array, or `(node, node2, q, aux...)` rows with 1-based nodes.
    fn get<'py>(&self, py: Python<'py>, index: isize) -> PyResult<Bound<'py, PyAny>> {
        let record = &self.0.records[step_index(index, self.0.records.len())?];
        let np = py.import("numpy")?;
        let dtype = match &record.layout {
            BudgetLayout::Dense => np.call_method1("dtype", ("<f8",))?,
            BudgetLayout::List(aux) => {
                let mut fields = vec![("node", "<i4"), ("node2", "<i4"), ("q", "<f8")];
                fields.extend(aux.iter().map(|name| (name.as_str(), "<f8")));
                np.call_method1("dtype", (fields,))?
            }
        };
        np.call_method1(
            "frombuffer",
            (PyBytes::new(py, self.0.bytes(record)), dtype),
        )
    }
}

/// Index over a plan-view grid's cells.
#[pyclass(frozen, subclass)]
struct GridIndex(grid::GridIndex);

fn points(array: &PyReadonlyArray2<'_, f64>) -> PyResult<Vec<[f64; 2]>> {
    let view = array.as_array();
    if view.ncols() != 2 {
        return Err(PyValueError::new_err("expected (n, 2) coordinates"));
    }
    Ok(view.rows().into_iter().map(|r| [r[0], r[1]]).collect())
}

fn sizes(array: &PyReadonlyArray1<'_, i64>) -> PyResult<Vec<usize>> {
    let one = |&v: &i64| {
        usize::try_from(v).map_err(|_| PyValueError::new_err(format!("negative index {v}")))
    };
    array.as_array().iter().map(one).collect()
}

#[pymethods]
impl GridIndex {
    #[new]
    fn new(
        py: Python<'_>,
        vertices: PyReadonlyArray2<'_, f64>,
        offsets: PyReadonlyArray1<'_, i64>,
        iverts: PyReadonlyArray1<'_, i64>,
    ) -> PyResult<Self> {
        let (v, o, i) = (points(&vertices)?, sizes(&offsets)?, sizes(&iverts)?);
        Ok(GridIndex(py.detach(|| grid::GridIndex::new(&v, &o, &i))?))
    }
    fn __len__(&self) -> usize {
        self.0.len()
    }
    /// Parts, each an exterior ring followed by its holes -> `(cells, areas)`.
    #[allow(clippy::type_complexity)]
    fn _intersect_rings<'py>(
        &self,
        py: Python<'py>,
        parts: Vec<Vec<PyReadonlyArray2<'py, f64>>>,
    ) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<f64>>)> {
        let parts = parts
            .iter()
            .map(|p| p.iter().map(points).collect())
            .collect::<PyResult<Vec<Vec<_>>>>()?;
        let (cells, areas): (Vec<i64>, Vec<f64>) = py.detach(|| {
            self.0
                .intersect_polygon(&parts)
                .into_iter()
                .map(|(i, a)| (i as i64, a))
                .unzip()
        });
        Ok((cells.into_pyarray(py), areas.into_pyarray(py)))
    }
    #[allow(clippy::type_complexity)]
    fn _intersect_lines<'py>(
        &self,
        py: Python<'py>,
        parts: Vec<PyReadonlyArray2<'py, f64>>,
    ) -> PyResult<(
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
    )> {
        let parts = parts.iter().map(points).collect::<PyResult<Vec<_>>>()?;
        let reaches = py.detach(|| self.0.intersect_line(&parts));
        let column = |of: fn(&grid::Reach) -> f64| {
            let values: Vec<f64> = reaches.iter().map(of).collect();
            values.into_pyarray(py)
        };
        Ok((
            ints(py, reaches.iter().map(|r| r.cell).collect()),
            column(|r| r.start),
            column(|r| r.end),
        ))
    }
    fn _locate<'py>(
        &self,
        py: Python<'py>,
        xy: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let xy = points(&xy)?;
        let cells = py.detach(|| {
            self.0
                .locate(&xy)
                .into_iter()
                .map(|c| c.map_or(-1, |c| c as i64))
                .collect::<Vec<_>>()
        });
        Ok(cells.into_pyarray(py))
    }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(read_reals, m)?)?;
    m.add_function(wrap_pyfunction!(read_integers, m)?)?;
    m.add_function(wrap_pyfunction!(read_disv, m)?)?;
    m.add_function(wrap_pyfunction!(read_grb, m)?)?;
    m.add_class::<GridIndex>()?;
    m.add_class::<HeadFile>()?;
    m.add_class::<BudgetFile>()?;
    Ok(())
}
