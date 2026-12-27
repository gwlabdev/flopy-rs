//! The `flopyrs` Python module.

use crate::error::Error;
use crate::text;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods};
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;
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
    values.into_iter().map(|v| v as i64).collect::<Vec<_>>().into_pyarray(py)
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
) -> PyResult<(Bound<'_, PyArray2<f64>>, Bound<'_, PyArray2<f64>>, Bound<'_, PyArray1<i64>>, Bound<'_, PyArray1<i64>>)> {
    let grid = py.detach(|| text::read_disv(&path))?;
    Ok((pairs(py, grid.vertices)?, pairs(py, grid.centers)?, ints(py, grid.offsets), ints(py, grid.iverts)))
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(read_reals, m)?)?;
    m.add_function(wrap_pyfunction!(read_integers, m)?)?;
    m.add_function(wrap_pyfunction!(read_disv, m)?)?;
    Ok(())
}
