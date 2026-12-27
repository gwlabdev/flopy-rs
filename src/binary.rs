//! MODFLOW 6 binary output: grid (`.grb`), heads (`.hds`) and budgets (`.bud`/`.cbc`).
//!
//! Double precision, little endian: what MODFLOW 6 writes. Files are memory
//! mapped, so opening one reads its record headers and not its arrays.

use crate::error::{bad, map, Result};
use memmap2::Mmap;
use rayon::prelude::*;
use std::path::Path;

/// A cursor that refuses to read past the end.
struct Cursor<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        match self
            .at
            .checked_add(n)
            .and_then(|end| self.data.get(self.at..end))
        {
            Some(bytes) => {
                self.at += n;
                Ok(bytes)
            }
            None => bad(format!(
                "truncated file: {n} bytes wanted at offset {}, {} in the file",
                self.at,
                self.data.len()
            )),
        }
    }
    fn i4(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f8(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn label(&mut self) -> Result<String> {
        let at = self.at;
        let bytes = self.take(16)?;
        if !bytes.iter().all(|b| (32..127).contains(b)) {
            return bad(format!(
                "no text label at offset {at}: not a double-precision MODFLOW 6 file"
            ));
        }
        Ok(String::from_utf8_lossy(bytes).trim().to_string())
    }
    /// A count that must not be negative.
    fn size(&mut self) -> Result<usize> {
        let at = self.at;
        let v = self.i4()?;
        usize::try_from(v).or_else(|_| bad(format!("negative size {v} at offset {at}")))
    }
}

fn product(sizes: &[usize]) -> Result<usize> {
    match sizes.iter().try_fold(1usize, |a, &b| a.checked_mul(b)) {
        Some(n) => Ok(n),
        None => bad(format!("impossible array size {sizes:?}")),
    }
}

fn doubles(bytes: &[u8]) -> impl Iterator<Item = f64> + '_ {
    bytes.as_chunks().0.iter().map(|b| f64::from_le_bytes(*b))
}

/// One variable of a `.grb` file, in file order.
#[derive(Debug, Clone, PartialEq)]
pub enum GrbValue {
    Integers(Vec<i32>),
    Doubles(Vec<f64>),
    Text(String),
}

#[derive(Debug, Clone, PartialEq)]
pub struct GrbVariable {
    pub name: String,
    /// Dimensions as declared; empty for a scalar.
    pub dims: Vec<usize>,
    pub value: GrbValue,
}

/// Read a binary grid file: its grid type (`DIS`, `DISV`, `DISU`...) and variables.
pub fn read_grb(path: &Path) -> Result<(String, Vec<GrbVariable>)> {
    let data = map(path)?;
    let mut c = Cursor { data: &data, at: 0 };
    let mut header = |key: &str| -> Result<String> {
        let line = String::from_utf8_lossy(c.take(50)?).into_owned();
        let mut words = line.split_whitespace();
        match (words.next(), words.next()) {
            (Some(k), Some(v)) if k == key => Ok(v.to_string()),
            _ => bad(format!(
                "not a binary grid file: {key} expected, got {:?}",
                line.trim()
            )),
        }
    };
    let count = |v: String| {
        v.parse::<usize>()
            .or_else(|_| bad(format!("not a count: {v:?}")))
    };
    let grid = header("GRID")?;
    header("VERSION")?;
    let (ntxt, lentxt) = (count(header("NTXT")?)?, count(header("LENTXT")?)?);
    let mut declared = Vec::new();
    for _ in 0..ntxt {
        let line = String::from_utf8_lossy(c.take(lentxt)?).into_owned();
        let words: Vec<&str> = line
            .split('#')
            .next()
            .unwrap_or("")
            .split_whitespace()
            .collect();
        let (Some(name), Some(kind), Some(ndim)) = (words.first(), words.get(1), words.get(3))
        else {
            return bad(format!("bad variable definition {:?}", line.trim()));
        };
        let ndim = count(ndim.to_string())?;
        let dims = words[4..]
            .iter()
            .take(ndim)
            .map(|w| count(w.to_string()))
            .collect::<Result<Vec<_>>>()?;
        if dims.len() != ndim {
            return bad(format!("bad variable definition {:?}", line.trim()));
        }
        declared.push((name.to_string(), kind.to_uppercase(), dims));
    }
    let mut out = Vec::new();
    for (name, kind, dims) in declared {
        let n = product(&dims)?;
        let value = match kind.as_str() {
            "INTEGER" => {
                let raw = c.take(product(&[n, 4])?)?;
                GrbValue::Integers(
                    raw.as_chunks()
                        .0
                        .iter()
                        .map(|b| i32::from_le_bytes(*b))
                        .collect(),
                )
            }
            "DOUBLE" => GrbValue::Doubles(doubles(c.take(product(&[n, 8])?)?).collect()),
            "CHARACTER" => GrbValue::Text(String::from_utf8_lossy(c.take(n)?).trim().to_string()),
            other => return bad(format!("{name}: unknown type {other}")),
        };
        out.push(GrbVariable { name, dims, value });
    }
    Ok((grid, out))
}

/// A head (or concentration) file: one array per layer per saved time.
pub struct HeadFile {
    data: Mmap,
    /// `(kstp, kper, totim)` per saved time.
    pub steps: Vec<(i32, i32, f64)>,
    /// `(nlay, nrow, ncol)`; DISV has `nrow == 1`.
    pub shape: (usize, usize, usize),
    /// Byte offset of each layer's array, `nlay` per saved time.
    offsets: Vec<usize>,
}

impl HeadFile {
    pub fn open(path: &Path) -> Result<Self> {
        let data = map(path)?;
        let (mut steps, mut offsets, mut nlay) = (Vec::new(), Vec::new(), 0);
        let mut plan = None;
        let mut c = Cursor { data: &data, at: 0 };
        while c.at < data.len() {
            let (kstp, kper) = (c.i4()?, c.i4()?);
            c.f8()?;
            let totim = c.f8()?;
            c.label()?;
            let (ncol, nrow, layer) = (c.size()?, c.size()?, c.size()?);
            if *plan.get_or_insert((nrow, ncol)) != (nrow, ncol) {
                return bad("layers of different shapes are not supported");
            }
            if layer == 1 {
                if steps.len() * nlay != offsets.len() {
                    return bad("saved times with different numbers of layers are not supported");
                }
                steps.push((kstp, kper, totim));
            }
            if steps.len() == 1 {
                nlay += 1;
            }
            if steps.is_empty() || layer != offsets.len() - (steps.len() - 1) * nlay + 1 {
                return bad(format!("unexpected layer {layer} at time {totim}"));
            }
            offsets.push(c.at);
            c.take(product(&[nrow, ncol, 8])?)?;
        }
        if steps.len() * nlay != offsets.len() {
            return bad("truncated file: the last saved time is missing layers");
        }
        let (nrow, ncol) = plan.unwrap_or((0, 0));
        Ok(HeadFile {
            data,
            steps,
            shape: (nlay, nrow, ncol),
            offsets,
        })
    }

    fn cells_per_layer(&self) -> usize {
        self.shape.1 * self.shape.2
    }

    /// Fill `out` with saved times `first..`, as many as fit, layers in parallel.
    pub fn read(&self, first: usize, out: &mut [f64]) {
        let ncpl = self.cells_per_layer();
        if ncpl == 0 {
            return;
        }
        out.par_chunks_mut(ncpl)
            .zip(&self.offsets[first * self.shape.0..])
            .for_each(|(layer, &at)| {
                for (o, v) in layer.iter_mut().zip(doubles(&self.data[at..at + ncpl * 8])) {
                    *o = v;
                }
            });
    }

    /// Values at 0-based `nodes` (over all layers): one row per saved time.
    pub fn series(&self, nodes: &[usize]) -> Option<Vec<f64>> {
        let ncpl = self.cells_per_layer();
        if nodes.iter().any(|&n| n >= ncpl * self.shape.0) {
            return None;
        }
        let row = |step: usize| {
            nodes.iter().map(move |&n| {
                let at = self.offsets[step * self.shape.0 + n / ncpl] + n % ncpl * 8;
                f64::from_le_bytes(self.data[at..at + 8].try_into().unwrap())
            })
        };
        Some(
            (0..self.steps.len())
                .into_par_iter()
                .flat_map_iter(row)
                .collect(),
        )
    }
}

/// How a budget record stores its flows.
#[derive(Debug, Clone, PartialEq)]
pub enum BudgetLayout {
    /// One value per cell or connection.
    Dense,
    /// `(node, node2, q, aux...)` rows; holds the auxiliary names.
    List(Vec<String>),
}

#[derive(Debug, Clone, PartialEq)]
pub struct BudgetRecord {
    pub kstp: i32,
    pub kper: i32,
    pub totim: f64,
    pub text: String,
    /// The package that wrote it (`DRN_1`); empty for dense records.
    pub package: String,
    pub layout: BudgetLayout,
    /// Values or rows.
    pub len: usize,
    at: usize,
}

impl BudgetRecord {
    /// Bytes per value or row.
    pub fn stride(&self) -> usize {
        match &self.layout {
            BudgetLayout::Dense => 8,
            BudgetLayout::List(aux) => 16 + 8 * aux.len(),
        }
    }
}

/// A cell-by-cell budget file.
pub struct BudgetFile {
    data: Mmap,
    pub records: Vec<BudgetRecord>,
}

impl BudgetFile {
    pub fn open(path: &Path) -> Result<Self> {
        let data = map(path)?;
        let mut records = Vec::new();
        let mut c = Cursor { data: &data, at: 0 };
        while c.at < data.len() {
            let (kstp, kper, text) = (c.i4()?, c.i4()?, c.label()?);
            let (n1, n2, n3) = (c.size()?, c.size()?, c.i4()?.unsigned_abs() as usize);
            let method = c.i4()?;
            c.take(16)?; // delt, pertim
            let totim = c.f8()?;
            let mut record = BudgetRecord {
                kstp,
                kper,
                totim,
                text,
                package: String::new(),
                layout: BudgetLayout::Dense,
                len: 0,
                at: 0,
            };
            match method {
                1 => record.len = product(&[n1, n2, n3])?,
                6 => {
                    c.take(48)?; // this model, this package's model, the other model
                    record.package = c.label()?;
                    let naux = match c.size()? {
                        0 => {
                            return bad(format!(
                                "{}: a list record with no flow column",
                                record.text
                            ))
                        }
                        n => n - 1,
                    };
                    let aux = (0..naux).map(|_| c.label()).collect::<Result<_>>()?;
                    record.layout = BudgetLayout::List(aux);
                    record.len = c.size()?;
                }
                other => {
                    return bad(format!(
                        "{}: budget method {other} is not one MODFLOW 6 writes",
                        record.text
                    ))
                }
            }
            record.at = c.at;
            c.take(product(&[record.len, record.stride()])?)?;
            records.push(record);
        }
        Ok(BudgetFile { data, records })
    }

    /// The record's raw little-endian bytes: `len * stride()` of them.
    pub fn bytes(&self, record: &BudgetRecord) -> &[u8] {
        &self.data[record.at..record.at + record.len * record.stride()]
    }
}
