//! MODFLOW 6 text input: free-format arrays and the DISV geometry blocks.

use crate::error::{bad, map, Result};
use rayon::prelude::*;
use std::path::Path;

/// Bytes per parallel task: large enough that small files stay on one thread.
const CHUNK: usize = 1 << 20;

/// Split `data` into about `CHUNK`-sized pieces, each ending just after a byte `at` accepts.
fn split(data: &[u8], at: impl Fn(u8) -> bool) -> Vec<&[u8]> {
    let mut pieces = Vec::new();
    let mut rest = data;
    while rest.len() > CHUNK {
        match rest[CHUNK..].iter().position(|&b| at(b)) {
            Some(p) => {
                let (head, tail) = rest.split_at(CHUNK + p + 1);
                pieces.push(head);
                rest = tail;
            }
            None => break,
        }
    }
    pieces.push(rest);
    pieces
}

fn tokens(data: &[u8]) -> impl Iterator<Item = &[u8]> {
    data.split(|b| b.is_ascii_whitespace() || *b == b',')
        .filter(|t| !t.is_empty())
}

fn show(token: &[u8]) -> String {
    String::from_utf8_lossy(&token[..token.len().min(40)]).into_owned()
}

/// One real number, Fortran `D` exponents included.
fn real(token: &[u8]) -> Result<f64> {
    if let Ok(v) = fast_float2::parse(token) {
        return Ok(v);
    }
    let fixed: Vec<u8> = token
        .iter()
        .map(|b| if matches!(b, b'd' | b'D') { b'e' } else { *b })
        .collect();
    match fast_float2::parse(&fixed) {
        Ok(v) => Ok(v),
        Err(_) => bad(format!("not a number: {:?}", show(token))),
    }
}

fn integer(token: &[u8]) -> Result<i64> {
    match std::str::from_utf8(token).ok().and_then(|t| t.parse().ok()) {
        Some(v) => Ok(v),
        None => bad(format!("not an integer: {:?}", show(token))),
    }
}

/// A line's data: nothing after a comment mark.
fn data_of(line: &[u8]) -> &[u8] {
    let end = line.iter().enumerate().position(|(i, &b)| {
        b == b'#' || b == b'!' || (b == b'/' && line.get(i + 1) == Some(&b'/'))
    });
    line[..end.unwrap_or(line.len())].trim_ascii()
}

fn parse_all<T: Send>(data: &[u8], one: impl Fn(&[u8]) -> Result<T> + Sync) -> Result<Vec<T>> {
    let commented = memchr_any(data);
    let parts: Vec<Vec<T>> = split(data, |b| {
        if commented {
            b == b'\n'
        } else {
            b.is_ascii_whitespace()
        }
    })
    .into_par_iter()
    .map(|piece| {
        if commented {
            piece
                .split(|&b| b == b'\n')
                .flat_map(|line| tokens(data_of(line)))
                .map(&one)
                .collect()
        } else {
            tokens(piece).map(&one).collect()
        }
    })
    .collect::<Result<_>>()?;
    let mut out = Vec::with_capacity(parts.iter().map(Vec::len).sum());
    for part in parts {
        out.extend(part);
    }
    Ok(out)
}

fn memchr_any(data: &[u8]) -> bool {
    data.par_chunks(CHUNK)
        .any(|c| c.iter().any(|b| matches!(b, b'#' | b'!' | b'/')))
}

/// Every number of an `OPEN/CLOSE` text array, in file order.
pub fn read_reals(path: &Path) -> Result<Vec<f64>> {
    parse_all(&map(path)?, real)
}

/// Every integer of an `OPEN/CLOSE` text array, in file order.
pub fn read_integers(path: &Path) -> Result<Vec<i64>> {
    parse_all(&map(path)?, integer)
}

/// A DISV grid in plan view. Cell `i`'s vertices are `iverts[offsets[i]..offsets[i + 1]]`, 0-based.
#[derive(Debug, Clone, PartialEq)]
pub struct PlanGrid {
    pub vertices: Vec<[f64; 2]>,
    pub centers: Vec<[f64; 2]>,
    pub offsets: Vec<usize>,
    pub iverts: Vec<usize>,
}

/// The lines between `BEGIN name` and `END`.
fn block<'a>(data: &'a [u8], name: &str) -> Result<&'a [u8]> {
    let mut start = None;
    let mut at = 0;
    for line in data.split_inclusive(|&b| b == b'\n') {
        // Block marks start with a letter; data lines are skipped on their first byte.
        let text = line.trim_ascii_start();
        if matches!(text.first(), Some(b'b' | b'B' | b'e' | b'E')) {
            let mut words = tokens(data_of(text));
            let (word, block_name) = (words.next().unwrap_or(b""), words.next().unwrap_or(b""));
            if word.eq_ignore_ascii_case(b"begin")
                && block_name.eq_ignore_ascii_case(name.as_bytes())
            {
                start = Some(at + line.len());
            } else if word.eq_ignore_ascii_case(b"end") {
                if let Some(start) = start {
                    return Ok(&data[start..at]);
                }
            }
        }
        at += line.len();
    }
    bad(format!("no complete {name} block"))
}

/// Parse a block's data lines in parallel, keeping their order.
fn rows<T: Send>(block: &[u8], one: impl Fn(&[u8]) -> Result<T> + Sync) -> Result<Vec<T>> {
    let parts: Vec<Vec<T>> = split(block, |b| b == b'\n')
        .into_par_iter()
        .map(|piece| {
            piece
                .split(|&b| b == b'\n')
                .map(data_of)
                .filter(|l| !l.is_empty())
                .map(&one)
                .collect()
        })
        .collect::<Result<_>>()?;
    Ok(parts.into_iter().flatten().collect())
}

/// Put rows numbered 1..=n in order; a repeated or missing number is an error.
fn by_number<T>(rows: Vec<(i64, T)>, what: &str) -> Result<Vec<T>> {
    let n = rows.len();
    let mut out: Vec<Option<T>> = std::iter::repeat_with(|| None).take(n).collect();
    for (number, row) in rows {
        match usize::try_from(number - 1)
            .ok()
            .and_then(|i| out.get_mut(i))
        {
            Some(slot @ None) => *slot = Some(row),
            _ => return bad(format!("{what} {number} is repeated or outside 1..={n}")),
        }
    }
    Ok(out.into_iter().flatten().collect())
}

/// Read the `VERTICES` and `CELL2D` blocks of a DISV package file.
pub fn read_disv(path: &Path) -> Result<PlanGrid> {
    let data = map(path)?;
    let vertices = rows(block(&data, "VERTICES")?, |line| {
        let mut t = tokens(line);
        match (t.next(), t.next(), t.next()) {
            (Some(iv), Some(x), Some(y)) => Ok((integer(iv)?, [real(x)?, real(y)?])),
            _ => bad(format!("short VERTICES line: {:?}", show(line))),
        }
    })?;
    let vertices = by_number(vertices, "vertex")?;
    let nvert = vertices.len() as i64;
    let cells = rows(block(&data, "CELL2D")?, |line| {
        let mut t = tokens(line);
        let (Some(id), Some(x), Some(y), Some(n)) = (t.next(), t.next(), t.next(), t.next()) else {
            return bad(format!("short CELL2D line: {:?}", show(line)));
        };
        let ring = t
            .map(|v| match integer(v)? {
                v if (1..=nvert).contains(&v) => Ok(v as usize - 1),
                v => bad(format!(
                    "cell {} uses vertex {v}, outside 1..={nvert}",
                    show(id)
                )),
            })
            .collect::<Result<Vec<_>>>()?;
        if ring.len() as i64 != integer(n)? {
            return bad(format!(
                "cell {} declares {} vertices and lists {}",
                show(id),
                show(n),
                ring.len()
            ));
        }
        Ok((integer(id)?, ([real(x)?, real(y)?], ring)))
    })?;
    let cells = by_number(cells, "cell")?;
    let mut grid = PlanGrid {
        vertices,
        centers: Vec::with_capacity(cells.len()),
        offsets: vec![0],
        iverts: Vec::new(),
    };
    for (center, ring) in cells {
        grid.centers.push(center);
        grid.iverts.extend(ring);
        grid.offsets.push(grid.iverts.len());
    }
    Ok(grid)
}
