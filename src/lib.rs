//! Fast, multicore readers and grid intersection for MODFLOW 6 files.
//!
//! FloPy is the reference: `tests/` compares every result with it.

pub mod binary;
pub mod error;
pub mod grid;
pub mod text;

#[cfg(feature = "python")]
mod python;
