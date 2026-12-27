use std::fmt;

/// What went wrong reading a file, with where it happened.
#[derive(Debug)]
pub enum Error {
    Io(String, std::io::Error),
    Format(String),
}

pub type Result<T> = std::result::Result<T, Error>;

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(path, e) => write!(f, "{path}: {e}"),
            Error::Format(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for Error {}

pub(crate) fn bad<T>(message: impl Into<String>) -> Result<T> {
    Err(Error::Format(message.into()))
}

/// Map a file read-only. An empty file cannot be mapped, so it is an error here.
pub(crate) fn map(path: &std::path::Path) -> Result<memmap2::Mmap> {
    let io = |e| Error::Io(path.display().to_string(), e);
    let file = std::fs::File::open(path).map_err(io)?;
    // SAFETY: read-only map; like every mmap reader, assumes nobody truncates the file meanwhile.
    unsafe { memmap2::Mmap::map(&file) }.map_err(io)
}
