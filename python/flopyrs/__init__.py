"""Fast, multicore readers and grid intersection for MODFLOW 6 files."""
from ._core import read_disv, read_integers, read_reals

__all__ = ["read_disv", "read_integers", "read_reals"]
