"""Open large volumes lazily (memory-mapped) and create memory-mapped outputs."""
from pathlib import Path

import numpy as np


def _ext(path):
    p = str(path).lower().rstrip("/")
    for e in (".ome.tif", ".tiff", ".tif", ".npy", ".zarr", ".raw", ".bin"):
        if p.endswith(e):
            return e
    return Path(p).suffix


def open_volume(path, shape=None, dtype=None):
    """Open a 3D volume without reading it all into RAM when possible.

    .npy  -> np.load(mmap_mode='r')
    .tif  -> tifffile.memmap (falls back to imread for compressed TIFFs)
    .zarr -> zarr.open
    .raw/.bin -> np.memmap (needs shape=(z, y, x) and dtype)
    """
    e = _ext(path)
    if e == ".npy":
        return np.load(path, mmap_mode="r")
    if e in (".tif", ".tiff", ".ome.tif"):
        import tifffile
        try:
            return tifffile.memmap(path, mode="r")
        except Exception:  # compressed or tiled: must decode into RAM
            return tifffile.imread(path)
    if e == ".zarr":
        import zarr
        return zarr.open(path, mode="r")
    if e in (".raw", ".bin"):
        if shape is None or dtype is None:
            raise ValueError("raw volumes need --shape Z,Y,X and --dtype")
        return np.memmap(path, mode="r", dtype=dtype, shape=tuple(shape))
    raise ValueError(f"unsupported input format: {path}")


def create_output(path, shape, dtype=np.int32):
    """Create a writable, memory-mapped (or chunked) output array."""
    e = _ext(path)
    if e == ".npy":
        return np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=tuple(shape))
    if e in (".tif", ".tiff"):
        import tifffile
        return tifffile.memmap(path, shape=tuple(shape), dtype=dtype, bigtiff=True)
    if e == ".zarr":
        import zarr
        chunks = (min(64, shape[0]), min(512, shape[1]), min(512, shape[2]))
        return zarr.open(path, mode="w", shape=tuple(shape), dtype=dtype, chunks=chunks)
    raise ValueError(f"unsupported output format: {path}")
