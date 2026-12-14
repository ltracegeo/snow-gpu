"""
Slab-parallel SNOW pore partitioning on one or more GPUs.

Pass 1 (per slab, parallel): distance transform -> peaks -> the voxel data
                             SNOW's peak trimming needs (small, sparse).
Host:                        trim saddle points + nearby peaks (PoreSpy rules),
                             give every marker a global id.
Pass 2 (per slab, parallel): distance transform -> watershed -> write the slab
                             interior to the output.

Marker ids are global, so slabs need no stitching as long as the halo is
larger than the biggest pore (rule of thumb: halo >= 1.5 x max distance).
Input and output can be NumPy arrays, np.memmap, zarr or tifffile memmaps:
only one slab (+halo) per GPU is in memory at a time.
"""
from __future__ import annotations

import logging
import math
import queue
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from .markers import distance_transform, flat_axes, merge_slab_data, slab_peak_data, snow_markers
from .watershed import (FINE_LEVELS, flood_frontier, flood_frontier_cuda,
                        quantize_affine, watershed_levels, watershed_levels_cuda)

log = logging.getLogger("snow_gpu")


def _host(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


def _default_pore(a):
    return a != 0


@dataclass
class Result:
    labels: object                 # output array (same object as ``out``)
    peak_coords: np.ndarray        # (M, 3) z, y, x (2D image: (M, 2) y, x): centroid of pore i+1's marker
    inscribed_radius: np.ndarray   # (M,) distance-transform value at the marker
    volume: np.ndarray             # (M,) voxels per pore
    max_dt: float
    stats: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)


class _Devices:
    """Runs jobs with at most one job per device at a time."""

    def __init__(self, backend, devices):
        self.backend = backend
        if backend == "cuda":
            import cupy as cp
            self.cp = cp
            if devices is None:
                devices = list(range(cp.cuda.runtime.getDeviceCount()))
        elif backend == "numpy":
            devices = [None]
        else:
            raise ValueError("backend must be 'cuda' or 'numpy'")
        self.devices = list(devices)
        self._free = queue.Queue()
        for d in self.devices:
            self._free.put(d)

    def map(self, fn, jobs):
        def run(job):
            dev = self._free.get()
            try:
                if self.backend == "cuda":
                    with self.cp.cuda.Device(dev):
                        try:
                            return fn(job, self.cp)
                        finally:
                            self.cp.get_default_memory_pool().free_all_blocks()
                return fn(job, np)
            finally:
                self._free.put(dev)

        with ThreadPoolExecutor(max_workers=len(self.devices)) as ex:
            return list(ex.map(run, jobs))


class _PlaneAsVolume:
    """A 2D (y, x) array seen as the (y, 1, x) volume ``segment`` processes, so the slabs split it
    along y. Only slicing along the first axis is supported, which is all ``segment`` does."""

    def __init__(self, array):
        self.array = array
        self.shape = (int(array.shape[0]), 1, int(array.shape[1]))
        self.ndim = 3

    def __getitem__(self, rows):
        return np.asarray(self.array[rows])[:, None, :]

    def __setitem__(self, rows, value):
        self.array[rows] = np.asarray(value)[:, 0, :]


def slab_bounds(nz, n_slabs, halo):
    b = np.linspace(0, nz, n_slabs + 1).astype(int)
    return [(int(b[k]), int(b[k + 1]), max(int(b[k]) - halo, 0),
             min(int(b[k + 1]) + halo, nz)) for k in range(n_slabs)]


def segment(volume, out=None, *, pore_fn=_default_pore, n_slabs=None,
            halo=48, r_max=4, sigma=0.4, method="frontier", n_levels=256,
            backend="cuda", devices=None, edt_tile=None) -> Result:
    """Partition the pore space of ``volume`` into pores with SNOW.

    volume  : 3D array-like (z, y, x), or 2D (y, x). ``pore_fn(slab)`` -> bool pore
              mask; default treats nonzero voxels as pore.
    out     : writable int32 array-like of the same shape (default: in RAM).
    n_slabs : number of z-slabs (y-slabs for a 2D image; default: number of
              devices). More slabs than GPUs is fine; use it when a slab does not
              fit in GPU memory.

    A 2D image gives the same partition as PoreSpy's 2D SNOW (2D blur, disk-shaped
    max filter, 8-connected peak clusters, 4-connected watershed); its
    ``peak_coords`` are (y, x).
    halo    : slab overlap in voxels; must exceed the largest pore.
    method  : 'frontier' (fast, default) or 'sweep' (original kernel).
    n_levels: grey levels for method='sweep' ('frontier' uses 255 coarse
              levels with 16-bit tie-breaking).
    backend : 'cuda' (CuPy) or 'numpy' (CPU, for testing).
    edt_tile: tiling of the distance transform. None (default): automatic, tiles
              only when CuPy's padded cube of a slab does not fit in the free GPU
              memory (see ``edt``); 0: never; an integer: tiles of that size.
              The result is identical in every case.
    """
    is_2d = len(volume.shape) == 2
    if is_2d:
        if out is None:
            out = np.zeros(tuple(int(s) for s in volume.shape), dtype=np.int32)
        labels_2d = out
        volume, out = _PlaneAsVolume(volume), _PlaneAsVolume(out)
    nz = volume.shape[0]
    shape = tuple(int(s) for s in volume.shape)
    min_halo = int(r_max + math.ceil(4 * sigma) + 2)
    if halo < min_halo:
        raise ValueError(f"halo must be >= {min_halo} for r_max={r_max}, sigma={sigma}")
    devs = _Devices(backend, devices)
    n_slabs = max(1, min(n_slabs or len(devs.devices), nz))
    bounds = slab_bounds(nz, n_slabs, halo)
    if out is None:
        out = np.zeros(shape, dtype=np.int32)
    timings = {}

    def load(b, xp):
        _, _, a0, a1 = b
        slab = xp.asarray(np.ascontiguousarray(volume[a0:a1]))
        return xp.ascontiguousarray(xp.asarray(pore_fn(slab), dtype=bool))

    # ---- pass 1: peaks and trimming data ---------------------------------
    def pass1(b, xp):
        z0, z1, a0, a1 = b
        return slab_peak_data(load(b, xp), z0 - a0, z1 - a0, a0, shape, r_max, sigma, xp,
                              edt_tile=edt_tile)

    t = time.perf_counter()
    data = merge_slab_data(devs.map(pass1, bounds))
    max_dt = data["max_dt"]
    edt_stats = {"slabs": n_slabs, "edt_tiles": data["edt_tiles"], "edt_retries": data["edt_retries"]}
    timings["pass1_peaks"] = time.perf_counter() - t

    t = time.perf_counter()
    mlin, mid, crds, L, stats = snow_markers(data, shape)
    stats.update(edt_stats)
    del data
    n_pores = len(crds)
    timings["trim_peaks"] = time.perf_counter() - t
    log.info("SNOW peaks: %d peak voxels -> %d after saddle trimming -> %d markers; "
             "max dt %.1f", stats["peak_voxels"], stats["after_saddle_voxels"],
             n_pores, max_dt)
    if n_slabs > 1 and halo < 1.5 * max_dt:
        log.warning("halo=%d is small for max distance %.1f; use >= %d to match a "
                    "single-volume run", halo, max_dt, int(np.ceil(1.5 * max_dt)))

    lo, hi = -max_dt, 0.0  # watershed on -dt, same scale for every slab
    plane = shape[1] * shape[2]

    # ---- pass 2: watershed -------------------------------------------------
    def pass2(b, xp):
        z0, z1, a0, a1 = b
        pore = load(b, xp)
        dt = distance_transform(pore, xp, flat_axes(shape), tile=edt_tile)
        sel = (mlin >= a0 * plane) & (mlin < a1 * plane)
        lab = xp.zeros(pore.shape, dtype=xp.int32)
        if sel.any():
            lab.ravel()[xp.asarray(mlin[sel] - a0 * plane)] = xp.asarray(mid[sel])
        if method == "frontier":
            scale = (FINE_LEVELS - 1) / max(hi - lo, 1e-12)
            # levels of -dt computed from dt directly (no negated copy)
            fine = quantize_affine(dt, pore, FINE_LEVELS, -lo * scale, -scale, xp,
                                   dtype=xp.uint16)
            del dt, pore
            if xp is np:
                flood_frontier(fine, lab)
            else:
                flood_frontier_cuda(fine, lab)
            del fine
        elif method == "sweep":
            neg = -dt
            del dt
            if xp is np:
                lab = watershed_levels(neg, lab, pore, n_levels, xp=np, check_every=1,
                                       lo=lo, hi=hi)
            else:
                lab = watershed_levels_cuda(neg, lab, pore, n_levels, lo=lo, hi=hi)
        else:
            raise ValueError("method must be 'frontier' or 'sweep'")
        core = lab[z0 - a0: z1 - a0]
        vol = xp.bincount(core.ravel(), minlength=n_pores + 1)
        out[z0:z1] = _host(core)
        return _host(vol)

    t = time.perf_counter()
    vols = devs.map(pass2, bounds)
    volume_per_pore = np.sum(vols, axis=0)[1:] if vols else np.zeros(0, np.int64)
    timings["pass2_watershed"] = time.perf_counter() - t

    if is_2d:
        return Result(labels_2d, crds[:, [0, 2]], L, volume_per_pore, max_dt, stats, timings)
    return Result(out, crds, L, volume_per_pore, max_dt, stats, timings)
