"""Euclidean distance transform in tiles, so its GPU memory follows the tile size.

CuPy's ``distance_transform_edt`` pads its input to a cube (3D) or a square (2D) whose side is the
largest side of the input, rounded up to a multiple of 32 (see ``padded_bytes`` for its memory). A
thin slab of a wide volume is therefore about as expensive as the whole cube, and beyond 1024
voxels per side (3D) the cube costs twice as much per voxel. When the cube does not fit in the free GPU memory, the
array is transformed in tiles instead, each with a border of ``halo`` voxels, and the core of each
tile is copied into the result.

Why tiles give exactly the whole-array result: the edge of a tile only hides background (solid)
voxels, as the array edge does for the whole transform, so a tile can only over-estimate a
distance. A core voxel whose true distance is at most ``halo`` has its nearest solid voxel inside
the tile and its border, so the tile gives that exact distance. Hence, if no core value exceeds
``halo``, the whole core is exact. Otherwise the tile is computed again with a border larger than
its largest core value m: the true distances there are at most m, so the second result is exact.
"""
import math

import numpy as np

# CuPy pads each side to a multiple of this
EDT_BLOCK = 32
# Bytes per padded voxel of each of CuPy's two buffers of encoded coordinates: 32-bit integers up to this side (3D: one
# int32 per voxel; 2D: a pair of int16), 64-bit integers (3D) or a pair of int32 (2D) beyond
_ENCODED_SMALL_MAX_SIDE = {3: 1024, 2: 32768}
_ENCODED_BYTES = {"small": 4, "large": 8}
# Bytes per voxel of the input: the float32 result
_RESULT_BYTES = 4
# Default border of the tiles, in voxels; tiles whose distances exceed it are computed again
EDT_HALO = 32
# Smallest tile core, in voxels: below it the GPU memory is considered too small
MIN_EDT_TILE = 128
# Fraction of the free GPU memory the transform may take
EDT_MEMORY_FRACTION = 0.8


def _whole(pore, xp):
    """The distance transform of a whole array, float32."""
    if xp is np:
        import scipy.ndimage as ndi

        return ndi.distance_transform_edt(pore).astype(np.float32)
    import cupyx.scipy.ndimage as ndi

    try:  # recent CuPy: avoid a float64 temporary
        return ndi.distance_transform_edt(pore, float64_distances=False)
    except TypeError:
        return ndi.distance_transform_edt(pore).astype(xp.float32)


def padded_bytes(shape):
    """GPU memory CuPy's ``distance_transform_edt`` allocates for an array of this shape (input excluded).

    From its code (``cupyx/scipy/ndimage/_pba_3d.py`` and ``_pba_2d.py``, CuPy 13 and 14), per voxel
    of the padded cube or square: a padded copy of the input (1 byte, only when it pads) and two
    buffers of encoded coordinates (4 bytes each up to a side of 1024 in 3D or 32768 in 2D, 8 bytes
    beyond); plus the float32 result, 4 bytes per voxel of the input. Measured: 12.0 GiB for 1024^3,
    9.6 GiB for 160 x 1024 x 1024; 748 MiB for 8000^2 (732 MiB by this count).
    """
    ndim = len(shape)
    side = math.ceil(max(shape) / EDT_BLOCK) * EDT_BLOCK
    pads = tuple(shape) != (side,) * ndim
    # 3D decides on the padded side, 2D on the largest side of the input
    deciding_side = side if ndim == 3 else max(shape)
    encoded = _ENCODED_BYTES["small" if deciding_side <= _ENCODED_SMALL_MAX_SIDE[ndim] else "large"]
    return side**ndim * ((1 if pads else 0) + 2 * encoded) + math.prod(shape) * _RESULT_BYTES


def tile_bytes(shape):
    """GPU memory of one tile: the contiguous copy of its input (1 byte per voxel) and CuPy's transform."""
    return math.prod(shape) + padded_bytes(shape)


def largest_tile(ndim, budget, halo):
    """Largest tile core (a multiple of EDT_BLOCK) whose tile with its border fits in ``budget``
    bytes; 0 if none does."""
    # Start above the largest possible side (a cube tile costs at least 12 bytes per voxel) and step down: the root is
    # only an estimate, and the cost per voxel doubles beyond 1024 voxels per side in 3D
    side = int((budget / 12) ** (1 / ndim)) + EDT_BLOCK
    core = (side - 2 * halo) // EDT_BLOCK * EDT_BLOCK
    while core > 0 and tile_bytes((core + 2 * halo,) * ndim) > budget:
        core -= EDT_BLOCK
    return max(core, 0)


def free_gpu_bytes():
    """Free memory of the current device, counting the blocks CuPy's pool holds but does not use."""
    import cupy as cp

    return cp.cuda.runtime.memGetInfo()[0] + cp.get_default_memory_pool().free_bytes()


def _tile_boxes(shape, core):
    """Core boxes (tuples of (start, stop)) covering the array."""
    ranges = [[(s, min(s + core, n)) for s in range(0, n, core)] for n in shape]
    boxes = [()]
    for axis_ranges in ranges:
        boxes = [box + (r,) for box in boxes for r in axis_ranges]
    return boxes


def _transform_box(pore, out, box, halo, xp, budget, stats):
    """Exact distances of the core ``box`` of ``pore`` into ``out``, in sub-tiles that fit ``budget``
    (None: the box at once), computing a sub-tile again with a wider border when needed."""
    ndim = pore.ndim
    sizes = [stop - start for start, stop in box]
    core = max(sizes) if budget is None else largest_tile(ndim, budget, halo)
    if core < 1:
        raise MemoryError(f"Not enough GPU memory for a distance transform tile with a border of {halo} voxels")
    for sub in _tile_boxes(sizes, core):
        sub = tuple((box[a][0] + s0, box[a][0] + s1) for a, (s0, s1) in enumerate(sub))
        region = tuple((max(s0 - halo, 0), min(s1 + halo, n)) for (s0, s1), n in zip(sub, pore.shape))
        tile = xp.ascontiguousarray(pore[tuple(slice(r0, r1) for r0, r1 in region)])
        dt = _whole(tile, xp)
        del tile
        core_dt = dt[tuple(slice(s0 - r0, s1 - r0) for (s0, s1), (r0, _) in zip(sub, region))]
        stats["tiles"] += 1
        whole_array = all(r0 == 0 and r1 == n for (r0, r1), n in zip(region, pore.shape))
        largest = float(core_dt.max()) if core_dt.size else 0.0
        if not whole_array and largest > halo:
            # A nearest solid voxel may lie beyond the border: again, with a border wider than any
            # distance found, which makes the result exact (see the module docstring)
            del core_dt, dt
            stats["retries"] += 1
            wider = int(math.ceil(largest)) + 2
            _transform_box(pore, out, sub, wider, xp, None if budget is None else budget, stats)
            continue
        out[tuple(slice(s0, s1) for s0, s1 in sub)] = core_dt
        del core_dt, dt


def distance_transform_tiled(pore, xp, tile=None, halo=EDT_HALO, stats=None, free_bytes=None):
    """Euclidean distance from each nonzero voxel of ``pore`` to the nearest zero voxel (float32),
    identical to the whole-array transform.

    tile : None (automatic): the whole array at once when its padded cube fits in the free GPU
           memory (always with NumPy), tiles that fit otherwise. 0: always the whole array. An
           integer: tiles with cores of that size (e.g. for tests).
    halo : border of the tiles, in voxels.
    stats: dict whose "tiles" and "retries" counts are increased (0 tiles: no tiling).
    free_bytes: memory to plan the automatic tiling for, instead of the free GPU memory (tests).

    Raises MemoryError when even a tile of MIN_EDT_TILE voxels does not fit in the GPU memory.
    """
    stats = stats if stats is not None else {}
    stats.setdefault("tiles", 0)
    stats.setdefault("retries", 0)
    budget = None
    if tile is None:
        if xp is np and free_bytes is None:
            return _whole(pore, xp)  # SciPy does not pad
        free = free_bytes if free_bytes is not None else free_gpu_bytes()
        if padded_bytes(pore.shape) <= free * EDT_MEMORY_FRACTION:
            return _whole(pore, xp)
        out = xp.empty(pore.shape, dtype=xp.float32)
        free = free_bytes - out.nbytes if free_bytes is not None else free_gpu_bytes()
        budget = free * EDT_MEMORY_FRACTION
        if largest_tile(pore.ndim, budget, halo) < min(MIN_EDT_TILE, max(pore.shape)):
            raise MemoryError(
                f"Not enough GPU memory for a distance transform tile of {MIN_EDT_TILE} voxels "
                f"({budget / 2**30:.1f} GiB available)"
            )
        tile = largest_tile(pore.ndim, budget, halo)
    elif tile == 0 or all(n <= tile for n in pore.shape):
        return _whole(pore, xp)
    else:
        out = xp.empty(pore.shape, dtype=xp.float32)
    for sub in _tile_boxes(pore.shape, tile):
        _transform_box(pore, out, sub, halo, xp, budget, stats)
    return out
