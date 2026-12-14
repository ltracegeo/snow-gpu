"""GPU tests: run on a GPU machine first (`pytest -m gpu -v`)."""
import numpy as np
import pytest
from scipy import ndimage as ndi

from conftest import HAS_GPU, blob_rock, blob_rock_2d
from snow_gpu import (segment, watershed_frontier, watershed_frontier_cuda,
                         watershed_levels, watershed_levels_cuda)
from snow_gpu.markers import merge_slab_data, slab_peak_data

pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif(not HAS_GPU, reason="needs CuPy and a CUDA GPU")]


def _inputs(pore):
    dt = ndi.distance_transform_edt(pore).astype(np.float32)
    pk = ndi.maximum_filter(dt, size=7) == dt
    m = np.zeros(pore.shape, np.int32)
    sel = pk & pore
    m[sel] = np.arange(1, sel.sum() + 1)
    return dt, m


def test_frontier_cuda_identical_to_numpy(blobs):
    import cupy as cp
    dt, m = _inputs(blobs)
    lo = -float(dt.max())
    want = watershed_frontier(-dt, m, blobs, lo=lo, hi=0.0)
    got = watershed_frontier_cuda(cp.asarray(-dt), cp.asarray(m), cp.asarray(blobs),
                                  lo=lo, hi=0.0).get()
    np.testing.assert_array_equal(got, want)


def test_sweep_cuda_identical_to_numpy(rock):
    import cupy as cp
    dt, m = _inputs(rock)
    want = watershed_levels(-dt, m, rock, 256, xp=np, check_every=1)
    got = watershed_levels_cuda(cp.asarray(-dt), cp.asarray(m), cp.asarray(rock), 256).get()
    np.testing.assert_array_equal(got, want)


def test_peak_data_gpu_vs_cpu(blobs):
    import cupy as cp
    shape = blobs.shape
    cpu = slab_peak_data(blobs, 0, shape[0], 0, shape, xp=np)
    gpu = slab_peak_data(cp.asarray(blobs), 0, shape[0], 0, shape, xp=cp)
    # GPU Gaussian filter may round differently in the last bit, which can flip
    # an exact tie between neighbouring peak voxels; allow a tiny difference
    a, b = set(cpu["peak_lin"].tolist()), set(gpu["peak_lin"].tolist())
    assert len(a ^ b) <= max(2, 0.005 * len(a)), len(a ^ b)


def test_gpu_pipeline_vs_cpu_pipeline(blobs):
    cpu = segment(blobs, backend="numpy", n_slabs=1)
    gpu = segment(blobs, backend="cuda", n_slabs=1)
    assert abs(len(cpu.peak_coords) - len(gpu.peak_coords)) <= max(2, 0.005 * len(cpu.peak_coords))
    if len(cpu.peak_coords) == len(gpu.peak_coords):
        assert (cpu.labels[blobs] == gpu.labels[blobs]).mean() > 0.99


def test_multi_gpu_slabs_equal_single():
    import cupy as cp
    if cp.cuda.runtime.getDeviceCount() < 2:
        pytest.skip("needs 2+ GPUs")
    pore = blob_rock(n=192, seed=1)
    one = segment(pore, backend="cuda", n_slabs=1)
    many = segment(pore, backend="cuda", n_slabs=8, halo=48)  # more slabs than GPUs
    np.testing.assert_array_equal(one.labels, many.labels)


def test_2d_gpu_pipeline_vs_cpu_pipeline():
    pore = blob_rock_2d(n=512, seed=2)
    cpu = segment(pore, backend="numpy", n_slabs=1)
    gpu = segment(pore, backend="cuda", n_slabs=1)
    assert gpu.labels.shape == pore.shape
    assert abs(len(cpu.peak_coords) - len(gpu.peak_coords)) <= max(2, 0.005 * len(cpu.peak_coords))
    if len(cpu.peak_coords) == len(gpu.peak_coords):
        assert (cpu.labels[pore] == gpu.labels[pore]).mean() > 0.99


def test_2d_gpu_slabs_equal_single():
    pore = blob_rock_2d(n=512, seed=3)
    one = segment(pore, backend="cuda", n_slabs=1)
    many = segment(pore, backend="cuda", n_slabs=4, halo=48)
    np.testing.assert_array_equal(one.labels, many.labels)


# Tiled distance transform (see edt.py): same values as CuPy's whole-array transform, less memory


def test_tiled_edt_gpu_identical_to_whole():
    import cupy as cp
    from snow_gpu.edt import distance_transform_tiled
    pore = cp.asarray(blob_rock(n=192, seed=4))
    whole = distance_transform_tiled(pore, cp, tile=0)
    stats = {}
    tiled = distance_transform_tiled(pore, cp, tile=64, halo=16, stats=stats)
    cp.testing.assert_array_equal(tiled, whole)
    assert stats["tiles"] > 1


def test_tiled_edt_gpu_identical_to_whole_2d():
    import cupy as cp
    from snow_gpu.edt import distance_transform_tiled
    pore = cp.asarray(blob_rock_2d(n=1500, seed=4))
    cp.testing.assert_array_equal(distance_transform_tiled(pore, cp, tile=256, halo=16),
                                  distance_transform_tiled(pore, cp, tile=0))


def test_gpu_pipeline_with_tiles_equals_without():
    pore = blob_rock(n=192, seed=4)
    whole = segment(pore, backend="cuda", n_slabs=1, edt_tile=0)
    tiled = segment(pore, backend="cuda", n_slabs=1, edt_tile=64)
    np.testing.assert_array_equal(whole.labels, tiled.labels)
    assert tiled.stats["edt_tiles"] > 0


def test_tiled_edt_uses_less_gpu_memory_on_a_slab():
    import cupy as cp
    from snow_gpu.edt import distance_transform_tiled

    class PoolPeak(cp.cuda.MemoryHook):
        name = "PoolPeak"

        def __init__(self):
            self.current = self.peak = 0

        def malloc_postprocess(self, **kwargs):
            self.current += kwargs["mem_size"]
            self.peak = max(self.peak, self.current)

        def free_postprocess(self, **kwargs):
            self.current -= kwargs["mem_size"]

    pore = cp.asarray(np.tile(blob_rock_2d(n=768, seed=4), (64, 1, 1)))  # a 64 x 768 x 768 slab
    peaks = {}
    for tile in (0, 128):
        cp.get_default_memory_pool().free_all_blocks()
        with PoolPeak() as hook:
            distance_transform_tiled(pore, cp, tile=tile, halo=16)
        peaks[tile] = hook.peak
    # whole: CuPy pads the slab to 768^3; tiled: the 64 x 768 x 768 output plus one tile
    assert peaks[128] < peaks[0] / 4
