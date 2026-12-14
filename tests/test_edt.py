"""Tiled distance transform: identical to the whole-array transform (CPU; see test_gpu.py for CuPy)."""
import numpy as np
import pytest
from scipy import ndimage as ndi

from conftest import blob_rock, blob_rock_2d
from snow_gpu import edt, segment
from snow_gpu.edt import distance_transform_tiled


def _whole(pore):
    return ndi.distance_transform_edt(pore).astype(np.float32)


@pytest.mark.parametrize("tile, halo", [(16, 4), (24, 8), (40, 32)])
def test_tiles_equal_the_whole_transform_3d(blobs, tile, halo):
    stats = {}
    got = distance_transform_tiled(blobs, np, tile=tile, halo=halo, stats=stats)
    np.testing.assert_array_equal(got, _whole(blobs))
    assert stats["tiles"] >= (96 // tile) ** 3


@pytest.mark.parametrize("tile", [32, 50])
def test_tiles_equal_the_whole_transform_2d(blobs2d, tile):
    np.testing.assert_array_equal(distance_transform_tiled(blobs2d, np, tile=tile, halo=6), _whole(blobs2d))


def test_odd_shapes_and_edge_tiles():
    # sides that are not multiples of the tile: the last tiles are cut by the volume edge
    pore = blob_rock(n=70, seed=3)[:61, :70, :37]
    np.testing.assert_array_equal(distance_transform_tiled(pore, np, tile=16, halo=4), _whole(pore))


def test_pores_wider_than_the_border_are_computed_again():
    # one large spherical pore: its centre is far from any solid voxel, beyond the border
    zz, yy, xx = np.indices((80, 80, 80))
    pore = (zz - 40) ** 2 + (yy - 40) ** 2 + (xx - 40) ** 2 < 30**2
    stats = {}
    got = distance_transform_tiled(pore, np, tile=16, halo=4, stats=stats)
    np.testing.assert_array_equal(got, _whole(pore))
    assert stats["retries"] > 0


def test_no_solid_voxel_at_all():
    # the whole-array transform has no solid voxel to measure from either
    pore = np.ones((40, 40, 40), bool)
    np.testing.assert_array_equal(distance_transform_tiled(pore, np, tile=16, halo=4), _whole(pore))


def test_small_arrays_and_tile_0_are_not_tiled(blobs):
    stats = {}
    distance_transform_tiled(blobs, np, tile=0, stats=stats)
    distance_transform_tiled(blobs, np, tile=500, stats=stats)
    distance_transform_tiled(blobs, np, stats=stats)  # automatic: NumPy needs no tiling
    assert stats == {"tiles": 0, "retries": 0}


def test_largest_tile_fits_the_budget():
    budget = edt.tile_bytes((512, 512, 512))
    core = edt.largest_tile(3, budget, halo=32)
    assert core % edt.EDT_BLOCK == 0
    assert edt.tile_bytes((core + 64,) * 3) <= budget
    assert edt.tile_bytes((core + 64 + edt.EDT_BLOCK,) * 3) > budget
    assert edt.largest_tile(3, 1, halo=32) == 0


def test_padded_bytes_matches_the_measured_memory():
    gib, mib = 2**30, 2**20
    assert edt.padded_bytes((1024, 1024, 1024)) == 12 * gib  # measured 12.0 GiB
    # a thin slab is padded to the cube of its largest side: measured 9.6 GiB
    assert edt.padded_bytes((160, 1024, 1024)) == pytest.approx(9.62 * gib, rel=0.02)
    assert edt.padded_bytes((8000, 8000)) == pytest.approx(748 * mib, rel=0.03)  # measured 748 MiB
    assert edt.padded_bytes((2200, 8000)) == pytest.approx(632 * mib, rel=0.03)  # measured 632 MiB


def test_padded_bytes_doubles_beyond_1024_voxels_per_side():
    # CuPy encodes the coordinates in 64-bit integers there: 1200^3 needs ~35 GiB, not 12 bytes per voxel (~19 GiB)
    assert edt.padded_bytes((1200, 1200, 1200)) > 1.7 * 12 * 1200**3
    assert edt.padded_bytes((1024, 1024, 1024)) == 12 * 1024**3


def test_largest_tile_accounts_for_the_wider_encoding():
    # With room for a 1600^3 cube at 12 bytes per voxel, the tile cannot be that large: beyond 1024 it costs more
    budget = 12 * 1600**3
    core = edt.largest_tile(3, budget, halo=32)
    assert edt.tile_bytes((core + 64,) * 3) <= budget
    assert core + 64 < 1600


@pytest.mark.parametrize("make", [lambda: blob_rock(n=64, seed=5), lambda: blob_rock_2d(n=200, seed=5)])
def test_segment_with_tiles_equals_without(make):
    pore = make()
    whole = segment(pore, backend="numpy", n_slabs=1, edt_tile=0)
    tiled = segment(pore, backend="numpy", n_slabs=2, halo=40, edt_tile=24)
    single = segment(pore, backend="numpy", n_slabs=2, halo=40, edt_tile=0)
    np.testing.assert_array_equal(tiled.labels, single.labels)
    np.testing.assert_array_equal(whole.peak_coords, tiled.peak_coords)
    assert tiled.stats["edt_tiles"] > 0
    assert whole.stats["edt_tiles"] == 0


def test_automatic_tiling_when_the_padded_cube_does_not_fit():
    pore = blob_rock(n=256, seed=6)
    # room for the 256^3 output and tiles of 128^3 (the minimum) with their border, not for the padded 256^3 cube
    free = pore.size * 4 + int(edt.tile_bytes((128 + 2 * 8,) * 3) / edt.EDT_MEMORY_FRACTION) + 1
    assert edt.padded_bytes(pore.shape) > free * edt.EDT_MEMORY_FRACTION
    stats = {}
    got = distance_transform_tiled(pore, np, halo=8, stats=stats, free_bytes=free)
    np.testing.assert_array_equal(got, _whole(pore))
    assert stats["tiles"] > 1


def test_automatic_tiling_not_needed_when_the_cube_fits(blobs):
    stats = {}
    distance_transform_tiled(blobs, np, stats=stats, free_bytes=10 * edt.padded_bytes(blobs.shape))
    assert stats["tiles"] == 0


def test_too_little_memory_for_a_tile_raises(blobs):
    with pytest.raises(MemoryError):
        distance_transform_tiled(blobs, np, free_bytes=blobs.size * 4 + 1000)
