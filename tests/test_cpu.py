import numpy as np
import pytest
from scipy import ndimage as ndi

import porespy_ref as ref
from conftest import synthetic_rock
from snow_gpu import segment, watershed_frontier, watershed_levels
from snow_gpu.markers import merge_slab_data, slab_peak_data, snow_markers


def _snow(pore, n_slabs=1, halo=30):
    shape = pore.shape
    b = np.linspace(0, shape[0], n_slabs + 1).astype(int)
    parts = []
    for k in range(n_slabs):
        z0, z1 = b[k], b[k + 1]
        a0, a1 = max(z0 - halo, 0), min(z1 + halo, shape[0])
        parts.append(slab_peak_data(pore[a0:a1], z0 - a0, z1 - a0, a0, shape, xp=np))
    mlin, mid, crds, L, st = snow_markers(merge_slab_data(parts), shape)
    m = np.zeros(pore.size, np.int32)
    m[mlin] = mid
    return m.reshape(shape), st


@pytest.mark.parametrize("which", ["spheres", "blobs"])
@pytest.mark.parametrize("n_slabs", [1, 3])
def test_snow_markers_match_porespy(which, n_slabs, rock, blobs):
    pore = rock if which == "spheres" else blobs
    _, ref_markers, ref_saddle = ref.snow_peaks(pore)
    mine, st = _snow(pore, n_slabs)
    assert st["after_saddle_voxels"] == int(ref_saddle.sum())
    np.testing.assert_array_equal(mine, ref_markers)  # same voxels, same ids


def test_frontier_matches_skimage(rock):
    from skimage.segmentation import watershed
    m, _ = _snow(rock)
    dt = ndi.distance_transform_edt(rock).astype(np.float32)
    want = watershed(-dt, m, mask=rock, connectivity=ndi.generate_binary_structure(3, 1))
    got = watershed_frontier(-dt, m, rock, lo=-float(dt.max()), hi=0.0)
    # boundaries on flat ridges are ambiguous even for skimage itself (~5 %)
    assert (got[rock] == want[rock]).mean() > 0.93


def test_frontier_matches_sweep(rock):
    m, _ = _snow(rock)
    dt = ndi.distance_transform_edt(rock).astype(np.float32)
    lo = -float(dt.max())
    a = watershed_frontier(-dt, m, rock, lo=lo, hi=0.0)
    b = watershed_levels(-dt, m, rock, 255, xp=np, check_every=1, lo=lo, hi=0.0)
    assert (a[rock] == b[rock]).mean() > 0.99


def test_slabs_equal_single_volume(blobs):
    one = segment(blobs, backend="numpy", n_slabs=1)
    many = segment(blobs, backend="numpy", n_slabs=4, halo=40)
    assert one.max_dt * 1.5 < 40
    np.testing.assert_array_equal(one.peak_coords, many.peak_coords)
    np.testing.assert_array_equal(one.labels, many.labels)


def test_pipeline_outputs(rock):
    res = segment(rock, backend="numpy", n_slabs=2, halo=40)
    lab = res.labels
    assert lab.dtype == np.int32
    assert (lab[~rock] == 0).all()
    assert (lab[rock] > 0).mean() > 0.99
    assert res.volume.sum() == (lab > 0).sum()
    assert len(res.peak_coords) == lab.max() == res.stats["markers"]


def test_cli_roundtrip(tmp_path, rock):
    from snow_gpu.cli import main
    inp, out, tab = tmp_path / "rock.npy", tmp_path / "labels.npy", tmp_path / "pores.csv"
    np.save(inp, rock.astype(np.uint8))
    main(["segment", str(inp), str(out), "--backend", "numpy", "--slabs", "2",
          "--halo", "40", "--table", str(tab)])
    lab = np.load(out)
    assert lab.shape == rock.shape and lab.max() > 0
    assert len(tab.read_text().strip().splitlines()) == lab.max() + 1


def test_against_installed_porespy(blobs):
    """Runs only where PoreSpy is installed (your machine): same markers as
    porespy.filters.snow_partitioning, and nearly the same regions."""
    ps = pytest.importorskip("porespy")
    snow = ps.filters.snow_partitioning(blobs, r_max=4, sigma=0.4)
    res = segment(blobs, backend="numpy", n_slabs=1)
    m, _ = _snow(blobs)
    np.testing.assert_array_equal(m > 0, snow.peaks > 0)
    assert res.labels.max() == snow.regions.max()
    assert (res.labels[blobs] == snow.regions[blobs]).mean() > 0.93


# 2D images (e.g. thin sections): run as (y, 1, x) volumes, compared with PoreSpy's 2D SNOW


@pytest.mark.parametrize("n_slabs", [1, 3])
def test_2d_snow_markers_match_porespy(n_slabs, blobs2d):
    _, ref_markers, ref_saddle = ref.snow_peaks(blobs2d)
    mine, st = _snow(blobs2d[:, None, :], n_slabs)
    assert st["after_saddle_voxels"] == int(ref_saddle.sum())
    np.testing.assert_array_equal(mine[:, 0, :], ref_markers)  # same pixels, same ids


def test_2d_partition_matches_skimage(blobs2d):
    from skimage.segmentation import watershed
    _, ref_markers, _ = ref.snow_peaks(blobs2d)
    dt = ndi.distance_transform_edt(blobs2d).astype(np.float32)
    want = watershed(-dt, ref_markers, mask=blobs2d, connectivity=ndi.generate_binary_structure(2, 1))
    got = segment(blobs2d, backend="numpy").labels
    assert got.shape == blobs2d.shape
    # boundaries on flat ridges are ambiguous, as in 3D
    assert (got[blobs2d] == want[blobs2d]).mean() > 0.93


def test_2d_slabs_equal_single_image(blobs2d):
    one = segment(blobs2d, backend="numpy", n_slabs=1)
    many = segment(blobs2d, backend="numpy", n_slabs=4, halo=40)
    assert one.max_dt * 1.5 < 40
    np.testing.assert_array_equal(one.peak_coords, many.peak_coords)
    np.testing.assert_array_equal(one.labels, many.labels)


def test_2d_pipeline_outputs(blobs2d):
    from skimage.segmentation import watershed
    out = np.zeros(blobs2d.shape, np.int32)
    res = segment(blobs2d, out, backend="numpy", n_slabs=2, halo=40)
    assert res.labels is out
    assert (out[~blobs2d] == 0).all()
    # Small pores without a peak stay unlabelled, as in PoreSpy (skimage's watershed)
    _, ref_markers, _ = ref.snow_peaks(blobs2d)
    dt = ndi.distance_transform_edt(blobs2d).astype(np.float32)
    want = watershed(-dt, ref_markers, mask=blobs2d, connectivity=ndi.generate_binary_structure(2, 1))
    np.testing.assert_array_equal(out > 0, want > 0)
    assert res.peak_coords.shape == (out.max(), 2)  # (y, x)
    assert res.volume.sum() == (out > 0).sum()
