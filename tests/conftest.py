import numpy as np
import pytest


def synthetic_rock(n=64, n_grains=60, rmin=4, rmax=8, seed=0):
    """Random overlapping spherical grains; returns the pore mask (True = pore)."""
    rng = np.random.default_rng(seed)
    grains = np.zeros((n, n, n), bool)
    zz, yy, xx = np.ogrid[:n, :n, :n]
    for _ in range(n_grains):
        c = rng.integers(0, n, 3)
        r = rng.integers(rmin, rmax)
        grains |= (zz - c[0]) ** 2 + (yy - c[1]) ** 2 + (xx - c[2]) ** 2 < r * r
    return ~grains


def blob_rock(n=96, porosity=0.25, blob=3.0, seed=0):
    """Thresholded smoothed noise: irregular, connected pores (like the benchmark)."""
    from scipy import ndimage as ndi
    f = ndi.gaussian_filter(np.random.default_rng(seed).random((n, n, n), dtype=np.float32), blob)
    return f < np.quantile(f, porosity)


def blob_rock_2d(n=400, porosity=0.25, blob=3.0, seed=0):
    """2D version of ``blob_rock``, e.g. a thin section."""
    from scipy import ndimage as ndi
    f = ndi.gaussian_filter(np.random.default_rng(seed).random((n, n), dtype=np.float32), blob)
    return f < np.quantile(f, porosity)


@pytest.fixture(scope="session")
def blobs2d():
    return blob_rock_2d()


@pytest.fixture(scope="session")
def rock():
    return synthetic_rock()


@pytest.fixture(scope="session")
def blobs():
    return blob_rock()


def _has_gpu():
    try:
        import cupy as cp
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


HAS_GPU = _has_gpu()
