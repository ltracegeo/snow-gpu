"""Line-by-line transcription of PoreSpy 3.3.1's SNOW peak steps
(porespy/filters/_snows.py), using scipy only. Used to check that the sparse
GPU-friendly version gives the same peaks when PoreSpy itself is not installed.
Like PoreSpy, it works on 2D and 3D images (the structuring elements follow im.ndim).
"""
import numpy as np
import scipy.ndimage as spim
import scipy.spatial as sptl

def strel_faces(ndim):
    """6-connectivity in 3D, 4 in 2D (PoreSpy's ``spim.label`` default)."""
    return spim.generate_binary_structure(ndim, 1)


def strel_full(ndim):
    """26-connectivity in 3D, 8 in 2D (PoreSpy's ``ps_rect(3, ndim)``)."""
    return np.ones((3,) * ndim, bool)


def ps_round(r, ndim=3):
    rad = int(np.ceil(r))
    other = np.ones([2 * rad + 1] * ndim, dtype=bool)
    other[(rad,) * ndim] = False
    return spim.distance_transform_edt(other) < r


def extend_slice(s, shape, pad):
    return tuple(slice(max(sl.start - pad, 0), min(sl.stop + pad, n))
                 for sl, n in zip(s, shape))


def find_peaks(dt, r_max=4):
    im = dt > 0
    mx = spim.maximum_filter(dt + 2.0 * (~im), footprint=ps_round(r_max, dt.ndim))
    return (dt == mx) * im


def trim_saddle_points(peaks, dt, maxiter=20):
    new_peaks = np.zeros_like(peaks, dtype=bool)
    strel = strel_full(peaks.ndim)
    labels, N = spim.label(peaks > 0, structure=strel_faces(peaks.ndim))
    slices = spim.find_objects(labels)
    for i, s in enumerate(slices):
        sx = extend_slice(s, shape=peaks.shape, pad=maxiter)
        peaks_i = labels[sx] == i + 1
        dt_i = dt[sx]
        im_i = dt_i > 0
        iters = 0
        while iters < maxiter:
            iters += 1
            peaks_dil = spim.binary_dilation(input=peaks_i, structure=strel)
            peaks_max = peaks_dil * np.amax(dt_i * peaks_dil)
            peaks_extended = (peaks_max == dt_i) * im_i
            if np.all(peaks_extended == peaks_i):
                new_peaks[sx] += peaks_i
                break
            elif np.sum(peaks_extended * peaks_i, dtype=np.int64) == 0:
                break
            peaks_i = peaks_extended
    return new_peaks * peaks


def trim_nearby_peaks(peaks, dt, f=1):
    labels, N = spim.label(peaks > 0, structure=strel_full(peaks.ndim))
    if N == 0:
        return peaks
    crds = spim.center_of_mass(peaks > 0, labels=labels, index=np.arange(1, N + 1))
    crds = np.vstack(crds).astype(int)
    L = dt[tuple(crds.T)]
    L = L + np.arange(len(L)) * 1e-6
    if N < 2:
        return peaks
    tree = sptl.KDTree(data=crds)
    temp = tree.query(x=crds, k=2)
    nearest_neighbor = temp[1][:, 1]
    dist_to_neighbor = temp[0][:, 1]
    hits = np.where(dist_to_neighbor <= f * L)[0]
    drop_peaks = []
    for i in hits:
        if L[i] < L[nearest_neighbor[i]]:
            drop_peaks.append(i)
        else:
            drop_peaks.append(nearest_neighbor[i])
    drop_peaks = np.unique(drop_peaks)
    return ~np.isin(labels, drop_peaks + 1) * peaks


def snow_peaks(im, r_max=4, sigma=0.4):
    """Returns (dt, labelled markers) exactly as snow_partitioning builds them."""
    # PoreSpy uses the `edt` package, which returns float32
    dt = spim.distance_transform_edt(im).astype(np.float32)
    dt_blurred = spim.gaussian_filter(input=dt, sigma=sigma) * im if sigma > 0 else dt.copy()
    peaks = find_peaks(dt_blurred, r_max=r_max)
    saddle = trim_saddle_points(peaks=peaks, dt=dt)
    peaks = trim_nearby_peaks(peaks=saddle, dt=dt)
    markers, N = spim.label(peaks > 0, structure=strel_full(im.ndim))
    return dt, markers, saddle
