"""
SNOW marker detection (Gostick 2017, as implemented in PoreSpy 3.x):

1. distance transform ``dt`` of the pore space
2. peaks of the Gaussian-blurred ``dt`` (spherical max filter, radius r_max)
3. trim saddle points    -> ``trim_saddle_points_sparse``
4. trim nearby peaks     -> ``trim_nearby_peaks``
5. 26-connected peak clusters become the watershed markers

A 2D image runs as a volume with an axis of size 1 (see ``pipeline.segment``). Along such an axis
every neighbour is outside the volume, so the filters run on the image without that axis and the
neighbour loops skip the offsets along it: the same result as the full 3D computation, with 2D work.

Steps 1-2 and the voxel-level data for step 3 run on the GPU, slab by slab
(``slab_peak_data``). PoreSpy's step 3 loops over every peak and repeatedly
dilates it; here it is reformulated as a sparse graph problem that gives the
same answer (see ``trim_saddle_points_sparse``) and runs on the host over the
few voxels that matter.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .edt import distance_transform_tiled

# 3x3x3 neighbourhood offsets (dz, dy, dx); index 13 is the centre voxel
OFF27 = np.array([(dz, dy, dx) for dz in (-1, 0, 1) for dy in (-1, 0, 1)
                  for dx in (-1, 0, 1)], dtype=np.int64)
OFF26 = OFF27[np.any(OFF27 != 0, axis=1)]
FWD13 = np.array([o for o in OFF26 if tuple(o) > (0, 0, 0)], dtype=np.int64)
FWD3 = np.array([(1, 0, 0), (0, 1, 0), (0, 0, 1)], dtype=np.int64)


def flat_axes(shape):
    """Axes of size 1 of a volume, e.g. (1,) for a 2D image run as (y, 1, x)."""
    return tuple(i for i, s in enumerate(shape) if s == 1)


def active_offsets(offsets, flat):
    """The neighbour offsets that stay inside the volume along its axes of size 1."""
    if not flat:
        return offsets
    return offsets[np.all(offsets[:, list(flat)] == 0, axis=1)]


def _squeeze(a, flat, xp):
    return xp.squeeze(a, axis=flat) if flat else a


def _unsqueeze(a, flat, xp):
    return xp.expand_dims(a, axis=flat) if flat else a


def ndimage(xp):
    if xp is np:
        import scipy.ndimage as ndi
    else:
        import cupyx.scipy.ndimage as ndi
    return ndi


def distance_transform(pore, xp, flat=(), tile=None, stats=None):
    """Euclidean distance from each pore voxel to the nearest solid voxel (float32).

    flat : axes of size 1, left out of the transform. Besides saving work, CuPy's transform pads its
           input to a cube (3D) or a square (2D) of the largest side, so a 2D image must not be
           given as 3D.
    tile : tiling of the transform (see ``edt.distance_transform_tiled``): None (automatic) tiles
           only when the padded array does not fit in the free GPU memory; 0 never tiles.
    stats: dict receiving the "tiles" and "retries" counts.
    """
    dt = distance_transform_tiled(_squeeze(pore, flat, xp), xp, tile=tile, stats=stats)
    return _unsqueeze(dt, flat, xp)


def ps_ball(r, xp=np, ndim=3):
    """PoreSpy's ``ps_round(r, ndim, smooth=True)``: distance to centre < r."""
    g = xp.arange(-r, r + 1)
    grids = xp.meshgrid(*([g] * ndim), indexing="ij")
    return sum(c ** 2 for c in grids) < r * r


def find_peaks(dt, pore, r_max=4, sigma=0.4, xp=np, flat=()):
    """PoreSpy ``snow_partitioning`` steps: blur dt (sigma), then
    ``find_peaks``: solid set to 2 so peaks are not found at the interface.

    flat: axes of size 1, left out like PoreSpy does for a 2D image (2D blur and disk).
    """
    ndi = ndimage(xp)
    dt, pore = _squeeze(dt, flat, xp), _squeeze(pore, flat, xp)
    dtb = ndi.gaussian_filter(dt, sigma) * pore if sigma and sigma > 0 else dt
    im = dtb > 0
    # PoreSpy: dt + 2.0 * (~im). Same values, kept in float32 to halve memory
    # (the max filter only selects existing values, so results are identical)
    mx = ndi.maximum_filter(xp.where(im, dtb, xp.float32(2.0)).astype(xp.float32),
                            footprint=ps_ball(r_max, xp, ndim=dt.ndim))
    return _unsqueeze((dtb == mx) & im, flat, xp)


# ---------------------------------------------------------------------------
# per-slab voxel data (GPU or CPU)
# ---------------------------------------------------------------------------
def _gather(arr, z, y, x, off, xp):
    """Values of ``arr`` at (z,y,x)+off and whether that voxel is inside arr."""
    zz, yy, xx = z + int(off[0]), y + int(off[1]), x + int(off[2])
    nz, ny, nx = arr.shape
    valid = (zz >= 0) & (zz < nz) & (yy >= 0) & (yy < ny) & (xx >= 0) & (xx < nx)
    v = arr[xp.clip(zz, 0, nz - 1), xp.clip(yy, 0, ny - 1), xp.clip(xx, 0, nx - 1)]
    return v, valid


def slab_peak_data(pore, z_lo, z_hi, z_offset, global_shape, r_max=4, sigma=0.4, xp=np,
                   edt_tile=None):
    """Everything the host needs from one slab to run SNOW's peak trimming.

    pore     : slab + halo (bool, on device). Interior rows are [z_lo, z_hi).
    z_offset : global z of row 0 of the slab.
    The window must reach the global volume edge or extend >= 2 voxels past
    the interior (halo >= 2), so 3x3x3 neighbourhoods are exact.

    Returns a dict of host arrays:
      peak_lin, peak_dt, peak_mf3, peak_mask : peak voxels in the interior
      g_lin, g_seed                          : plateau-candidate voxels (see below)
      g_edges                                : (E, 2) global linear indices
      max_dt                                 : max dt in the interior
      edt_tiles, edt_retries                 : tiling of the distance transform (0: none)

    edt_tile: tiling of the distance transform (see ``distance_transform``).
    """
    _, ny, nx = global_shape
    flat = flat_axes(global_shape)
    edt_stats = {}
    dt = distance_transform(pore, xp, flat, tile=edt_tile, stats=edt_stats)
    pk = find_peaks(dt, pore, r_max, sigma, xp, flat)
    mf3 = _unsqueeze(ndimage(xp).maximum_filter(_squeeze(dt, flat, xp), size=3, mode="constant",
                                                cval=0.0), flat, xp)
    G = (mf3 == dt) & pore          # no 26-neighbour is higher (non-strict local max)
    for a in (pk, G):
        a[:z_lo] = False
        a[z_hi:] = False

    def lin(z, y, x):
        return ((z.astype(xp.int64) + z_offset) * ny + y) * nx + x

    # peak voxels: dt, max of 3x3x3 neighbourhood, and which neighbours equal it
    z, y, x = xp.nonzero(pk)
    p_mf3 = mf3[z, y, x]
    mask = xp.zeros(z.shape, dtype=xp.int32)
    off26, fwd13 = active_offsets(OFF26, flat), active_offsets(FWD13, flat)
    for k, off in enumerate(OFF27):
        if flat and np.any(off[list(flat)] != 0):
            continue  # outside the volume: the bit stays 0, as in the full computation
        v, valid = _gather(dt, z, y, x, off, xp)
        mask |= ((valid & (v == p_mf3)).astype(xp.int32) << k)
    out = {"peak_lin": lin(z, y, x), "peak_dt": dt[z, y, x], "peak_mf3": p_mf3,
           "peak_mask": mask}

    # G voxels: seeds (equal-valued neighbour that is not G) and G-G edges
    z, y, x = xp.nonzero(G)
    gv = dt[z, y, x]
    seed = xp.zeros(z.shape, dtype=bool)
    for off in off26:
        v, valid = _gather(dt, z, y, x, off, xp)
        # G was cleared outside the interior; recompute there from mf3/dt
        m, _ = _gather(mf3, z, y, x, off, xp)
        p, _ = _gather(pore, z, y, x, off, xp)
        g_true = (m == v) & p
        seed |= valid & (v == gv) & ~g_true
    src, dst = [], []
    for off in fwd13:
        v, valid = _gather(dt, z, y, x, off, xp)
        m, _ = _gather(mf3, z, y, x, off, xp)
        p, _ = _gather(pore, z, y, x, off, xp)
        e = valid & (v == gv) & (m == v) & p
        src.append(lin(z[e], y[e], x[e]))
        dst.append(lin(z[e] + int(off[0]), y[e] + int(off[1]), x[e] + int(off[2])))
    out.update(g_lin=lin(z, y, x), g_seed=seed,
               g_edges=xp.stack([xp.concatenate(src), xp.concatenate(dst)], axis=1))
    interior = dt[z_lo:z_hi]
    out["max_dt"] = float(interior.max()) if interior.size else 0.0
    out["edt_tiles"], out["edt_retries"] = edt_stats["tiles"], edt_stats["retries"]
    return {k: (v.get() if hasattr(v, "get") else v) for k, v in out.items()}


def merge_slab_data(parts):
    keys = ["peak_lin", "peak_dt", "peak_mf3", "peak_mask", "g_lin", "g_seed", "g_edges"]
    out = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    out["max_dt"] = max(p["max_dt"] for p in parts)
    out["edt_tiles"] = sum(p.get("edt_tiles", 0) for p in parts)
    out["edt_retries"] = sum(p.get("edt_retries", 0) for p in parts)
    return out


# ---------------------------------------------------------------------------
# host-side trimming
# ---------------------------------------------------------------------------
def _components(n, src, dst):
    if n == 0:
        return 0, np.zeros(0, dtype=np.int64)
    g = coo_matrix((np.ones(len(src), dtype=np.int8), (src, dst)), shape=(n, n))
    return connected_components(g, directed=False)


def _lookup(sorted_keys, q):
    """Position of each q in sorted_keys, or -1."""
    pos = np.searchsorted(sorted_keys, q)
    pos = np.minimum(pos, len(sorted_keys) - 1) if len(sorted_keys) else pos * 0
    found = (sorted_keys[pos] == q) if len(sorted_keys) else np.zeros(len(q), bool)
    return np.where(found, pos, -1)


def _offset_lin(offs, shape):
    _, ny, nx = shape
    return (offs[:, 0] * ny + offs[:, 1]) * nx + offs[:, 2]


def _neighbour_pairs(lin_sorted, offsets, shape):
    """Pairs (i, j) of positions in lin_sorted that are neighbours via offsets."""
    nz, ny, nx = shape
    offsets = active_offsets(offsets, flat_axes(shape))
    z, rem = np.divmod(lin_sorted, ny * nx)
    y, x = np.divmod(rem, nx)
    src, dst = [], []
    for off, ol in zip(offsets, _offset_lin(offsets, shape)):
        ok = ((z + off[0] >= 0) & (z + off[0] < nz) & (y + off[1] >= 0)
              & (y + off[1] < ny) & (x + off[2] >= 0) & (x + off[2] < nx))
        j = _lookup(lin_sorted, lin_sorted + ol)
        ok &= j >= 0
        src.append(np.nonzero(ok)[0])
        dst.append(j[ok])
    return np.concatenate(src), np.concatenate(dst)


def trim_saddle_points_sparse(d, shape):
    """Same result as PoreSpy's ``trim_saddle_points(peaks, dt)``, without the
    per-peak loop.

    PoreSpy grows each 6-connected peak cluster C by repeated 3x3x3 dilation,
    keeping only voxels equal to the max of the dilated set. Writing m = max dt
    on C, that loop keeps C exactly when
      (a) no voxel next to C is higher than m, and
      (b) the plateau {dt == m} it then spreads over, using 26-connectivity,
          touches no higher voxel,
    and it keeps the voxels of C with dt == m. (b) is decided once for all
    clusters: G = voxels with no higher 26-neighbour; a 26-connected group of
    equal-valued G voxels is 'clean' unless one of them has an equal-valued
    neighbour outside G. A cluster passes when every voxel next to it with
    dt == m is a clean G voxel.

    Difference: PoreSpy gives up (drops the peak) after maxiter=20 dilations
    on very wide plateaus; this version always finishes.

    Returns a keep mask over d['peak_lin'] (in the order given).
    """
    # --- clean / dirty plateau groups -----------------------------------
    g_order = np.argsort(d["g_lin"], kind="stable")
    g_lin = d["g_lin"][g_order]
    g_seed = d["g_seed"][g_order]
    e = d["g_edges"]
    if len(e):
        a, b = _lookup(g_lin, e[:, 0]), _lookup(g_lin, e[:, 1])
        ok = (a >= 0) & (b >= 0)
        a, b = a[ok], b[ok]
    else:
        a = b = np.zeros(0, dtype=np.int64)
    _, gcomp = _components(len(g_lin), a, b)
    dirty = np.zeros(gcomp.max() + 1 if len(gcomp) else 0, dtype=bool)
    dirty[gcomp[g_seed]] = True
    g_clean = ~dirty[gcomp] if len(gcomp) else np.zeros(0, bool)

    # --- 6-connected peak clusters ----------------------------------------
    p_order = np.argsort(d["peak_lin"], kind="stable")
    p_lin = d["peak_lin"][p_order]
    p_dt = d["peak_dt"][p_order].astype(np.float64)
    p_mf3 = d["peak_mf3"][p_order].astype(np.float64)
    p_mask = d["peak_mask"][p_order]
    s, t = _neighbour_pairs(p_lin, FWD3, shape)
    ncl, cl = _components(len(p_lin), s, t)
    m = np.full(ncl, -np.inf)
    np.maximum.at(m, cl, p_dt)
    M = np.full(ncl, -np.inf)
    np.maximum.at(M, cl, p_mf3)
    cand = M <= m                       # (a): M >= m always; equal means C reaches the max

    # --- (b): every voxel next to C with dt == m must be clean G ----------
    bad = np.zeros(ncl, dtype=bool)
    rel = cand[cl] & (p_mf3 == m[cl])   # neighbours equal to mf3(u) == m are the relevant ones
    off_lin = _offset_lin(OFF27, shape)
    for k in range(27):
        sel = rel & (((p_mask >> k) & 1) == 1)
        if not sel.any():
            continue
        pos = _lookup(g_lin, p_lin[sel] + off_lin[k])
        ok = pos >= 0
        ok[ok] = g_clean[pos[ok]]
        bad[cl[sel][~ok]] = True
    keep_sorted = (cand & ~bad)[cl] & (p_dt == m[cl])
    keep = np.empty_like(keep_sorted)
    keep[p_order] = keep_sorted
    return keep


def trim_nearby_peaks(lin, dt_vals, shape, f=1.0):
    """PoreSpy ``trim_nearby_peaks`` on 26-connected peak clusters.

    lin, dt_vals : peak voxels (global linear index, dt).
    Returns (marker_lin, marker_id, centroid (M,3), L (M,)) with ids 1..M in
    raster order of each cluster's first voxel, like PoreSpy's labelling.

    PoreSpy reads L = dt at the floored centroid of each cluster; here that
    value is used when the centroid voxel is itself a peak voxel, otherwise the
    cluster's max dt (they differ only for oddly shaped clusters).
    """
    order = np.argsort(lin, kind="stable")
    lin, dt_vals = lin[order], dt_vals[order].astype(np.float64)
    s, t = _neighbour_pairs(lin, FWD13, shape)
    n, comp = _components(len(lin), s, t)
    if n == 0:
        return (np.zeros(0, np.int64), np.zeros(0, np.int32),
                np.zeros((0, 3), np.int64), np.zeros(0))
    # renumber clusters by first (lowest) voxel index = raster order
    _, first = np.unique(comp, return_index=True)
    rank = np.empty(n, dtype=np.int64)
    rank[np.argsort(first)] = np.arange(n)
    comp = rank[comp]

    _, ny, nx = shape
    z, rem = np.divmod(lin, ny * nx)
    y, x = np.divmod(rem, nx)
    cnt = np.bincount(comp, minlength=n)
    crds = np.stack([np.floor(np.bincount(comp, c.astype(np.float64), n) / cnt)
                     for c in (z, y, x)], axis=1).astype(np.int64)
    cmax = np.full(n, -np.inf)
    np.maximum.at(cmax, comp, dt_vals)
    c_lin = (crds[:, 0] * ny + crds[:, 1]) * nx + crds[:, 2]
    pos = _lookup(lin, c_lin)
    L = np.where(pos >= 0, dt_vals[np.maximum(pos, 0)], cmax)

    keep = np.ones(n, dtype=bool)
    if n > 1:
        Lj = L + np.arange(n) * 1e-6     # PoreSpy's repeatable tie-break
        dist, nn = cKDTree(crds).query(crds, k=2)
        hits = np.nonzero(dist[:, 1] <= f * Lj)[0]
        nbr = nn[hits, 1]
        drop = np.where(Lj[hits] < Lj[nbr], hits, nbr)
        keep[np.unique(drop)] = False

    new_id = np.zeros(n, dtype=np.int32)
    new_id[keep] = np.arange(1, keep.sum() + 1)
    vox = keep[comp]
    return lin[vox], new_id[comp[vox]], crds[keep], L[keep]


def snow_markers(d, shape, f=1.0):
    """Full SNOW trimming from merged slab data. Returns
    (marker_lin, marker_id, centroids, L, stats)."""
    keep = trim_saddle_points_sparse(d, shape)
    mlin, mid, crds, L = trim_nearby_peaks(d["peak_lin"][keep], d["peak_dt"][keep],
                                           shape, f)
    stats = {"peak_voxels": int(len(keep)), "after_saddle_voxels": int(keep.sum()),
             "markers": int(len(crds))}
    return mlin, mid, crds, L, stats
