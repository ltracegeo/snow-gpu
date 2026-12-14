"""
Marker-based watershed built from data-parallel steps (level-by-level flooding).

For each grey level in ascending order, labels spread synchronously from
labeled voxels into unlabeled voxels whose level is <= the current level,
until nothing changes. This matches priority-queue watershed (scikit-image)
up to quantisation of the input and tie-breaking on plateaus.

Two implementations with identical update rules:

* ``watershed_levels``      - array version, NumPy or CuPy (reference/testing)
* ``watershed_levels_cuda`` - fused CUDA kernel via CuPy (production)

Connectivity is 6 (faces), the same as scikit-image's default in 3D.
"""
import numpy as np

# 6-connectivity neighbour slices into an array padded by 1 voxel on every side.
# The order (+z, -z, +y, -y, +x, -x) and the strict "<" tie-break are the same
# in the CUDA kernel, so both implementations give identical labels.
_C = slice(1, -1)
_NEIGHBOURS = [
    (slice(2, None), _C, _C), (slice(None, -2), _C, _C),
    (_C, slice(2, None), _C), (_C, slice(None, -2), _C),
    (_C, _C, slice(2, None)), (_C, _C, slice(None, -2)),
]


def _to_host(a):
    return a.get() if hasattr(a, "get") else a


def quantize(image, mask, n_levels, xp, lo=None, hi=None, dtype=None):
    """Map image values inside ``mask`` to integer levels 0..n_levels-1.

    Voxels outside the mask get level ``n_levels`` (never flooded).
    Pass ``lo``/``hi`` explicitly when processing chunks so every chunk uses
    the same scale.
    """
    if not 1 < n_levels < 65535:
        raise ValueError("n_levels must be in [2, 65534]")
    if lo is None or hi is None:
        vals = image[mask]
        lo, hi = float(vals.min()), float(vals.max())
    scale = (n_levels - 1) / max(hi - lo, 1e-12)
    return quantize_affine(image, mask, n_levels, -lo * scale, scale, xp, dtype)


_QUANT_KERNELS = {}


def quantize_affine(image, mask, n_levels, a, b, xp, dtype=None):
    """level = clip(floor(a + b * image), 0, n_levels-1); n_levels outside mask.

    Computed in float32 with explicit rounding (no fused multiply-add), so the
    NumPy and CUDA versions give bit-identical levels.
    """
    dtype = dtype or xp.int32
    a, b = np.float32(a), np.float32(b)
    if xp is np:
        x = np.floor(a + b * np.asarray(image, dtype=np.float32))
        q = np.clip(x, 0, n_levels - 1).astype(dtype)
        q[~np.asarray(mask, bool)] = n_levels
        return q
    import cupy as cp
    if "k" not in _QUANT_KERNELS:
        _QUANT_KERNELS["k"] = cp.ElementwiseKernel(
            "float32 v, bool m, float32 a, float32 b, int32 nlev", "Q q",
            """
            if (!m) { q = (Q)nlev; }
            else {
                float x = floorf(__fadd_rn(a, __fmul_rn(b, v)));
                int l = (int)fminf(fmaxf(x, 0.0f), (float)(nlev - 1));
                q = (Q)l;
            }
            """, "snow_quantize")
    q = cp.empty(image.shape, dtype=dtype)
    _QUANT_KERNELS["k"](cp.asarray(image, dtype=cp.float32), cp.asarray(mask, dtype=bool),
                        a, b, np.int32(n_levels), q)
    return q


def watershed_levels(image, markers, mask, n_levels=256, xp=np, check_every=4,
                     lo=None, hi=None):
    """Array implementation (NumPy or CuPy). Simple but memory-hungry:
    use ``watershed_levels_cuda`` on GPUs."""
    image = xp.asarray(image, dtype=xp.float32)
    mask = xp.asarray(mask, dtype=bool)
    q = quantize(image, mask, n_levels, xp, lo, hi)

    lab = xp.zeros(tuple(s + 2 for s in image.shape), dtype=xp.int32)
    lab[_C, _C, _C] = xp.where(mask, xp.asarray(markers, dtype=xp.int32), 0)
    img = xp.full(lab.shape, xp.inf, dtype=xp.float32)
    img[_C, _C, _C] = image
    inner = lab[_C, _C, _C]  # view

    levels = _to_host(xp.unique(q[mask])) if mask.any() else []
    for lv in levels:
        allowed = q <= lv
        while True:
            n_new = 0
            for _ in range(check_every):  # host sync only once per batch
                cand = allowed & (inner == 0)
                best_lab = xp.zeros(image.shape, dtype=xp.int32)
                best_val = xp.full(image.shape, xp.inf, dtype=xp.float32)
                for sl in _NEIGHBOURS:
                    nl, nv = lab[sl], img[sl]
                    take = (nl > 0) & (nv < best_val)
                    best_lab = xp.where(take, nl, best_lab)
                    best_val = xp.where(take, nv, best_val)
                new = cand & (best_lab > 0)
                inner[new] = best_lab[new]
                n_new = n_new + new.sum()
            if int(n_new) == 0:
                break
    return inner.copy()


_KERNEL_SRC = r"""
extern "C" __global__
void flood_step(const int* __restrict__ lab_in, int* __restrict__ lab_out,
                const float* __restrict__ img,
                const unsigned short* __restrict__ q,
                const int level, const long long nz, const long long ny,
                const long long nx, int* changed)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long n = nz * ny * nx;
    if (i >= n) return;
    int cur = lab_in[i];
    lab_out[i] = cur;
    if (cur != 0 || (int)q[i] > level) return;

    long long x = i % nx, y = (i / nx) % ny, z = i / (nx * ny);
    long long nb[6]; bool ok[6];
    nb[0] = i + nx*ny; ok[0] = z + 1 < nz;
    nb[1] = i - nx*ny; ok[1] = z > 0;
    nb[2] = i + nx;    ok[2] = y + 1 < ny;
    nb[3] = i - nx;    ok[3] = y > 0;
    nb[4] = i + 1;     ok[4] = x + 1 < nx;
    nb[5] = i - 1;     ok[5] = x > 0;

    int best = 0; float bestv = 3.402823466e38f;
    for (int k = 0; k < 6; ++k) {
        if (!ok[k]) continue;
        int l = lab_in[nb[k]];
        if (l > 0 && img[nb[k]] < bestv) { best = l; bestv = img[nb[k]]; }
    }
    if (best > 0) { lab_out[i] = best; *changed = 1; }
}
"""

_KERNELS = {}


def _get_kernel(cp):
    dev = cp.cuda.Device().id
    if dev not in _KERNELS:
        _KERNELS[dev] = cp.RawKernel(_KERNEL_SRC, "flood_step")
    return _KERNELS[dev]


def watershed_levels_cuda(image, markers, mask, n_levels=256, check_every=8,
                          lo=None, hi=None):
    """Fused-kernel GPU watershed (CuPy). Returns a CuPy int32 array.

    Peak memory ~14 bytes/voxel on top of the inputs (float32 image,
    uint16 levels, two int32 label buffers).
    """
    import cupy as cp
    kern = _get_kernel(cp)
    image = cp.ascontiguousarray(cp.asarray(image, dtype=cp.float32))
    mask = cp.asarray(mask, dtype=bool)
    q = cp.ascontiguousarray(quantize(image, mask, n_levels, cp, lo, hi,
                                      dtype=cp.uint16))
    levels = cp.unique(q[mask]).get() if bool(mask.any()) else []
    a = cp.ascontiguousarray(cp.where(mask, cp.asarray(markers, cp.int32), 0))
    del mask
    b = cp.empty_like(a)
    changed = cp.zeros(1, dtype=cp.int32)
    nz, ny, nx = image.shape
    threads = 256
    blocks = (image.size + threads - 1) // threads

    for lv in levels:
        while True:
            changed[...] = 0
            for _ in range(check_every):  # several sweeps per host sync
                kern((blocks,), (threads,),
                     (a, b, image, q, np.int32(lv), np.int64(nz),
                      np.int64(ny), np.int64(nx), changed))
                a, b = b, a
            if int(changed.get()[0]) == 0:
                break
    del b, q
    return a


# ===========================================================================
# Frontier watershed (default): the same flooding rule as the sweep version,
# but each level only touches voxels that can change.
#
# Input is quantised once to 16-bit "fine" levels (0..65279; 65280 = solid).
# Flooding goes by coarse level = fine >> 8 (255 levels); ties between
# competing labels go to the neighbour with the lowest fine level, as the
# sweep version does with the float image.
#
#   * voxels are bucketed by coarse level once (counting sort)
#   * level L: voxels of bucket L touching a labeled voxel are seeded;
#     then breadth-first waves label every unlabeled voxel with level <= L
#     that touches a labeled one. Each wave = 3 small kernel launches over
#     the wave's voxels only.
#
# Work is proportional to the pore volume instead of (sweeps x volume).
# Memory per voxel: int32 labels + uint16 levels, plus three uint32 lists over
# the pore voxels (~2.4 bytes/voxel at 20 % porosity): about 8.4 bytes/voxel.
# NumPy and CUDA versions give identical labels.
# ===========================================================================
FINE_LEVELS = 65280      # fine levels per voxel; coarse = fine >> 8 -> 0..254
COARSE_LEVELS = 255
_BIG = np.int64(1) << 40


def _neighbours_flat(f, shape):
    """6-neighbour flat indices of flat indices f (int64) with validity masks,
    in the same order as the CUDA kernels."""
    nz, ny, nx = shape
    z, rem = np.divmod(f, ny * nx)
    y, x = np.divmod(rem, nx)
    return [(f + ny * nx, z + 1 < nz), (f - ny * nx, z > 0),
            (f + nx, y + 1 < ny), (f - nx, y > 0),
            (f + 1, x + 1 < nx), (f - 1, x > 0)]


def _pull(v, lf, ff, shape):
    """For voxels v: label of the labeled neighbour with the lowest fine level
    (first in neighbour order on ties); 0 if none."""
    best = np.zeros(v.shape, dtype=np.int32)
    bestf = np.full(v.shape, _BIG, dtype=np.int64)
    for t, ok in _neighbours_flat(v, shape):
        tt = np.where(ok, t, 0)
        lt = np.where(ok, lf[tt], 0)
        ft = ff[tt].astype(np.int64)
        take = (lt > 0) & (ft < bestf)
        best = np.where(take, lt, best)
        bestf = np.where(take, ft, bestf)
    return best


def flood_frontier(fine, lab):
    """NumPy reference. fine: uint16 levels (FINE_LEVELS = solid);
    lab: int32 markers, 0 = unlabeled. Modifies lab in place."""
    shape = fine.shape
    ff, lf = fine.ravel(), lab.ravel()
    coarse = (ff >> 8).astype(np.int64)
    pore = np.flatnonzero(coarse < COARSE_LEVELS)
    order = pore[np.argsort(coarse[pore], kind="stable")]
    counts = np.bincount(coarse[pore], minlength=COARSE_LEVELS)
    starts = np.concatenate([[0], np.cumsum(counts)])
    for lv in np.nonzero(counts)[0]:
        b = order[starts[lv]:starts[lv + 1]]
        b = b[lf[b] == 0]
        best = _pull(b, lf, ff, shape)
        front = b[best > 0]
        lf[front] = best[best > 0]
        while front.size:
            cand = []
            for t, ok in _neighbours_flat(front, shape):
                tt = np.where(ok, t, 0)
                ok &= (coarse[tt] <= lv) & (lf[tt] == 0)
                cand.append(tt[ok])
            front = np.unique(np.concatenate(cand))
            lf[front] = _pull(front, lf, ff, shape)
    return lab


def fine_levels(image, mask, xp, lo=None, hi=None):
    return quantize(image, mask, FINE_LEVELS, xp, lo, hi, dtype=xp.uint16)


def watershed_frontier(image, markers, mask, lo=None, hi=None):
    """NumPy frontier watershed (reference / CPU testing)."""
    mask = np.asarray(mask, bool)
    fine = fine_levels(np.asarray(image, np.float32), mask, np, lo, hi)
    lab = np.where(mask, np.asarray(markers, np.int32), 0).astype(np.int32)
    return flood_frontier(fine, lab)


_FRONTIER_SRC = r"""
#define NB_SETUP                                                        \
    long long x = i % nx, y = (i / nx) % ny, z = i / (nx * ny);         \
    long long nb[6]; bool ok[6];                                        \
    nb[0] = i + nx*ny; ok[0] = z + 1 < nz;                              \
    nb[1] = i - nx*ny; ok[1] = z > 0;                                   \
    nb[2] = i + nx;    ok[2] = y + 1 < ny;                              \
    nb[3] = i - nx;    ok[3] = y > 0;                                   \
    nb[4] = i + 1;     ok[4] = x + 1 < nx;                              \
    nb[5] = i - 1;     ok[5] = x > 0;

#define NCOARSE 255
#define TOUCHED (-2147483647 - 1)

// label of the final (positive) neighbour with the lowest fine level
__device__ __forceinline__ int pull_best(long long i, const int* lab,
        const unsigned short* fine, long long nz, long long ny, long long nx)
{
    NB_SETUP
    int best = 0; int bestf = 1 << 30;
    for (int k = 0; k < 6; ++k) {
        if (!ok[k]) continue;
        int l = lab[nb[k]];
        int f = (int)fine[nb[k]];
        if (l > 0 && f < bestf) { best = l; bestf = f; }
    }
    return best;
}

// per-block shared-memory histogram of coarse levels (no full-volume temporary)
extern "C" __global__
void coarse_hist(const unsigned short* __restrict__ fine, const long long n,
                 unsigned long long* counts)
{
    __shared__ unsigned int h[256];
    for (int k = threadIdx.x; k < 256; k += blockDim.x) h[k] = 0;
    __syncthreads();
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        atomicAdd(&h[fine[i] >> 8], 1u);
    __syncthreads();
    for (int k = threadIdx.x; k < 256; k += blockDim.x)
        if (h[k]) atomicAdd(&counts[k], (unsigned long long)h[k]);
}

extern "C" __global__
void bucket_scatter(const unsigned short* __restrict__ fine, const long long n,
                    unsigned int* cursor, unsigned int* order)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int l = (int)(fine[i] >> 8);
    if (l >= NCOARSE) return;
    unsigned int p = atomicAdd(&cursor[l], 1u);
    order[p] = (unsigned int)i;
}

// bucket voxels that touch a final label take the best one (stored negative
// until finalize, so other threads never read half-done work)
extern "C" __global__
void seed(const unsigned int* __restrict__ order, const long long start,
          const long long count, const unsigned short* __restrict__ fine,
          int* lab, unsigned int* next, unsigned int* ncount,
          const long long nz, const long long ny, const long long nx)
{
    long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= count) return;
    long long i = order[start + j];
    if (lab[i] != 0) return;
    int best = pull_best(i, lab, fine, nz, ny, nx);
    if (best > 0) {
        lab[i] = -best;
        unsigned int p = atomicAdd(ncount, 1u);
        next[p] = (unsigned int)i;
    }
}

// wave step 1: mark unlabeled neighbours (level <= current) of the newest voxels
extern "C" __global__
void expand(const unsigned int* __restrict__ front, const long long count,
            const unsigned short* __restrict__ fine, const int level, int* lab,
            unsigned int* next, unsigned int* ncount,
            const long long nz, const long long ny, const long long nx)
{
    long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= count) return;
    long long i = front[j];
    NB_SETUP
    for (int k = 0; k < 6; ++k) {
        if (!ok[k]) continue;
        long long t = nb[k];
        if ((int)(fine[t] >> 8) > level) continue;
        if (lab[t] != 0) continue;
        if (atomicCAS(&lab[t], 0, TOUCHED) == 0) {
            unsigned int p = atomicAdd(ncount, 1u);
            next[p] = (unsigned int)t;
        }
    }
}

// wave step 2: each marked voxel pulls the best final neighbour label
extern "C" __global__
void resolve(const unsigned int* __restrict__ list, const long long count,
             const unsigned short* __restrict__ fine, int* lab,
             const long long nz, const long long ny, const long long nx)
{
    long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= count) return;
    long long i = list[j];
    lab[i] = -pull_best(i, lab, fine, nz, ny, nx);
}

// wave step 3: make this wave's labels final
extern "C" __global__
void finalize(const unsigned int* __restrict__ list, const long long count, int* lab)
{
    long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= count) return;
    long long i = list[j];
    lab[i] = -lab[i];
}
"""

_FRONTIER_MODULES = {}


def _frontier_module(cp):
    dev = cp.cuda.Device().id
    if dev not in _FRONTIER_MODULES:
        _FRONTIER_MODULES[dev] = cp.RawModule(code=_FRONTIER_SRC)
    return _FRONTIER_MODULES[dev]


def flood_frontier_cuda(fine, lab, stats=None):
    """CUDA frontier flooding, in place on ``lab`` (CuPy int32, C-contiguous).
    fine: CuPy uint16 levels (FINE_LEVELS = solid). < 2**32 voxels per call."""
    import cupy as cp
    n = fine.size
    if n >= 2 ** 32:
        raise ValueError("slab has >= 2**32 voxels; use more slabs")
    if fine.dtype != cp.uint16 or lab.dtype != cp.int32:
        raise TypeError("fine must be uint16 and lab int32")
    if not (fine.flags.c_contiguous and lab.flags.c_contiguous):
        raise ValueError("fine and lab must be C-contiguous")
    mod = _frontier_module(cp)
    k_scatter, k_seed = mod.get_function("bucket_scatter"), mod.get_function("seed")
    k_expand, k_resolve = mod.get_function("expand"), mod.get_function("resolve")
    k_final = mod.get_function("finalize")
    nz, ny, nx = (np.int64(s) for s in fine.shape)
    T = 256

    def grid(c):
        return ((int(c) + T - 1) // T,)

    hist = cp.zeros(256, dtype=cp.uint64)
    mod.get_function("coarse_hist")((1024,), (T,), (fine, np.int64(n), hist))
    counts = hist[:COARSE_LEVELS].get().astype(np.int64)
    starts = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    n_pore = int(starts[-1])
    if n_pore == 0:
        return lab
    order = cp.empty(n_pore, dtype=cp.uint32)
    cursor = cp.asarray(starts[:-1], dtype=cp.uint32)
    k_scatter(grid(n), (T,), (fine, np.int64(n), cursor, order))
    del cursor
    front = cp.empty(n_pore, dtype=cp.uint32)
    nxt = cp.empty(n_pore, dtype=cp.uint32)
    ncount = cp.zeros(1, dtype=cp.uint32)
    waves = 0
    for lv in np.nonzero(counts)[0]:
        c = int(counts[lv])
        ncount.fill(0)
        k_seed(grid(c), (T,), (order, np.int64(starts[lv]), np.int64(c), fine, lab,
                              nxt, ncount, nz, ny, nx))
        c = int(ncount.get()[0])
        while c:
            k_final(grid(c), (T,), (nxt, np.int64(c), lab))
            front, nxt = nxt, front
            ncount.fill(0)
            k_expand(grid(c), (T,), (front, np.int64(c), fine, np.int32(lv), lab,
                                     nxt, ncount, nz, ny, nx))
            c = int(ncount.get()[0])
            if c:
                k_resolve(grid(c), (T,), (nxt, np.int64(c), fine, lab, nz, ny, nx))
            waves += 1
    if stats is not None:
        stats["waves"] = waves
    return lab


def watershed_frontier_cuda(image, markers, mask, lo=None, hi=None, stats=None):
    """CUDA frontier watershed. Returns a CuPy int32 label array."""
    import cupy as cp
    mask = cp.asarray(mask, dtype=bool)
    fine = fine_levels(cp.asarray(image, dtype=cp.float32), mask, cp, lo, hi)
    lab = cp.ascontiguousarray(cp.where(mask, cp.asarray(markers, cp.int32), 0))
    del mask
    return flood_frontier_cuda(fine, lab, stats)
