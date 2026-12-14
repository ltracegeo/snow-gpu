"""Benchmark on a synthetic porous volume.

    python benchmarks/bench.py --size 512 --slabs 1                 # frontier watershed
    python benchmarks/bench.py --size 512 --method sweep            # previous kernel
    python benchmarks/bench.py --size 512 --porespy                 # + PoreSpy SNOW and a comparison
    python benchmarks/bench.py --size 8000 --ndim 2 --porespy       # 2D image (e.g. a thin section)
    python benchmarks/bench.py --size 1024 --slabs 8 --edt-tile 256   # tiled distance transform

With the cuda backend, it also reports the peak GPU memory of CuPy's pool during the fastest run, in
total and per voxel of the largest slab (with its halo).

Runs the pipeline --repeat times (default 2) and reports the fastest run, so
one-off CUDA compilation is not counted. The synthetic rock is thresholded
smoothed noise (blob-like pores) with porosity ~ --porosity.
"""
import argparse
import json
import time

import numpy as np


def synthetic(size, porosity, blob, seed, xp, ndim=3):
    from snow_gpu.markers import ndimage
    ndi = ndimage(xp)
    noise = xp.random.default_rng(seed).random((size,) * ndim, dtype=xp.float32)
    f = ndi.gaussian_filter(noise, blob)
    thr = float(xp.quantile(f[(slice(None, None, 4),) * ndim].ravel(), porosity))
    return f < thr


def eq_diameter(volumes, ndim=3):
    """Diameter of the sphere (3D) or disk (2D) of the same volume or area."""
    volumes = np.asarray(volumes, float)
    return (6 * volumes / np.pi) ** (1 / 3) if ndim == 3 else np.sqrt(4 * volumes / np.pi)


def _pool_peak_hook():
    """A CuPy memory hook keeping the peak of the bytes in use from CuPy's pool."""
    import cupy as cp

    class PoolPeak(cp.cuda.MemoryHook):
        name = "PoolPeak"

        def __init__(self):
            self.current = self.peak = 0

        def malloc_postprocess(self, **kwargs):
            self.current += kwargs["mem_size"]
            self.peak = max(self.peak, self.current)

        def free_postprocess(self, **kwargs):
            self.current -= kwargs["mem_size"]

    return PoolPeak()


def compare(pore, ours, theirs):
    """How close two partitions are: pore counts, voxels with the same id
    (ids line up when the marker sets match), and pore-size percentiles."""
    a, b = ours[pore], theirs[pore]
    va = np.bincount(a)[1:]
    vb = np.bincount(b)[1:]
    pct = [10, 50, 90]
    return {
        "pores_ours": int(ours.max()), "pores_porespy": int(theirs.max()),
        "same_id_voxels": round(float((a == b).mean()), 4),
        "eq_diameter_p10_p50_p90_ours": np.percentile(eq_diameter(va[va > 0], pore.ndim), pct).round(2).tolist(),
        "eq_diameter_p10_p50_p90_porespy": np.percentile(eq_diameter(vb[vb > 0], pore.ndim), pct).round(2).tolist(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--ndim", type=int, choices=[2, 3], default=3, help="2: a size x size image")
    ap.add_argument("--porosity", type=float, default=0.2)
    ap.add_argument("--blob", type=float, default=4.0)
    ap.add_argument("--slabs", type=int, default=None)
    ap.add_argument("--halo", type=int, default=64)
    ap.add_argument("--method", choices=["frontier", "sweep"], default="frontier")
    ap.add_argument("--backend", choices=["cuda", "numpy"], default="cuda")
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--edt-tile", type=int, default=None,
                    help="tiles of the distance transform: automatic by default, 0 = never")
    ap.add_argument("--porespy", action="store_true", help="also run porespy.filters.snow_partitioning")
    a = ap.parse_args()

    from snow_gpu import segment
    if a.backend == "cuda":
        import cupy as cp
        pore = synthetic(a.size, a.porosity, a.blob, 0, cp, a.ndim).get()
    else:
        pore = synthetic(a.size, a.porosity, a.blob, 0, np, a.ndim)

    best, res = None, None
    for _ in range(max(1, a.repeat)):
        hook = _pool_peak_hook() if a.backend == "cuda" else None
        if hook is not None:
            import cupy as cp
            cp.get_default_memory_pool().free_all_blocks()
            hook.__enter__()
        try:
            t = time.perf_counter()
            res = segment(pore, backend=a.backend, n_slabs=a.slabs, halo=a.halo, method=a.method,
                          edt_tile=a.edt_tile)
            dt = time.perf_counter() - t
        finally:
            if hook is not None:
                hook.__exit__(None, None, None)
        if best is None or dt < best[0]:
            best = (dt, res.timings, hook.peak if hook is not None else None)
    report = {"size": a.size, "ndim": a.ndim, "voxels": int(pore.size), "porosity": round(float(pore.mean()), 4),
              "method": a.method, "pores": int(len(res.peak_coords)), "snow": res.stats,
              "max_dt": round(res.max_dt, 2), "snow_gpu_s": round(best[0], 2),
              "steps_s": {k: round(v, 2) for k, v in best[1].items()}}
    if best[2] is not None:
        from snow_gpu.pipeline import slab_bounds
        n_slabs = res.stats.get("slabs") or a.slabs or 1
        rows = max(a1 - a0 for _, _, a0, a1 in slab_bounds(pore.shape[0], n_slabs, a.halo))
        slab_voxels = rows * int(np.prod(pore.shape[1:]))
        report["gpu_pool_peak_gib"] = round(best[2] / 2**30, 2)
        report["gpu_bytes_per_slab_voxel"] = round(best[2] / slab_voxels, 1)

    if a.porespy:
        import porespy as ps
        t = time.perf_counter()
        snow = ps.filters.snow_partitioning(pore, r_max=4, sigma=0.4)
        report["porespy_snow_s"] = round(time.perf_counter() - t, 2)
        report["speedup"] = round(report["porespy_snow_s"] / best[0], 1)
        report["comparison"] = compare(pore, np.asarray(res.labels), snow.regions)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
