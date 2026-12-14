"""Command-line interface: ``snow-gpu segment INPUT OUTPUT [options]``."""
import argparse
import csv
import json
import logging
import sys
import time

import numpy as np

from .io import create_output, open_volume
from .pipeline import segment


def _pore_fn(args):
    if args.pore_value is not None:
        v = args.pore_value
        return lambda a: a == v
    if args.threshold is not None:
        t = args.threshold
        return (lambda a: a < t) if args.pore_below else (lambda a: a >= t)
    return lambda a: a != 0


def _parse_shape(s):
    return tuple(int(x) for x in s.split(",")) if s else None


def main(argv=None):
    p = argparse.ArgumentParser(prog="snow-gpu",
                                description="GPU SNOW-style pore partitioning for micro-CT volumes")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("segment", help="partition the pore space into individual pores")
    s.add_argument("input", help=".npy, .tif, .zarr or .raw (z, y, x)")
    s.add_argument("output", help="labels: .npy, .tif or .zarr (int32)")
    g = s.add_argument_group("what counts as pore (default: nonzero voxels)")
    g.add_argument("--pore-value", type=float, help="pore voxels equal this value")
    g.add_argument("--threshold", type=float, help="binarise greyscale at this value")
    g.add_argument("--pore-below", action="store_true",
                   help="with --threshold: pores are darker than the threshold")
    s.add_argument("--shape", help="Z,Y,X for .raw input")
    s.add_argument("--dtype", help="dtype for .raw input, e.g. uint8")
    s.add_argument("--r-max", type=int, default=4, help="peak search radius (voxels)")
    s.add_argument("--sigma", type=float, default=0.4, help="Gaussian smoothing of distance map")
    s.add_argument("--method", choices=["frontier", "sweep"], default="frontier",
                   help="watershed kernel (frontier is faster and uses less memory)")
    s.add_argument("--levels", type=int, default=256, help="grey levels (sweep method only)")
    s.add_argument("--slabs", type=int, help="number of z-slabs (default: one per GPU)")
    s.add_argument("--halo", type=int, default=48, help="slab overlap, > largest pore (voxels)")
    s.add_argument("--devices", help="GPU ids, e.g. 0,1,2,3,4,5 (default: all)")
    s.add_argument("--backend", choices=["cuda", "numpy"], default="cuda")
    s.add_argument("--voxel-size", type=float, default=1.0, help="for the pore table")
    s.add_argument("--table", help="write per-pore CSV (id, peak z/y/x, radius, volume)")
    s.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(message)s")

    vol = open_volume(args.input, _parse_shape(args.shape), args.dtype)
    if vol.ndim != 3:
        sys.exit(f"expected a 3D volume, got shape {vol.shape}")
    out = create_output(args.output, vol.shape)
    devices = [int(d) for d in args.devices.split(",")] if args.devices else None

    t0 = time.perf_counter()
    res = segment(vol, out, pore_fn=_pore_fn(args), n_slabs=args.slabs, halo=args.halo,
                  r_max=args.r_max, sigma=args.sigma, method=args.method,
                  n_levels=args.levels, backend=args.backend, devices=devices)
    if hasattr(out, "flush"):
        out.flush()
    total = time.perf_counter() - t0

    if args.table:
        vs = args.voxel_size
        with open(args.table, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["pore_id", "peak_z", "peak_y", "peak_x",
                        "inscribed_radius", "volume"])
            for i, (c, r, v) in enumerate(zip(res.peak_coords, res.inscribed_radius,
                                              res.volume), start=1):
                w.writerow([i, *c.tolist(), float(r) * vs, int(v) * vs ** 3])

    print(json.dumps({"pores": int(len(res.peak_coords)), "max_dt": res.max_dt,
                      "snow": res.stats,
                      "shape": list(vol.shape),
                      "timings_s": {k: round(v, 2) for k, v in res.timings.items()},
                      "total_s": round(total, 2)}, indent=2))


if __name__ == "__main__":
    main()
