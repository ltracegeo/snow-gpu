# snow-gpu

GPU replacement for PoreSpy's SNOW pore partitioning (`porespy.filters.snow_partitioning`)
for large micro-CT volumes. It splits the pore space of a binarised rock image into
individual pores, using the same peak-finding and trimming rules as PoreSpy 3.x, and runs
every voxel-heavy step on CUDA GPUs. The volume is processed in z-slabs, so it scales
across all GPUs of a node and to volumes larger than GPU memory.

```
pass 1 (GPU, per slab)          host                          pass 2 (GPU, per slab)
distance transform ─► peaks ─►  trim saddle points ─►         distance transform ─► watershed ─► labels
(blur, r_max ball)              trim nearby peaks             (frontier CUDA kernel)
                                → global marker ids
```

## Install

```bash
uv add "cupy-cuda12x[ctk]"            # or: pip install "cupy-cuda12x[ctk]"
pip install -e ".[gpu,io,test,compare]"   # from this folder; or `uv sync --extra gpu --extra io --extra test --extra compare`
```

If kernels fail to compile with errors in system headers such as `/usr/include/cuda_bf16.h`
(`no instance of overloaded function "__half::__half"`), CuPy is mixing the NVRTC of its pip CUDA
packages with the headers of a system CUDA toolkit: without `CUDA_PATH`, CuPy takes its CUDA
folder from the `nvcc` on the PATH. Point `CUDA_PATH` at the headers of the pip runtime package
installed with that NVRTC, e.g. `export CUDA_PATH=$(python -c "import nvidia.cuda_runtime as m,
os; print(os.path.dirname(m.__file__))")`.

Use `cupy-cuda12x`, not `cupy`: plain `cupy` is a source package that tries to compile CuPy
against your system CUDA. The `[ctk]` extra installs the CUDA libraries from PyPI, so only
the NVIDIA driver is needed. Then:

```bash
pytest -m gpu -v      # CUDA kernels must give exactly the same labels as the CPU versions
pytest -v             # everything; the PoreSpy comparison test runs if porespy is installed
```

PoreSpy is not a dependency: only the comparison test and the benchmark use it (the `compare` extra).

## Use

```bash
snow-gpu segment rock.npy labels.npy --slabs 6 --halo 64 --table pores.csv -v
```

* Input: `.npy`, `.tif`, `.zarr` or `.raw` (`--shape Z,Y,X --dtype uint8`). Memory-mapped
  when the format allows.
* Pore definition: nonzero voxels by default. You can also use `--pore-value 1`, or
  binarise a greyscale volume with `--threshold T --pore-below`.
* SNOW parameters: `--r-max 4 --sigma 0.4` (PoreSpy defaults).
* Output: int32 labels (0 = solid), memory-mapped `.npy`, `.tif` or `.zarr`.
* `--table`: per-pore CSV with the marker centroid, inscribed radius and volume
  (scaled by `--voxel-size`).

```python
from snow_gpu import segment
res = segment(pore_mask, n_slabs=6, halo=64)        # r_max=4, sigma=0.4
res.labels, res.volume, res.inscribed_radius, res.stats, res.timings
```

2D images (y, x), such as thin sections, work too: `segment(image)` returns 2D labels, splits
the image into y-slabs, and its `peak_coords` are (y, x). It runs the image as a (y, 1, x)
volume and leaves the size-1 axis out of every step (2D blur, disk-shaped max filter, 8-connected
peak clusters, 4-connected watershed), so it gives the markers of PoreSpy's 2D SNOW with 2D work.

Slurm: `sbatch scripts/segment_slurm.sh rock.npy labels.npy`. The script also shows a job
array with one volume per node.

## Agreement with PoreSpy SNOW

| step | PoreSpy 3.3 | snow-gpu |
|------|-------------|-------------|
| distance transform | `edt` (float32) | CuPy EDT (float32) |
| blur + peaks | Gaussian σ, max filter with `ps_round(r_max)`, solid set to 2 | same, on the GPU |
| trim saddle points | per-peak dilation loop | sparse reformulation, same result (below) |
| trim nearby peaks | nearest-neighbour rule on cluster centroids | same rule |
| markers | 26-connected peak clusters | same, same ids (raster order) |
| watershed | skimage priority queue on −dt | level-by-level flooding (255 levels, 16-bit tie-break) |

Validation, run on CPU here (`tests/test_cpu.py`):

* **Markers:** identical voxels and ids to a line-by-line transcription of PoreSpy's code
  (`tests/porespy_ref.py`), on sphere packs and blob-like rocks, with 1 or 3 slabs.
* **Final partition** on a 160³ blob rock, compared with that transcription plus the
  skimage watershed call PoreSpy makes: same number of pores (706), 97.6% of pore voxels
  with the same pore id, and equivalent-diameter percentiles p10/p50/p90 of
  6.97/11.42/17.22 vs 7.01/11.44/17.18 voxels.
* **Real PoreSpy:** `test_against_installed_porespy` runs this comparison wherever PoreSpy is
  installed, and `python benchmarks/bench.py --porespy` reports it alongside the timings.

Known differences:

* PoreSpy drops a peak whose plateau needs more than 20 dilation steps to resolve; this
  version always resolves it. This only matters for very wide, perfectly flat plateaus.
* For oddly shaped peak clusters whose floored centroid is not a peak voxel, the
  nearby-peak rule uses the cluster's max distance instead of the distance at the centroid.
* On the GPU, the Gaussian filter can round differently in the last bit, which can flip an
  exact tie between neighbouring peak voxels. That affects a handful of peaks at most
  (checked by the GPU tests).
* Watershed boundaries along flat ridges of the distance map are ambiguous. skimage itself
  changes ~5% of voxels when 0.001 of noise is added.

## Watershed kernels

`--method frontier` (default). Voxels are bucketed by level once. At each level, only the
voxels that can change are visited: voxels of that level touching a labelled voxel are
seeded, then breadth-first waves spread labels into unlabelled voxels at or below that
level. Each voxel takes the label of its lowest-valued labelled neighbour, as the sweep
kernel does. The work is proportional to the pore volume.

`--method sweep` is the previous kernel. Each sweep updates the whole slab, and it takes
about 1,200 sweeps at 256 levels. It is kept for comparison.

The two agree on 99.8% of voxels. On CPU (NumPy) at 128³, the frontier version takes
0.34 s against 45 s for the sweep version, about the same time as skimage (0.45 s). GPU
timings depend on your hardware: run the benchmark with each method.

## Slabs, halo and memory

**Halo:** each slab is processed with `halo` extra slices on each side. It must be ≥
`r_max + 4σ + 2` (enforced), and larger than the biggest pore so labels match a
single-volume run. The run warns when `halo < 1.5 × max distance`.

**GPU memory**, per voxel of slab + halo:

| stage | approx. bytes/voxel |
|-------|---------------------|
| pass 1 (EDT, blur, max filters, peak data) | ~25, plus the distance transform (below) |
| pass 2 frontier watershed | ~11 while quantising, then 6 + 12 × porosity |
| pass 2 sweep watershed | ~20 |

Pass 1 is the peak. Use more slabs (`--slabs 12`, `18`, …) for larger volumes: extra slabs
queue up, one per GPU at a time. Each slab must also have fewer than 2³² voxels. Host RAM
only holds the sparse peak data, because the input and output are memory-mapped. These
figures are estimates: `benchmarks/bench.py` reports the measured GPU peak per slab voxel.

**Distance transform tiles.** CuPy's `distance_transform_edt` pads its input to a cube (3D)
or a square (2D) whose side is the largest side of the input, rounded up to a multiple of 32
(`_determine_padding` in `cupyx/scipy/ndimage/_pba_3d.py` and `_pba_2d.py`, CuPy 13 and 14). Per
voxel of that cube it allocates two buffers of encoded coordinates, 4 bytes each up to 1024 voxels
per side in 3D (32768 in 2D) and **8 bytes beyond**, plus a 1-byte padded copy of the input when it
pads, and a 4-byte result per voxel of the input. Measured: 12.0 GiB for 1024³, and 9.6 GiB for a
160 × 1024 × 1024 slab of it; 1200³ needs about 35 GiB. So a thin slab of a wide volume costs
about as much as the whole cube, and volumes beyond 1024 voxels per side cost twice as much per
voxel (`edt.padded_bytes`).

`segment(edt_tile=None)` (the default) therefore transforms a slab at once only when its padded
cube fits in the free GPU memory, which keeps CuPy's speed, and otherwise in tiles that fit
(`edt.py`): cubes (squares in 2D) with a 32-voxel border, whose cores are copied into the result.
The result is identical to the whole transform: a tile can only over-estimate a distance, and
every core value up to the border width is exact; a tile with a larger value is computed again
with a border wider than that value, which makes it exact. Tiling repeats the work of the
borders (about 20% for 1000-voxel tiles, 40% for 512) and only applies to slabs that would not
fit otherwise. `edt_tile=0` never tiles; an integer forces tiles of that size. `Result.stats`
reports `edt_tiles` and `edt_retries` (pass 1).

## Project layout

```
src/snow_gpu/
  markers.py     EDT, peaks, SNOW saddle/nearby-peak trimming (sparse, slab-aware)
  edt.py         distance transform in tiles when CuPy's padded cube does not fit
  watershed.py   frontier watershed (NumPy + CUDA), sweep watershed (NumPy + CUDA)
  pipeline.py    two-pass slab pipeline, multi-GPU scheduling
  io.py          memory-mapped .npy/.tif/.zarr/.raw input and output
  cli.py         `snow-gpu segment`
tests/           CPU tests, GPU tests, PoreSpy transcription used as reference
benchmarks/      synthetic benchmark with optional PoreSpy timing and comparison
scripts/         Slurm job script
```

## Roadmap

* Network extraction (the `regions_to_network` part of PoreSpy's `snow2`). Throats are
  pairs of different labels on adjacent voxels; their areas, pore volumes and inscribed
  sizes are GPU reductions, and they fit the slab scheme.
* Lower pass-1 memory: fuse the blur, max filter and peak test into one kernel.
* Measure the real GPU memory of each pass per slab voxel (`benchmarks/bench.py` now reports it)
  and update the table above.
