# Reproduce the surface comparisons

The separate [ink evaluation](INK.md#reproduce-the-results) includes an offline check and an optional full replay.

## Setup

Use Linux with Python 3.11 and the [pinned versions](../requirements.txt). Run from the repository root. All paths below are relative to that directory. No credentials, GPU, remote tracking system or other project checkout are needed for local processing. The published inputs must be available on disk.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s tests -v
```

## Inputs

See [sources and rights](SOURCES.md). In the data browsers, open the segment files under ink predictions. Copy the matching mesh directory from each segment into `inputs/`. Select the **May 2025** scan version even when a newer reconstruction is available. Each directory must include x.tif, y.tif, z.tif and meta.json.

```text
inputs/
  20261007213123-on-20250521140437-8.64um.tifxyz/
  20261028110559-on-20250521133212-8.64um.tifxyz/
  PHerc0343/m7.zarr/0/
  PHerc0306B/m7.zarr/0/
```

Use a fresh sparse mirror of M7. The reference runs used z chunk indices 49–57 and 42–50 respectively with absent chunks left at the array fill value. A full array can behave differently near the window edges. There are 14,050 nonempty chunk files in the manifest. The optional fetcher reads from the official S3 public bucket and verifies each file against SHA-256. It requires the two meshes to be present first. Its network branch has not been independently tested. Skip it if using a local mirror. Budget approximately 4.61 GB for the M7 chunks plus dependencies and outputs.

```bash
# Optional download
python -m benchmark.inputs inputs --fetch-m7
```

Validate all local files and check for unexpected chunks in the two bands.

```bash
python -m benchmark.inputs inputs
python -m benchmark.slabs inputs/PHerc0343/m7.zarr/0 inputs/PHerc0306B/m7.zarr/0 | diff - benchmark/slabs.sha256
```

## Run

Choose a new destination. The runner reads the full reference for seed extraction and scoring. The tracking code never imports the evaluation package. Both signs and all controls run automatically.

```bash
python -m benchmark inputs run
python -m benchmark.selection inputs run run/selection.json
diff benchmark/metrics/selection.json run/selection.json
```

The first command checks [488 reference hashes](../benchmark/outputs.sha256) after producing the outputs. The second runs the supplementary comparison. Both matched on our Linux CPU replay with cached inputs. The six bands took about 159 seconds through per-band scoring and XY generation on shared storage, excluding input verification, aggregate reports and the supplementary test. Runtime depends on filesystem caching. If hashes differ across platforms, compare decoded coordinates, scores and package versions before accepting the result. Graphics and floating-point encodings can differ.

The endpoint chart can be regenerated from aggregate metrics alone with `python -m benchmark.plot`. This rewrites docs/comparison.png.

## Inspect the outputs

* Each band has a directory named for its object and zero-based edge row. Within each, 1 and -1 denote growth direction. Each contains control strips, front.tifxyz, checked.tifxyz, support.tif and fixed-frame paths.npz. The benchmark recomputes the first filter for inspection without storing a separate trimmed strip. The single-strip CLI saves all three variants.
* Open review.png for all methods. Green marks agreement within three voxels, amber marks errors above three through ten, red marks larger errors and black indicates unscored positions. The maps progress away from the seed.
* Open xy.png for intersections of triangularized meshes with a common XY plane. Each of the six bands shows both signs at the 25th, 50th and 75th column percentiles of the sixth new reference row, for 36 matched views. Each pane spans 120 voxels. Gray is predicted M7 evidence. The four columns show reference, nearest peak, advancing front and the first filter. Blank segments can denote rejection or a strip that leaves the plane.
* Each metrics.json includes all methods and paired block intervals. For counts.json the triples are number evaluated, number within three, number above ten. Retained subsets use the front mask for each method, so this comparison favors the front. For return.json the outer order is checked then nearest on that mask, each with all rows then last row. For selection.json the outer order is uniform, minimum support and checked. The first two contain expected counts under uniform tie breaking.

The distributed [aggregate results](../benchmark/metrics) contain no individual mesh coordinates. The benchmark generates detailed geometry locally. Review the source terms before releasing any such output.

## Three-scroll comparison

This smaller experiment can run independently of the six full-width bands. Start in the same environment with the base requirements. Supply the two mesh folders listed above plus `inputs/20261028201525-on-20250821151803-9.362um.tifxyz/` from [PHerc0211](https://scrollprize.org/data_browser/PHerc0211). Use the original registration. The manifest checks all twelve coordinate and metadata files. The optional fetch downloads about 715 MB of public CT and M7 keys into inputs/ and inputs/native/ and never replaces a file. The CT cache is sparse. Restrict it to the listed cases.

The [upstream solver](https://github.com/nestorvfx/RectoLocalScrollSolvers) is separate, MIT, copyright 2026 nestorvfx. Use an inspected checkout of the exact revision. No weights, VC3D installation, SurfNet code execution or GPU are needed for the frame comparison. Only the external comparator requires PyTorch. The test environment used PyTorch 2.8.0+cu128 in CPU mode. The smaller CPU wheel below is an alternative build. A fresh network install has not been independently exercised.

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
git clone https://github.com/nestorvfx/RectoLocalScrollSolvers.git inputs/solver
git -C inputs/solver checkout --detach 54435f432b755469c4214105037507f667dd18f9
python -m benchmark.cache inputs inputs/native --fetch
python -m benchmark.cache inputs inputs/native
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python -m benchmark.compare inputs inputs/native inputs/solver run
```

Use an empty destination. The driver runs Ribbon, then one fresh CPU process per Recto case with two Torch threads. It repeats just the six PHerc0211 strips with upstream calibration. The reference execution used separate SLURM tasks for these processes. Open `run/report-default/index.html` and `run/report-calibrated/index.html`. The corresponding community.json files should be compared with [the recorded metrics](../benchmark/metrics). The paired reports reuse identical geometry on the other two objects.

The solver's CPU optimization can vary between systems. For example, two additional CPU runs on PHerc0343 at positive rows 39 and 60 gave 3 and 60 hits versus 3 and 59 in the primary batch. Severe misses at row 39 varied from 92 to 102. We observed exact Ribbon replay. The comparison rejects incomplete cache reads. If an upstream run queries an additional chunk, review its provenance, complete the local cache and rerun in a fresh directory. Keep any new hashes with the reproduction record. No incomplete frame was scored.

Run `python -m benchmark.strips` to regenerate the all-strip chart from saved counts. The matched benchmark writes both signs in growth order, unlike the general CLI that preserves original row order. Use the supplied scoring commands for each protocol.
