# Repair a gap between two known edges

A short break in a mesh can leave two good edges with a difficult join in the middle. Ribbon Bridge grows from both edges, blends the two strips and uses local M7 evidence to move the blend along its normal. The output is a separate tifxyz proposal in the original scan coordinates.

**Use this when both edges belong to the same registered grid.** Supply the three rows before the gap and the three rows after it. Each must have the same number of corresponding columns (13 to 166), a 20-voxel nominal pitch and the same increasing row order. Leave exactly 12 missing rows between them. At 8.64 µm this is about 2.07 mm of missing samples. Choose the correspondence and sheet before running the command. The code uses the order you supply.

```bash
python -m ribbon.bridge before.tifxyz after.tifxyz m7.zarr/0 proposal.tifxyz
```

The output preserves all six anchor rows. For 13 input columns it proposes 12 × 9 interior vertices, leaving two margin columns per side open for inspection. Review the join against CT before merging. The [88 KB model](../ribbon/models/bridge.npz) runs on CPU with the existing Ribbon dependencies. The command expects local level-zero M7 chunks using slash-separated Zarr v2 keys. It stops on a missing queried chunk.

## Try a repair on PHerc. 211

[Explore the interactive guide](https://ofirshahar.github.io/vesuvius-ribbon/guide/)

After [installation](../README.md#quick-start), review the [source terms](SOURCES.md) and run this on CPU. The command checks the same 64.8 MB of public files as the one-sided demo. It reuses downloaded inputs.

```bash
python -m benchmark.bridge.demo --fetch
```

Open `run/bridge-demo/10/bridge.tifxyz` alongside `half.tifxyz` from the same directory. The first uses Bridge and the second joins two six-row extensions. The directory also contains the actual anchor meshes. To reproduce just that repair, use

```bash
python -m ribbon.bridge run/bridge-demo/10/before.tifxyz run/bridge-demo/10/after.tifxyz inputs/native/m7 run/proposal.tifxyz
```

For native CT comparisons, download 1.17 GB total including the first step. Open `run/bridge-views/overview.png` and compare the full-resolution textures and XY sections.

```bash
python -m benchmark.bridge.demo --fetch --views --out run/bridge-views
```

### What to look for

We hid rows 62 through 73 on the same PHerc. 211 segment as the one-sided demo. We used the frozen model on two wider strips with 166 and 94 input columns. Each strip is processed in one pass. Of 30 adjacent evaluation windows, two lacked complete anchors at columns 182 and 183. We left that interval open. Both methods used identical inputs and predicted the same 3,024 interior sites.

| Method | Within 3 voxels | Over 10 voxels |
|---|---:|---:|
| Straight interpolation | 1,166 (38.56%) | 630 |
| Halfway join | 2,472 (81.75%) | 27 |
| Bridge | **2,604 (86.11%)** | **24** |

Bridge gained 132 close sites. It improved 18 windows, tied on two and lost on eight. These adjacent windows illustrate how the tool works on a familiar segment. We report the separate multi-scroll evaluation below.

The fixed XY sections use row 68 at columns 45, 115, 185 and 255. Column 185 is inside the skipped interval. We also show the centers of the windows with the largest gain (43) and loss (97). Compare the pronounced bend in `xy-68-97.png` against the published mesh before accepting a repair. Each view shows the same CT plane and contrast for both methods. A line shows the intersection of that plane with the mesh.

## Results on published surfaces

We masked 12 rows of each ATLAS-15k patch and supplied both methods the same boundaries and M7 predictions. The strongest simple baseline grew six rows of Ribbon from each side and joined them at the midpoint. The primary measure is the fraction of interior vertices within three native voxels of the withheld trace. A large error exceeds ten voxels.

![Paired changes for every evaluated patch, including declines](bridge.png)

| Test scroll | Scored patches | Within 3, half → Bridge | Over 10, half → Bridge | All four corners within 3, half → Bridge |
|---|---:|---:|---:|---:|
| PHerc. 800 | 305 | 79.18% → 82.11% | 4.19% → 1.20% | 60.13% → 64.86% |
| PHerc. 1203 | 61 | 77.91% → 80.34% | 5.60% → 1.61% | 62.54% → 65.24% |
| Equal scroll mean | 366 | 78.55% → 81.22% | 4.90% → 1.41% | 61.34% → 65.05% |

Across 39,528 vertices, the count of large errors fell from **1,749 to 502**. Close counts improved on 253 patches, tied on 21 and declined on 92. The largest decline was 59 of 108 sites. A smooth join still needs review. Median absolute error in the length of the central row step fell from 2.15 to 0.19 voxels, averaging the two scroll medians of per-patch median errors. Simple blending also made a smooth join (0.17 voxels) but placed only 75.06% of vertices within three voxels.

### How we tested it

The two training scrolls supplied 155 patches from PHerc. 175A and 122 from PHerc. 306B. We selected the method on development data, locked the evaluation and froze all test predictions before scoring. PHerc. 800 and PHerc. 1203 were held out from fitting Bridge and had appeared in earlier one-sided experiments. Each test uses a real traced surface with an artificially hidden gap. The unknown overlap of M7 training with these traces and the known column alignment matter when interpreting the results.

Each crop is the central 18 × 13 region of the [subsampled ATLAS grid](ATLAS.md), with starting indices rounded down. We score rows 3–14 and columns 2–10 inclusive using [local bilinear distance](../benchmark/score.py). Of 396 and 79 candidate test patches, 351 and 75 had complete crops. Requiring every M7 chunk used by the methods and controls left 305 and 61. We publish the [fixed cohort](../benchmark/bridge/cohort.json) to reproduce this coverage. The offline table includes all eligible patches.

We first averaged within scroll, then equally across scrolls. Changes use unrounded scores. Our paired bootstrap resampled occupied 512-voxel cubes separately within each scroll, using the trace vertex at [9, 6], 10,000 draws and seed 20261228. The gain was **2.68 percentage points** (95% interval +0.52 to +4.11). At 1,024 voxels the interval was +0.17 to +4.13. The smaller PHerc. 1203 sample covered 14 blocks at 512 voxels and its own interval included zero (−1.50 to +4.78). These intervals describe spatial variation on the two tested scrolls.

The [baseline suite](../benchmark/bridge/controls.py) includes forward and reverse growth, the halfway join, a weighted blend, linear and cubic interpolation, and independent M7 corrections of the straight and blended surfaces. We compared against the highest equal-scroll within-three score in this group. Two additional path optimization variants are reported separately. All use the same eligible cases. The comparison is internal to Ribbon.

### What the model learns

For missing row i, counting from 1 to 12, take a weighted mean of the two full growth passes with weight i/13 on the reverse pass. At each point, sample a 29-level normal profile and the mean profile across a 5 × 5 tangent grid. Combine those with local shape and directional disagreement features. A [small convolutional network](../benchmark/bridge/train.py) estimates a signed displacement along the normal, clipped to ±12 voxels. The [training target](../benchmark/bridge/cases.py) approximates the intersection of that normal with the local reference tangent plane. No ink predictions or absolute position features enter the network.

## Reproduction

For a quick check from the repository root, use the [Ribbon environment](REPRODUCE.md#setup). These two commands use only the [included scores and anonymous block IDs](../benchmark/bridge/metrics.json).

```bash
python -m benchmark.bridge.stats
python -m benchmark.bridge.plot run-bridge.png
```

For a full replay use the prepared data from [ATLAS development](ATLAS.md#reproduce) and [held-out evaluation](RISK.md#reproduce-on-a-cpu). See [credits and data terms](SOURCES.md). If preparing from the listed Parquet shards, run the first two commands with PyArrow 26.0.1 and the existing M7 mirrors. Adding `--fetch-m7` explicitly downloads the respective M7 subset. Skip preparation if the folders already exist.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmark.atlas_inputs inputs/atlas-source inputs/atlas
python -m benchmark.atlas_inputs inputs/atlas-source inputs/test --transfer
python -m benchmark.bridge test inputs/test run/bridge-test
python -m ribbon.bridge run/bridge-test/PHerc0800/before.tifxyz run/bridge-test/PHerc0800/after.tifxyz inputs/test/PHerc0800/m7.zarr/0 run/bridge-demo.tifxyz
```

The replay uses the fixed cohort and writes a pair of example anchors per test scroll. For retraining use a separate PyTorch environment. We used PyTorch 2.8.0+cu128 running on CPU with NumPy 2.4.6, seed 521, batch size 16 and 1,070 updates. The following example installs CPU wheels. Platform differences may affect the last digits.

```bash
python -m benchmark.bridge dev inputs/atlas run/bridge-dev
python3.11 -m venv run/bridge-env
run/bridge-env/bin/python -m pip install numpy==2.4.6
run/bridge-env/bin/python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
run/bridge-env/bin/python -m benchmark.bridge.train run/bridge-dev run/rebuilt.npz
python -m benchmark.bridge test inputs/test run/bridge-repeat --model run/rebuilt.npz
```
