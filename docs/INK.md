# Ink detection after surface extension

[Back to Ribbon](../README.md) · [Reproduce the results](#reproduce-the-results) · [Per-window scores](../benchmark/metrics/ink-windows.json)

In a **recent follow-up** to our submission, we tested how the choice of surface extension algorithm affects ink detection. A surface determines which CT voxels reach the reader. By changing the extension while keeping the seed, scan, detector and labeled sites fixed, we can measure how much that choice matters.

On PHerc. 841, Reader V3 distinguished published ink and blank labels better on Ribbon extensions than on extensions from our two-row control. **PHerc. 1447 was effectively tied.** The two-scroll mean improved by 0.0385 ROC AUC, and the size of that gain depended on one small mesh.

![Reader V3 and V4 changes with paired spatial intervals](ink.png)

We used the [originally submitted version of Ribbon](https://github.com/OfirShahar/vesuvius-ribbon/tree/1652920be34b43acf37e3023423f00db3c3f12a6). We left both trackers and readers frozen. The comparison isolates the growth rule. The learned stopping model was off. The baseline is the [internal rolling control](https://github.com/OfirShahar/vesuvius-ribbon/blob/1652920be34b43acf37e3023423f00db3c3f12a6/benchmark/controls.py), which updates its tangent frame every two rows. The [separate PHerc. 211 experiment](WIDE.md) compares against Recto.

## Results

Higher within-window ROC AUC means that the detector more often ranks labeled ink above labeled blank material. Reference scores use the known surface and the same reader. The last column is the change from the internal control to Ribbon.

| Reader | Scroll | Windows | Reference | Two-row control | Ribbon | Change |
|---|---|---:|---:|---:|---:|---:|
| V3 | PHerc. 841 | 52 | 0.7899 | 0.6363 | 0.7111 | +0.0748 |
| V3 | PHerc. 1447 | 186 | 0.7898 | 0.7828 | 0.7850 | +0.0022 |
| V3 | Equal scroll mean | 238 | 0.7899 | 0.7095 | 0.7480 | +0.0385 |
| V4 | PHerc. 841 | 52 | 0.7790 | 0.6529 | 0.6996 | +0.0467 |
| V4 | PHerc. 1447 | 186 | 0.7676 | 0.7648 | 0.7590 | −0.0058 |
| V4 | Equal scroll mean | 238 | 0.7733 | 0.7088 | 0.7293 | +0.0204 |

The primary Reader V3 change had a paired spatial bootstrap 95% interval of **+0.0179 to +0.0570**. Separately, the intervals were +0.0353 to +0.1101 on PHerc. 841 and −0.0087 to +0.0137 on PHerc. 1447. Ribbon won 34 of 52 and 92 of 186 V3 windows, respectively.

The V4 mean change had a 95% interval of +0.0042 to +0.0359. Changes are calculated before rounding. The known mesh gave the highest AUC on both scrolls and serves as a reference for each reader.

## How the comparison works

We chose Reader V3 as the primary measure before the pilot and included the 18 pilot windows in the final analysis. Our local decision rule required a gain of at least 0.02 on the equal-scroll mean, positive changes on both scrolls, a positive lower bound at 512 voxels, a positive V4 mean change and at least 80% input coverage. On each scroll, the V3 reference had to reach 0.70 and outperform reversed depth. These were internal criteria. The study was neither externally preregistered nor blind.

1. Lay out disjoint scoring regions within each of five registered meshes. Keep complete 14 × 14 grids at nominal 20-voxel spacing with at least 300 supervised locations in the interior. Give both trackers the same three initial rows and the same public M7 surface predictions. Withhold the other eleven rows.
2. Grow the two extensions, then sample the native CT in 17 layers on each mesh. Run the same frozen reader on each 256 × 256 rendering. Score the interior of the extension only. Include a reference-surface arm and a reversed-depth reference control.
3. Project the published label locations onto each proposed surface locally, allowing up to two mesh spacings of adjustment in each direction to accommodate tangential drift. This alignment happens during scoring. It never guides tracking or reader inference. Retain large geometric errors. A second analysis using the original grid locations gave a V3 change of +0.0355.
4. Of 351 candidate windows, four lacked complete CT. Another 109 had fewer than 25 samples of at least one class. Score the same 354,551 labeled locations in 238 windows across all methods. Count ties as half. Average AUC over windows within a mesh, then meshes within a scroll, then the two scrolls equally.
5. Resample occupied 512-voxel blocks within each scroll, keeping all methods and meshes at a location together. Anchor blocks at local grid point [7,6]. Use 10,000 replicates with seed 20261227. Redraw replicates missing an entire mesh. This required 1,422 redraws on PHerc. 841. With 1,024-voxel blocks, the V3 interval was +0.0185 to +0.0562. The V4 interval then crossed zero.

**Ribbon placed more vertices within three voxels of the reference and fewer beyond ten voxels on both scrolls.** We measured geometric agreement separately at 72 interior vertices on each of the 351 grids, including those excluded from the ink analysis.

| Scroll | Vertices | Within 3, control → Ribbon | Over 10, control → Ribbon |
|---|---:|---:|---:|
| PHerc. 841 | 5,184 | 2,186 → 2,407 | 1,176 → 914 |
| PHerc. 1447 | 20,088 | 14,258 → 14,439 | 1,489 → 1,349 |

## How sensitive is the result?

The three PHerc. 841 meshes overlap one patch. Its six tiles come from the [Lift9 evaluation](https://github.com/andreBurnt/stos-9um-3d-ink/tree/4f3599d25e31e4e59a9fc49f2f9e5a2c59813dc2), selected for coverage and ink prevalence. Window counts overstate the number of independent regions.

The smallest PHerc. 841 mesh (`20260221022814-auto_grown_20260220174252405`) contributed eight windows. Its V3 change was +0.1702, compared with +0.0304 and +0.0239 on the other two meshes. Omitting it in an exploratory check reduced the two-scroll gain to **+0.0146** with a 95% interval of **−0.0147 to +0.0426**. Weighting all windows equally within each scroll gave +0.0260.

Individual extensions can be much worse. On PHerc. 841 window 32, V3 scored 0.234 on Ribbon and 0.728 on the control. This example was picked after inspecting the results.

These intervals describe variation within the tested regions of two fixed scrolls. Both were familiar from earlier ink experiments. Overlap with upstream model training and shared evidence between labels, traces and readers are possible.

## Reproduce the results

### Offline check

Run from the repository root with Python 3.11 and NumPy 2.3.5. The first two commands require no other packages or network access. The last command also uses OpenCV from [requirements.txt](../requirements.txt).

```bash
python -m benchmark.ink
python -m benchmark.ink --json
python -m benchmark.ink.plot run/ink-summary.png
```

The [window table](../benchmark/metrics/ink-windows.json) includes excluded candidates. `n` and `ink` count supervised and positive sites. `oneclass` includes any window below the 25-per-class threshold. The `auc` axes are projected then nominal coordinates, reference / Ribbon / control / reversed reference, and V3 / V4. `geo` gives total, close and severe counts for Ribbon then control. Block IDs preserve spatial grouping without distributing coordinates. The [analysis](../benchmark/ink/stats.py) reports primary intervals, reference controls and geometry. The default command also drops each mesh in turn.

### Optional replay from public data

[Set up Ribbon](REPRODUCE.md#setup) first. Review the [sources](#sources) before downloading. The [manifest](../benchmark/ink/inputs.tsv) pins 3,360 public files by SHA-256, size in bytes and cache key. [Input URLs](../benchmark/ink/inputs.py) include exact model revisions. The fetch flag requests up to 5.82 GB of inputs. Omit it to verify an existing cache offline. Allow about 1.4 GB more for generated arrays. Use a fresh output directory. No source images or model weights are bundled.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m benchmark.ink.inputs inputs/ink --fetch
python -m benchmark.ink.prepare inputs/ink run/ink

# Only the optional reader step needs PyTorch. Use a separate environment.
python3.11 -m venv run/reader-env
run/reader-env/bin/python -m pip install numpy==2.4.6
run/reader-env/bin/python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
run/reader-env/bin/python -m benchmark.ink.reader inputs/ink run/ink

python -m benchmark.ink.score run/ink
python -m benchmark.ink --table run/ink/rescored.json
```

[Label extraction](../benchmark/ink/labels.py) uses six previously selected 104 × 104 tiles on PHerc. 841 and masked samples on two windings of PHerc. 1447. The latter mesh is subsampled every fifth point to give 20-voxel spacing. These regions represent available annotated material. [Preparation](../benchmark/ink/prepare.py) checks every candidate, both trajectories through their geometry counts, the neighborhood blocks and exact SHA-256 of each eligible three-surface slab file. Missing CT refers to the fixed input subset. The evaluation cores span rows `[4,12)` and columns `[2,11)` in each grid. Adjacent input views can overlap.

[Reader inference](../benchmark/ink/reader.py) uses clipped median and MAD normalization. The original run used PyTorch 2.8.0+cu128 on CPU and took about 15 minutes for both readers. The commands above select the CPU build. [Scoring](../benchmark/ink/score.py) reports the maximum per-window AUC difference and writes fresh scores. Floating-point differences can affect near ties. For a quick inference check append `--window 3` to both the reader and scoring commands in a separate prepared directory. Single-window checks do not generate a full summary.

## Sources

- [Vesuvius Challenge, PHerc. 841](https://scrollprize.org/data_browser/PHerc0841). Native 9.366 µm CT 20250821151531 and three registered meshes. The evaluation uses the supervision and validation intersection on the 2.403 µm scan 20260319124803, label revision 20260918.
- [Vesuvius Challenge, PHerc. 1447](https://scrollprize.org/data_browser/PHerc1447). Native 8.64 µm CT 20250521151220. The [w058 and w060 labels and surfaces by YoussefMoNader](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces/tree/7e4d918712a8d8642a6fdeee45b80217c1e98317) use model-assisted refinement and carry CC BY-NC 4.0 terms.
- [M7](https://huggingface.co/scrollprize/surface_m7_nnunet) surface predictions and Domenico Russo's [Reader V3](https://huggingface.co/domenicor046/reader-v3) and [Reader V4](https://huggingface.co/domenicor046/reader-v4). Upstream terms apply separately.
- The reader forward pass follows the [Villa ink detection architecture](https://github.com/ScrollPrize/villa/blob/7b71d1392ce4a107cc6fe25268beae66f2ba6b33/vesuvius/src/vesuvius/ink_detection/stos/model.py). See [data credits and reuse terms](SOURCES.md).
