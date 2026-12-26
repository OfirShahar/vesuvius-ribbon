# Which extensions should we keep?

A path can trace a neighboring sheet smoothly, with strong M7 evidence the whole way. Ribbon uses a small model to decide when to stop each proposed path. The score describes the risk of departing from an existing trace. Physical sheet identity still requires review in CT.

## What went into the test?

We developed the selector on 321 [ATLAS-15k patches](ATLAS.md) from PHerc0175A and PHerc0306B. We then froze the two pooled fits, thresholds and [test design](ribbon-risk-transfer-protocol.md) before evaluating PHerc0800 and PHerc1203. Those objects were held out from fitting this selector. M7 training overlap and dependence between M7 and the published traces are unknown. The protocol files are local records, without an external preregistration timestamp.

| Test scroll | Original volume | z band, upper end excluded | Candidates | Complete | New positions |
|---|---|---|---:|---:|---:|
| PHerc0800 | 20250521135224 | 11500–12500 | 396 | 379 | 27,288 |
| PHerc1203 | 20250820131727 | 11000–12500 | 79 | 79 | 5,688 |

We used every ATLAS trace wholly within each band. All source flags allowed use. Seventeen PHerc0800 crops lacked a complete 13 by 13 grid. No queried M7 chunks were missing. Use the first three rows as the seed, propose eight rows and score only the nine central columns. The [distance](EVALUATION.md) is a local projection onto the withheld bilinear reference surface. We count positions within three native voxels and those over ten voxels away. Nearby sites and overlapping crops can be correlated. These data describe two fixed scan bands, with more weight on PHerc0800.

## What improved at equal counts?

Each policy starts from exactly the same raw proposals. The original support, deformation and return checks set the number retained at each growth step. The primary test lets the model select that many positions **across patches in the same scroll**, allowing it to skip difficult patches. The second test fixes the count **within each patch** too. Ties contribute their expected counts. These rankings can select disconnected points. They measure selection quality and are separate from the exported mask.

![Counts at two matched budgets](risk.png)

| Policy | Within 3, per scroll | Over 10, per scroll | Within 3, per patch | Over 10, per patch |
|---|---:|---:|---:|---:|
| Minimum M7 support so far | 19,894.4 | 642.3 | 20,605.1 | 361.1 |
| Fixed checks | 20,984 | 262 | 20,984 | 262 |
| Geometry score | 21,283 | 87 | 21,021 | 205 |
| Geometry and M7 | **21,382** | **58** | **21,062** | **195** |

Each column uses 24,048 positions. Large deviations fell from 201 to 40 on PHerc0800 and from 61 to 18 on PHerc1203 in the primary test. That is a pooled change from 1.09% to 0.24%, or 0.85 percentage points. With the stricter per-patch quota the counts fell to 145 and 50. The larger benefit comes from being able to redirect attention across patches. No time saving was measured.

## What will the command actually export?

A single threshold learned from the two development objects stops each path permanently at the first rejected point. The algorithm never consults other test patches or the hidden mesh. Read these counts on the same interior positions as above. The default fixed checks can also retain positions outside the evaluation margin.

| Output | Retained out of 32,976 | Within 3 | Over 10 | Patches with any over 10 | Eighth row retained | Eighth row over 10 |
|---|---:|---:|---:|---:|---:|---:|
| Raw | 32,976 | 25,965 | 1,693 | — | 4,122 | — |
| Fixed checks | 24,048 | 20,984 | 262 | 73 | 2,600 | 56 |
| Geometry | 22,860 | 20,211 | 60 | 23 | 1,832 | 1 |
| Geometry and M7 | 22,866 | 20,311 | 46 | 17 | 1,888 | 2 |

The learned export retains 69.34% of positions versus 72.93% for fixed checks. It gives up 673 close positions overall and 511 close endpoints. One patch loses all scored positions versus 14 with fixed checks. In an exploratory check of intact four-corner cells among the new rows, the learned export keeps 15,204 of 25,648 cells versus 16,770. Cells with any corner over ten voxels away fall from 296 to 28. Cells with all corners within three also fall from 12,127 to 11,501. These are overlapping reference-grid counts. They cannot establish new area or readable text.

## How it works

The [extractor](../ribbon/risk.py) measures step length, changes in transverse spacing, shear, bending, normal rotation, drift from the seed and related geometric quantities. The M7 variant probes occupancy at four fractions of each step along 17 normal offsets. Each measurement has a local value, running maximum and mean, and a lateral maximum. Together with the step index this gives 49 or 69 features. Absolute position, object name, reviewer marks, hidden geometry and inferred ink are absent. The geometry-only selector still uses a front generated with M7.

We fit standardized logistic regression to the event of an error over ten voxels, minimizing summed binary cross-entropy plus five times the squared slope norm. The score is the running maximum along a path. The threshold is its 72nd training percentile. Scores serve as rankings only. The JSON files contain the feature order, scaling, coefficients, intercept, source objects and threshold. No proprietary service is used.

The [initial experiment](ribbon-risk-protocol.md) trained on one development scroll and tested on the other in both directions. Per patch and step, the M7 variant retained 158 large misses versus 172 with fixed checks. It was worse on PHerc0175A (91 versus 89) and better on PHerc0306B (67 versus 83). An exploratory per-scroll ranking gave 89 versus 172, motivating the held-out test. On the two-row control the M7 selector retained 153 large misses at those same per-patch counts. Geometry-only transfer to another solver was weak. On twelve earlier Recto frame strips from PHerc0343 and PHerc0211, ranking about 72% per object yielded 70 large misses versus 78.1 expected under uniform selection at the same counts per strip and row. The training threshold kept just 416 of 1,399. We do not recommend applying it unchanged to other tools.

## Reproduce on a CPU

Use the [Python 3.11 environment](REPRODUCE.md) and a fresh output directory. For the held-out test alone obtain the six [Parquet shards](../benchmark/transfer-source.sha256) from [ATLAS-15k](https://huggingface.co/datasets/Qualzz20/ATLAS-15k/tree/main) in inputs/atlas-source. The optional fetch reads about 637 MB of M7 predictions. Omit it for a local mirror matching the [manifest](../benchmark/transfer-m7.sha256). The release was tested with local files. The public download route and a fresh installation remain unverified.

```bash
python -m pip install pyarrow==26.0.1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m benchmark.atlas_inputs inputs/atlas-source inputs/test --transfer --fetch-m7
python -m benchmark.risk_data inputs/test run/test --transfer
python -m benchmark.risk_budget run/test ribbon/models --transfer > run/test.json
python -m benchmark.risk_cells run/test ribbon/models > run/cells.json
diff benchmark/metrics/risk-transfer.json run/test.json
diff benchmark/metrics/risk-cells.json run/cells.json
python -m benchmark.risk_demo inputs/test run/seed.tifxyz
python -m ribbon run/seed.tifxyz inputs/test/PHerc1203/m7.zarr/0 run/demo --edge 2 --risk m7
```

For the first complete PHerc1203 patch in lexical order the demo selected 68 of 72 interior positions. Sparse mirrors are valid only for the specified cases. Missing Zarr chunks can silently look like empty space in normal CLI use.

To retrain, first prepare inputs/atlas as in [ATLAS](ATLAS.md). For the optional Recto transfer section append `--community inputs run/default` to the fitting command after completing the [three-scroll comparison](REPRODUCE.md#three-scroll-comparison). Use a different destination for that comparison if run already exists. The two JSON models should match within floating-point solver tolerance across machines.

```bash
python -m benchmark.risk_data inputs/atlas run/source
python -m benchmark.risk_fit run/source run/fit
python -m benchmark.risk_budget run/source run/fit > run/source.json
python -m benchmark.risk_budget run/test run/fit --transfer > run/refit.json
python -m benchmark.risk_plot
```

[Development](../benchmark/metrics/risk-development.json) · [Control and Recto fits](../benchmark/metrics/risk-fits.json) · [Held out](../benchmark/metrics/risk-transfer.json) · [Cell counts](../benchmark/metrics/risk-cells.json). Score triples give total, within three, over ten. The plot reads the packaged aggregate file.

## Inspect the native CT comparisons

After the three-scroll comparison, generate a local gallery with the learned proposal in the fourth column.

```bash
python -m benchmark.matched inputs inputs/native run/local run/default run/selected --learned --render
```

Open run/selected/index.html. On these [18 familiar strips](../benchmark/metrics/risk-panels.json) the selector kept 1,428 of 2,119 sites, including 22 large misses. PHerc0306B overlaps a training object. On its decreasing strip at row 49, both raw methods follow a visibly displaced band. The selector retains 42 sites including 13 large deviations and only four within three. By contrast, on PHerc0211 at column 220 in increasing order, it retains 104 sites including 96 within three. Always compare against the CT. A plausible fiber texture alone is insufficient.
