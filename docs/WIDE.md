# One continuous PHerc0211 extension

Can three rows anchor a wide strip as we move farther from the edge? We proposed 24 new rows across a nominal **52.24 mm** front, about 4.49 mm of growth. All methods started from the same three rows of the registered surface. We withheld the continuation. No part of the hidden surface was used to restart a tracker.

![Reference areas on a single broad edge](wide.png)

## How to read the result

We compared the methods on 218.01 mm² of evaluable reference cells. Each cell has four vertices. A close cell has all four within three native voxels of the reference. A large deviation requires at least one corner more than ten voxels away. A cell missing any corner contributes to neither category. We assign areas from the reference, so distorted proposals cannot increase their own score.

| Method | Kept mm² | Close mm² | Large deviation mm² | Largest connected close region mm² | Close sites | Sites over 10 | Retained sites |
|---|---:|---:|---:|---:|---:|---:|---:|
| Recto frame | 218.01 | 91.74 | 17.20 | 21.98 | 4,471 | 367 | 6,493 |
| Recto with fibre step | 218.01 | 130.97 | 14.17 | 66.43 | 4,804 | 333 | 6,493 |
| Ribbon raw | 218.01 | 156.87 | 6.12 | 69.38 | 5,375 | 112 | 6,493 |
| Ribbon fixed checks | 195.72 | 148.77 | 0.53 | 67.63 | 5,112 | 8 | 5,966 |
| Ribbon learned stops | 188.33 | 144.80 | 0.39 | 67.46 | 5,000 | 5 | 5,811 |

At full coverage, raw Ribbon had 25.90 mm² more close area than the stronger Recto variant. The difference in largest connected region was only 2.95 mm². Both methods reached all 24 rows within tolerance in at least one column. The number of such columns was 7 for Recto frame, 28 after refinement, 42 for raw and checked Ribbon and 37 for learned stops.

The fixed checks retain more close area than learned stops here. Selecting the same number of raw positions at each step by minimum M7 support would have retained 23 large deviations under either budget. Both filtered exports kept fewer. At the learned threshold all five surviving large deviations arose in the last eight rows. Raw Ribbon had 19, 29 and 64 large deviations in successive blocks. A secondary sensitivity check changed the close tolerance to two and five voxels. At these thresholds raw Ribbon had 108.0 and 195.0 mm² close, and refined Recto had 86.8 and 175.5 mm².

## What this test can establish

This is one masked continuation of a known mesh on a familiar scroll. The earlier PHerc0211 strips ended at row 51. These target rows are disjoint. The selector was trained on PHerc0175A and PHerc0306B. The [ATLAS transfer](RISK.md) is the separate cross-scroll test. The present study does not measure newly unwrapped papyrus, verify sheet identity or demonstrate faster annotation. The reference may share evidence with M7. Recto reads CT directly. The geometric metric can penalize a plausible alternative surface.

The gallery includes the full CT texture on each surface, black gaps at unsupported pixels, and identical native XY views. We chose rows 61, 69 and 77 crossed with columns 45, 115, 185 and 255 before scoring. Row 77, column 185 is a useful caution. Both the published line and raw Ribbon cross part of a dark region, and the reference neighborhood is incomplete. That central site is excluded. We added three diagnostic views after reading the errors. At row 61, column 96, raw Ribbon folds across a tight bend and both screens reject the site. At 76,146 and 78,79 both screens retain a discrepancy over ten voxels. Compare neighboring slices before deciding what to trace. The rendered line is the intersection with one XY plane and can miss a retained point at another depth.

## Protocol

Use mesh 20261028201525 on volume 20250821151803, 9.362 µm. Seed rows 53–55, columns 10–289 inclusive, positive direction. Grow 56–79. Ribbon uses three successive eight-row runs, each seeded by the last three raw rows of the previous run. The geometric checks and the learned M7 selector operate independently within a block. Each output permanently masks a path after its first rejection. Keeping a raw front for subsequent predictions lets us compare both policies on the same coordinates. The production command exposes this as `--blocks 3 --risk m7`.

The [Recto Local Solver](https://github.com/nestorvfx/RectoLocalScrollSolvers/tree/54435f432b755469c4214105037507f667dd18f9) adapter uses four subdivisions per interval, the bundled PHerc0211 axis and focus offsets 1.0 and 4.3. Nine seed rows in a 105 × 1,117 grid were pinned. The frame returned all 107,232 new positions including 161 bridges. We reused the saved frame in the upstream solve routine to run its optional fibre step. The adapter checks that the starting frame agrees before saving the refined result. The bridge mask in this replay is a placeholder used by upstream for logging only. The report carries forward the original count.

Refinement used 12 of 38 detected fibres and reported a median movement of 1.14 voxels. An empty-slice warning appeared during refinement. The final tile reported insufficient context for the follow decision. We retained this comparison because every returned coordinate was finite and the input audit was complete. Treat this as one configured workflow with limited seed context. Full-width geometry is displayed in the gallery. Every fourth sample is used in both directions for Recto scoring.

Exclude two outer columns on each side and sites without a complete 5 × 5 neighborhood. Measure [local projected distance](EVALUATION.md). Use only cells between new rows, with triangle areas split on the main diagonal, and four-neighbor connectivity of close cells. The overall result includes cells between blocks. The per-block breakdown omits crossing cells. [Recorded scores](../benchmark/metrics/wide.json) include per-row eligible, retained, close and large-deviation counts in order. Support counts indicate expected agreement with ties averaged.

## Replay

Use the [base setup](REPRODUCE.md). Running the [CPU demo with views](../README.md#try-it-on-pherc0211) populates the mesh, M7 and CT files below. For manual setup, place the original PHerc0211 mesh in inputs/20261028201525-on-20250821151803-9.362um.tifxyz from the [source browser](https://scrollprize.org/data_browser/PHerc0211). Use a fresh run directory. The optional fetch checks local files and downloads missing CT and M7 chunks, about 1.17 GB for a new mirror. Omit the flag to verify an existing mirror. Check the [input hashes](../benchmark/wide.sha256).

```bash
python -m benchmark.cache inputs inputs/native --wide --fetch
python -m benchmark.wide track inputs inputs/native run/track
python -m benchmark.wide_score inputs inputs/native run/track run/ribbon-report --render
```

The optional comparator requires an inspected source checkout of the pinned revision and PyTorch. We used PyTorch 2.8.0+cu128 on an RTX 4090 with the upstream continuous solve on CPU. The commands below assume a compatible CUDA installation. Use RECTO_DEVICE=cpu for a slower CPU run. The base Python 3.11 environment was tested from a fresh installation. The Recto runs used an existing PyTorch environment. The GPU installation itself has not been tested on a fresh machine.

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
git clone https://github.com/nestorvfx/RectoLocalScrollSolvers.git inputs/native/solver
git -C inputs/native/solver checkout --detach 54435f432b755469c4214105037507f667dd18f9
export RECTO_DEVICE=cuda OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python -m benchmark.wide solve inputs inputs/native run/frame
python -m benchmark.wide solve inputs inputs/native run/refined --refine run/frame
python -m benchmark.wide_score inputs inputs/native run/track run/report --recto run/frame --fibre run/refined --render
python -m benchmark.wide_plot
```

Open run/report/index.html. The plot command regenerates the documentation chart from the packaged aggregate scores. The solver can vary by hardware. If any input chunk is missing, discard that run, complete the cache and start again in a new directory. The gallery uses a three-sample mean at normal offsets −1, 0 and 1 and local contrast enhancement. Images and grid coordinates remain local. See [credits and scope](SOURCES.md).
