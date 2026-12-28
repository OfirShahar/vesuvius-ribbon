<h1 align="center">Ribbon</h1>

<p align="center"><strong>Extend and repair papyrus surfaces in the Vesuvius Challenge</strong></p>

<p align="center">
  <a href="https://ofirshahar.github.io/vesuvius-ribbon/guide/"><strong>Interactive guide</strong></a> &nbsp; · &nbsp;
  <a href="#quick-start">Quick start</a> &nbsp; · &nbsp;
  <a href="https://ofirshahar.github.io/vesuvius-ribbon/">CT gallery</a> &nbsp; · &nbsp;
  <a href="docs/BRIDGE.md">Gap repair</a> &nbsp; · &nbsp;
  <a href="docs/SOURCES.md">Sources</a>
</p>

[![Ribbon illustrated workflow. Extend an edge, screen paths and bridge a registered gap.](docs/ribbon.svg)](https://ofirshahar.github.io/vesuvius-ribbon/guide/)

Ribbon takes three rows from a **tifxyz** mesh and follows **M7** surface predictions to extend the edge. Supply three rows on each side of a 12-row gap to propose a repair. Both workflows run on CPU and write a separate mesh for inspection in the original scan coordinates.

## Results at a glance

| Task | Comparison | Ribbon |
|:---|:---|:---|
| [Extend a 52 mm edge](#a-52-mm-continuous-edge-on-pherc0211) · PHerc. 211 | Recto with fibre refinement matched 130.97 mm² | **156.87 mm²** matched over the same 218.01 mm² |
| [Screen extensions](#evidence-from-two-held-out-scrolls) · PHerc. 800 & 1203 | Fixed checks retained 262 large deviations | **58** at the same overall coverage |
| [Bridge masked gaps](#repair-a-gap-from-both-ends) · PHerc. 800 & 1203 | Joining halfway gave 1,749 large errors | **502** across the same 39,528 sites |

We hid rows of published meshes to compare each method against the same reference. A matching cell has all four corners within three voxels of the reference. A large error exceeds ten voxels. [See how the choice of surface affects ink detection](#does-the-extension-preserve-evidence-of-ink).

## A 52 mm continuous edge on PHerc0211

[View the surface comparison](https://ofirshahar.github.io/vesuvius-ribbon/) · [Inspect all 15 XY sections and six full-resolution surfaces](https://ofirshahar.github.io/vesuvius-ribbon/all.html)

**Ribbon matched 25.90 mm² more of the withheld surface than Recto Local Solver with its fibre step.** Both methods covered the full 218.01 mm² evaluation region. Raw Ribbon placed all four corners of a cell within three voxels of the reference across **156.87 mm²**, compared with **130.97 mm²** for Recto.

We withheld 24 rows of a published mesh and grew three consecutive strips from the same starting edge without restarting from the reference. The largest connected close region was similar, 69.38 versus 66.43 mm². The learned export retained 188.33 mm², of which 144.80 mm² was close.

[![PHerc. 211 surface textures, rejected regions and error maps](https://raw.githubusercontent.com/OfirShahar/vesuvius-ribbon/gh-pages/overview.png)](https://ofirshahar.github.io/vesuvius-ribbon/)

[![Matched native XY sections at row 61, column 185, where both screens reject a close point](https://raw.githubusercontent.com/OfirShahar/vesuvius-ribbon/gh-pages/xy-61-185.png)](https://ofirshahar.github.io/vesuvius-ribbon/all.html#p61-185)

At row 61, column 185, raw Ribbon is 1.9 voxels from the trace. Both screens discard this point. [See a retained error at row 76, column 146](https://ofirshahar.github.io/vesuvius-ribbon/all.html#p76-146).

Images adapted from [PHerc. 211](https://scrollprize.org/data_browser/PHerc0211) © 2026 Vesuvius Challenge, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). G. Angelotti et al., [*Vesuvius Challenge - CT Scans of Herculaneum Papyri*](https://scrollprize.org/data). Ribbon adds surface sampling, local contrast, overlays and error maps. [Full credits, modifications and terms](https://ofirshahar.github.io/vesuvius-ribbon/#credits). These images are outside the MIT software license.

<details>
<summary>Compare coverage, close area and large deviations for each method</summary>

![One continuous edge with equal coverage and screened variants](docs/wide.png)

</details>

Ribbon uses M7 predictions and Recto reads CT directly. The reference mesh may share evidence with M7. [Inspect the matched CT views and comparison protocol](docs/WIDE.md).

## Repair a gap from both ends

**Ribbon Bridge** fills a 12-row gap when the two edges share a registered mesh grid. It grows inward from both sides, blends the strips and applies a learned correction along the local surface normal. The 88 KB model runs on CPU. The command writes a separate tifxyz proposal for review.

We hid rows in **366 real ATLAS patches** on PHerc. 800 and PHerc. 1203, two scrolls held out from training. Compared with growing six rows from each end and joining halfway, Bridge reduced errors over ten voxels from **1,749 to 502** across 39,528 sites. Giving each scroll equal weight, agreement within three voxels improved from **78.55% to 81.22%**. These are masked gaps with known column correspondence.

<details>
<summary>Inspect all 366 paired patch results, including the 92 declines</summary>

![Paired changes in close sites for PHerc. 800 and PHerc. 1203](docs/bridge.png)

</details>

**Try it on PHerc. 211** with `python -m benchmark.bridge.demo --fetch` after [setup](#quick-start). The demo uses two wider strips, exports both methods as tifxyz and scores the joins. Bridge placed **132 more of 3,024 sites** within three voxels. Add `--views` for matched CT textures and XY sections.

[Run the tool, see the full comparison and retrain the model](docs/BRIDGE.md) · [View all patch-level changes](docs/bridge.png). Check the numbers offline with `python -m benchmark.bridge.stats`.

## Does the extension preserve evidence of ink?

In a **recent follow-up** to our submission, we found that Reader V3 distinguished labeled ink from blank papyrus better on Ribbon extensions than on extensions from our two-row control on PHerc. 841. The two methods performed similarly on PHerc. 1447.

We regrew withheld sections of five published surfaces, sampled the CT along each extension and ran the same frozen ink detector on both versions. Both methods used the same M7 predictions. We switched off learned stopping to isolate the effect of the growth rule.

| Reader V3 | Scored windows | Two-row control | Ribbon | Change in ROC AUC |
|---|---:|---:|---:|---:|
| PHerc. 841 | 52 | 0.6363 | 0.7111 | **+0.0748** |
| PHerc. 1447 | 186 | 0.7828 | 0.7850 | +0.0022 |
| Equal scroll mean | 238 | 0.7095 | 0.7480 | **+0.0385** |

**Most of the gain came from one PHerc. 841 patch covered by three overlapping meshes.** The paired 95% spatial interval for the mean change was +0.0179 to +0.0570. Removing the smallest mesh (eight windows) reduced the gain to +0.0146 and the interval included zero. Reader V4 also improved on PHerc. 841 and declined slightly on PHerc. 1447, where the labels are model-assisted.

[See the chart, both readers and sensitivity checks](docs/INK.md) · [Reproduce the evaluation](docs/INK.md#reproduce-the-results). Run `python -m benchmark.ink` offline with NumPy to check the table and intervals.

## Evidence from two held-out scrolls

**At equal coverage, the learned ranking retained 58 large deviations versus 262 for fixed checks** among 24,048 positions. The ranking combines local geometry with M7 evidence. This comparison held the count fixed for each scroll and growth step, so the selector could favor stronger patches. When each patch also had to retain the same count, large deviations fell from **262 to 195**.

We trained on PHerc0175A and PHerc0306B, froze the models, then hid mesh rows on **458 complete ATLAS-15k patches** from PHerc0800 and PHerc1203. A large deviation means more than ten native voxels from the reference.

![Screening at identical counts](docs/risk.png)

For mesh export, Ribbon stops each path at a fixed risk threshold so the retained strip stays connected to the seed. This kept 22,866 of 32,976 positions with 46 large deviations. Fixed checks kept 24,048 with 262. The learned rule traded some coverage for closer agreement, retaining 673 fewer positions within three voxels of the reference.

[Held-out test and reproduction](docs/RISK.md) · [Growth algorithm](docs/METHOD.md) · [Earlier experiments](docs/EVALUATION.md) · [Community comparison](docs/COMMUNITY.md) · [Data and credits](docs/SOURCES.md)

## What the tool does

| Input | Use |
|---|---|
| A tifxyz mesh with a nominal 20-voxel grid | Three consecutive rows set the start positions and tangents. |
| A registered M7 prediction | A local, level-zero, uint8 Zarr v2 array gives surface evidence in ZYX order. |
| Edge row and direction | Select the boundary to extend. By default Ribbon proposes eight new rows. |

For a downstream pipeline, load `front.tifxyz` to apply your own screening or `selected.tifxyz` to use Ribbon’s learned stops. Both include the three seed rows for alignment. With `--risk m7`, the accompanying `selected.tifxyz/risk.tif` gives a score for each evaluated position on the new rows. [See all outputs and options](#use-your-own-surface).

## Quick start

From the repository root on Linux with Python 3.11, create an environment and run the tests. They construct small numerical examples locally.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m ribbon --help
```

### Try it on PHerc0211

Review the [input terms](docs/SOURCES.md) first. This command downloads 173 public files (64.8 MB), checks their SHA-256 hashes, grows the 52 mm strip from three seed rows and tests the results against recorded counts and areas. It runs on CPU without PyTorch, a login or a separate solver.

```bash
python -m benchmark.demo --fetch
```

Inspect `run/demo/track/` for proposals and `run/demo/report/scores.json` for scores. Expect 5,375 of 6,493 eligible raw sites within three voxels. The learned stops retain 5,811 sites including five over ten voxels away. To render the corresponding native CT views, run the next command and open `run/views/report/index.html`. Allow about 1.17 GB total for all inputs. Omit `--fetch` for an existing local mirror. Use a fresh `--out` when repeating.

```bash
python -m benchmark.demo --views --fetch --out run/views
```

The demo displays the published mesh and three Ribbon outputs. The [full comparison instructions](docs/WIDE.md#replay) add Recto and its optional fibre refinement. The sparse demo mirror covers this test only.

### Try a two-ended repair

Use the same cached demo inputs to compare two wider repairs on PHerc. 211.

```bash
python -m benchmark.bridge.demo --fetch
```

Open `run/bridge-demo/10/bridge.tifxyz` alongside `half.tifxyz` to inspect the join. [Use your own pair of registered edges](docs/BRIDGE.md).

### Use your own surface

For example, to grow from zero-based rows 37, 38 and 39 of a mesh in increasing row order, point the command at your own registered files.

```bash
python -m ribbon /path/to/segment.tifxyz /path/to/m7.zarr/0 proposal --edge 39 --direction 1 --risk m7
```

With a three-row input alone, use edge 2 and direction 1, or edge 0 and direction -1. With a larger mesh, direction -1 at edge 39 uses 41, 40 and 39. Only those three rows enter tracking. All outputs preserve increasing row order and include the three original rows for registration. Use a fresh destination each time. The default is eight new rows, nominally 1.38 mm at 8.64 µm per voxel. Other values from 3 through 12 are experimental.

| Output under `proposal/` | Interpretation |
|---|---|
| `front.tifxyz` | Raw strip, including potential extrapolations through gaps |
| `support.tif` | Mean M7 response for each new vertex, in saved row order |
| `trimmed.tifxyz` | Strip after rejecting weak evidence and excessive local deformation |
| `checked.tifxyz` | Additional rejection of columns that fail the return test |
| `checked.tifxyz/return_error.tif` | One normal displacement per column in voxels |
| `selected.tifxyz` | Independent learned selection from the raw front when using `--risk m7` or `--risk geom` |
| `selected.tifxyz/risk.tif` | Scores on the eight new rows, with NaN for unscored locations |

Use `--risk m7` for the tested selector or `--risk geom` for the geometry ablation. Both require eight new rows. The selector omits the two outer columns on each side of a complete run, including next to holes. It can reject every new coordinate. Higher scores mean greater risk and have no probability interpretation. Omit the option for the original checks alone. [Try the real three-row example](docs/RISK.md#reproduce-on-a-cpu).

Rejected coordinates are -1. A fully rejected extension still includes the seed rows. Use `--raw-only` for just the first two outputs. The code assumes correct scanner registration. It cannot detect a mismatch between two acquisitions with the same voxel pitch. Missing chunks can appear as background.

### Growing farther

Use the command below to reproduce the 24-row workflow on your own three-row seed. Supply a registered array covering the entire extension.

```bash
python -m ribbon seed.tifxyz m7.zarr/0 long-proposal --edge 2 --blocks 3 --risk m7
```

For two or three blocks the top-level front, checked and selected strips cover all rows. The combined score map uses the maximum so far. Numbered subdirectories contain intermediate single-block outputs. Each block starts from the preceding raw front. Rejected vertices stay masked downstream in each combined screened output. Inspect the combined outputs before any merge.

## Additional experiments

<details>
<summary>Development controls, a real mesh boundary and comparisons on three scrolls</summary>

## Earlier fixed checks on the development objects

On [321 ATLAS-15k patches](docs/ATLAS.md), the screen kept 72.6% of sites. At the same count per patch and step, 1.03% of accepted positions were more than ten voxels from the reference, compared with 1.65% expected when ranking by M7 support alone. The raw front and the two-row control were essentially tied at the far edge. These results support screening for review. Severe misses still survived on 38 patches.

## A continuous test at a real mesh boundary

On a 10.2 mm edge of PHerc0306B, Ribbon matched 155 of 187 evaluable positions within three voxels, versus 83 for the Recto frame. Both methods continued past the published mesh into an apparent gap. The new area remains unverified. [Read the analysis, generate the CT views or run a seed-only review](docs/BOUNDARY.md).

## Same seeds on three scrolls

Across 18 short extensions, Ribbon agreed with the withheld surface within three voxels at **1,557 of 2,119 sites**. The [Recto Local Solver](https://github.com/nestorvfx/RectoLocalScrollSolvers) frame with default focus and an approximate axis matched 1,082. Ribbon uses M7, which may share evidence with the reference. Recto works directly from CT. On PHerc0211 with the published axis and focus the counts were 585 and 477 of 720. Most of that difference came from one location.

![Agreement on all 18 strips](docs/strips.png)

[Protocol, calibration and failures](docs/COMMUNITY.md) · [Generate all matched native CT sections and fiber views](docs/REPRODUCE.md#three-scroll-comparison)

The checks can miss serious errors. On one PHerc0306B strip, just **2 of 41** retained sites matched. On the 18 narrow strips, screening improved agreement by only 0.55 percentage points over ranking by M7 support at equal coverage. Use the outputs as candidates for manual inspection.

## Earlier full-width experiment

We cut back two published meshes at six edges, grew in both directions and measured agreement with the withheld reference at the eighth new row. Ribbon placed **2,262 of 3,886 endpoints within three voxels**. A nearest-peak tracker placed 2,038 within tolerance and the strongest alternative in this experiment placed 2,193. Most of the gain was on PHerc0343. PHerc0306B row 49 regressed.

![Endpoint agreement on all six bands, with nearest, two-row update and advancing front](docs/comparison.png)

The optional checks kept 61.87% of evaluated vertices across all eight rows, with 87.42% agreement on the retained subset. In an exploratory comparison, selecting the same count separately at each distance using M7 support alone yielded 77.37%. The filters were developed after inspecting the experiment. The [full results](docs/EVALUATION.md) separate endpoint accuracy, accepted coverage and failure rates.

</details>

## License and credit

OIS-A developed Ribbon with AI assistance. The [MIT license](LICENSE) covers rights held by the author in the original software, documentation, selector coefficients and Bridge model parameters. External data, predictions, third-party software and CT-derived images remain subject to their respective terms. See [sources, model provenance and credits](docs/SOURCES.md).
