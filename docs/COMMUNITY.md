# Same seeds on three scrolls

Can a small M7-based front follow a published surface after hiding the next eight rows? We compared Ribbon with [Mihajlo Nestorović's Recto Local Solver](https://github.com/nestorvfx/RectoLocalScrollSolvers/tree/54435f432b755469c4214105037507f667dd18f9). This is a comparison of two workflows on small artificial cuts. The solver uses native CT. Ribbon uses the existing M7 prediction, which may also have influenced the published meshes. A closer match can reflect shared evidence.

## Primary comparison

| Scroll | Sites | Ribbon within 3 | Recto within 3 | Ribbon over 10 | Recto over 10 |
|---|---:|---:|---:|---:|---:|
| PHerc0343 | 679 | 67.75% | 29.31% | 21.21% | 32.55% |
| PHerc0306B | 720 | 71.11% | 56.67% | 18.19% | 18.47% |
| PHerc0211 | 720 | 81.25% | 65.97% | 0% | 2.08% |
| All | 2,119 | **73.48%** | **51.06%** | 12.98% | 17.41% |

At the far edge Ribbon matched 187/255 sites and the default Recto frame matched 118/255. Across all rows Ribbon had more hits on 13 strips, fewer on four and tied on one. Two deliberately illustrative locations were chosen using earlier Ribbon results. The other positions were specified before community scores were inspected. All signs are included. Most differences on PHerc0211 came from column 220. At column 150 in decreasing row order, Recto led 77 to 67. Treat the three pairs of directions on this new object as three nearby tests on a single edge. Adjacent vertices are correlated. No population significance or production speedup is implied.

## Protocol

| Mesh | Zero-based edge row and center column |
|---|---|
| PHerc0343 | (39, 89) illustrative, (60, 169), (81, 169) |
| PHerc0306B | (49, 268) illustrative, (70, 184), (91, 184) |
| PHerc0211 | (43, 80), (43, 150), (43, 220) |

Both methods receive three ordered rows of 17 columns for each sign. Neither update sees withheld positions. The reference informed the download window and later the display plane. Local file reads were audited to prevent missing chunks acting as zero-valued guidance. Both workflows score every eligible vertex, including those subsequently rejected. Exclude the first and last columns. Apply the [same local projection and validity check](EVALUATION.md) as before, with no z-band restriction for PHerc0211. One strip lost 41 sites to reference eligibility. Three voxels span 28.086 µm on PHerc0211 and 25.92 µm elsewhere.

Ribbon uses its original 20-voxel grid. Recto uses its frame variant via solve_area, a 41 by 65 grid with the first nine rows pinned. We linearly subdivide each seed interval four ways, preserving exact correspondences. Evaluate every fourth sample along both axes. Each frame solved 2,080 target cells in the primary run. The default comparison uses focus offsets (1, 2) and an approximate axis through the scan center on every object. This is a controlled adapter. It differs from the CLI's adaptive resampling. The median row step on PHerc0343 row 81 is closer to four voxels after subdivision. Neither optional fiber refinement nor SurfNet nor GrowPatch was run. The hardware and resolutions differ. Recorded CPU elapsed times summed to 13.34 seconds for Ribbon extensions including screening and 1,698.3 seconds for the upstream frame stage across jobs. These exclude data acquisition, M7 production and installation.

## How sensitive is the difference?

We repeated all six PHerc0211 cases using the [upstream axis and recommended offsets](https://github.com/nestorvfx/RectoLocalScrollSolvers/blob/54435f432b755469c4214105037507f667dd18f9/docs/GUIDE.md) of 1.0 and 4.3. This follow-up gave Recto **477/720** within three and 24 over ten. Ribbon had **585/720** and zero over ten. On the two centers excluding column 220 the counts were much closer at 355 versus 367 of 480. At column 220 in the positive direction, a second CPU execution gave Recto 62 hits versus 52 in the calibration batch. Keep the full batch and allow for solver variability. [Calibrated results](../benchmark/metrics/calibrated.json).

As a separate sensitivity check, excluding both illustrative locations in both directions left 1,680 sites. Ribbon matched 1,437 and the default Recto frame matched 1,030.

## Did screening transfer?

| Selection on Ribbon coordinates | PHerc0343 | PHerc0306B | PHerc0211 | Pooled |
|---|---:|---:|---:|---:|
| Kept / eligible | 307/679 | 517/720 | 609/720 | 1,433/2,119 |
| Checked within 3 | 96.42% | 83.75% | 81.94% | 85.69% |
| Support only at the same count | 95.71% | 84.33% | 80.50% | 85.14% |

The earlier ten-point advantage over support ranking did **not** recur here. The matched-count comparison uses a separate quota for each strip and distance, with expected counts for ties. The narrower strips change both the ranking pool and boundary behavior. On PHerc0211 the checks kept 499 accurate sites and discarded 86 accurate sites. There were no severe raw misses to remove there. The screen kept 47 severe misses overall versus 44 expected with support alone.

**Failure worth inspecting** — PHerc0306B row 49, center 268, decreasing rows. Each solver hit only 4/120. Ribbon still retained 41 positions, including 25 severe misses and just two hits. The CT section shows both proposals below the reference. The extension can have crisp fiber texture and still differ from the published layer. Never merge automatically.

## Secondary measures added after scoring

At five voxels the counts are 1,708 versus 1,426. Consider the reference quadrilaterals entirely within the eight target rows and eligible columns. Split along the top-left to bottom-right diagonal and sum the areas of the two 3D triangles. Of 53.82 mm² eligible, 34.95 mm² had four corners within three voxels for Ribbon, versus 15.50 mm² for the default Recto frame. The checked result retained 35.34 mm² with four accepted corners, of which 27.47 mm² also met the tolerance. This proxy measures local agreement on already mapped material. It cannot verify continuity inside cells, identify the physical sheet or establish newly recovered area.

## Inspect the evidence

The local gallery includes every strip. XY shows the same 120 by 120 native pixels for the four methods at the rounded reference position six rows out and at the central column. The scale bar is 250 µm. Intensity spans the 1st through 99.7th percentiles of that section. The lower images show the whole strip at one nominal voxel per pixel. Bilinearly interpolate each method's own grid, average trilinear CT samples at normal offsets −1, 0, +1 and display 128 plus four times the residual from a Gaussian mean (sigma seven pixels, normalized over valid samples). Black masks gaps. No texture is synthesized. Material coordinates may drift between views. Inspect both modalities together.

[Default counts](../benchmark/metrics/community.json) · [Reproduction](REPRODUCE.md#three-scroll-comparison). Each count triple gives eligible or retained sites, hits within three, and errors over ten. The suffixes end and kept restrict rows or sites. The sensitivity vector gives eligible, Ribbon passing, Recto passing, accepted, and accepted passing reference areas in mm² followed by the two five-voxel hit counts.
