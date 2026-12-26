# Does the extension follow the published surface?

## Experimental design

We used real M7 predictions and published reference meshes for PHerc0343 w047 and PHerc0306B w074. The cut was artificial. The papyrus, surface predictions, and reference geometry were real. No characters or ink scores entered the experiment.

For each cut we gave the tracker three rows ending at the cut. We grew eight rows in each direction, using a separate seed for each sign. For example, row 60 with direction +1 exposes 58–60 and scores 61–68. Direction −1 exposes 62, 61, 60 and scores 59–52. The two directions share a boundary. The loader has the complete reference, but [the tracker](../ribbon/front.py) receives only the copied seed and M7. We also tested a physically isolated three-row file for PHerc0343 row 39 positive growth, obtaining the same output.

We selected the two central edges for width and scan coverage. We developed the raw method on PHerc0343 row 60 and fixed it before scoring PHerc0306B row 70. We then added four spatial checks at offsets of 21 rows from each center. The target bands at the three edges on one object do not overlap. The objects were familiar from prior work. This was an internal development study. The screening rules and equal-count comparison were added afterward.

## Measurement

A prediction counts as a hit within **three native voxels** (25.92 µm). An error over ten voxels (86.4 µm) is a severe miss. The primary endpoint is the eighth new row, a nominal 160 voxels along the grid. We also pool all rows to measure nearer predictions. Percentages weight vertices equally.

[The scorer](../benchmark/score.py) finds an approximate local distance to the reference surface. It begins at the corresponding grid index and performs five Gauss–Newton updates, with six distance evaluations, on the bilinear surface. The search stays within two grid cells in either direction. This tolerates some tangential drift. It does not measure exact vertex correspondence or physical sheet identity.

All methods use a common seed mask. Require a valid 5×5 reference neighborhood and a center at least 20 voxels inside the specified z band. No reference rows enter the path update. Missing predictions count as failures in raw scores. We also count transverse edges longer than 30 voxels, 1.5 times nominal spacing, among 31,601 eligible neighbor pairs. A long edge can indicate stretch, a jump or a different parametrization.

## Raw comparisons

Seven [controls](../benchmark/controls.py) were implemented here. The two-row update is the strongest endpoint control. These comparisons do not establish an advantage over existing community software.

| Method | Last row within 3 | All rows within 3 | All rows over 10 | Long edges |
|---|---:|---:|---:|---:|
| Linear extrapolation | 10.58% | 31.16% | 40.73% | 1,881 |
| Nearest peak | 52.44% | 62.60% | 24.63% | 2,495 |
| Independent global paths | 47.94% | 57.63% | 30.68% | 3,293 |
| Paths with transverse messages | 44.88% | 56.43% | 30.89% | 2,812 |
| Smoothed fixed-frame march | 54.71% | 64.16% | 22.35% | **1,181** |
| Two-row update | 56.43% | 65.14% | 21.50% | 1,337 |
| Front without chord correction and drift damping | 55.87% | 63.83% | 23.10% | 4,296 |
| Advancing front | **58.21%** | **65.89%** | **20.54%** | 1,196 |

Nearest peak follows the closest local maximum within six voxels at each step on a fixed ray, holding depth on misses. Global paths optimize smoothed M7 evidence and penalize quadratic depth changes. Transverse messages share path costs between adjacent columns. The fixed-frame march estimates velocity and reconciles neighboring offsets. The two-row variant recenters its coordinate system every two rows. The front ablation still estimates its normal from neighboring positions.

| Scroll and edge | Endpoints | Nearest | Two-row | Front | Front gain over nearest, 95% interval in percentage points |
|---|---:|---:|---:|---:|---:|
| PHerc0343 · 39 | 530 | 30.57% | 47.92% | 53.77% | +13.9 to +32.3 |
| PHerc0343 · 60, development | 653 | 61.87% | 64.78% | 66.31% | +0.2 to +9.7 |
| PHerc0343 · 81 | 602 | 18.44% | 21.59% | 27.24% | +4.8 to +13.6 |
| PHerc0306B · 49 | 699 | 51.65% | 52.22% | 50.07% | −4.0 to +1.1 |
| PHerc0306B · 70 | 700 | 60.57% | 62.00% | 62.86% | −1.6 to +6.3 |
| PHerc0306B · 91 | 702 | 82.05% | 83.62% | 84.05% | −0.6 to +5.3 |

Intervals come from 10,000 paired bootstrap samples of 32-column blocks at each edge. Opposite directions remain together. The seed is 20261225. These are descriptive within-band intervals. They do not account for method selection or uncertainty across scrolls.

**Where did the gains come from?** Of 224 extra hits over nearest tracking, 205 were on PHerc0343. Excluding the development edge, the front placed 1,829 of 3,233 endpoints within tolerance (56.57%), versus 1,634 nearest (50.54%) and 1,770 two-row (54.75%). On PHerc0306B alone the front reached 65.68%, versus 64.78% nearest and 65.97% two-row. All three intervals against nearest there span zero. At row 49 severe endpoint misses rose from 36.91% to 44.49%. On PHerc0343 row 81, even the best method missed the three-voxel target at almost three quarters of endpoints.

## How much does rejection help?

| Stage | Vertices kept out of 31,702 | Within 3 among kept | Over 10 among kept |
|---|---:|---:|---:|
| Raw front | 31,702 | 65.89% | 20.54% |
| Support and deformation screen | 22,271 | 83.00% | 6.69% |
| Both screens | 19,614 | 87.42% | 5.01% |

The final screen kept 17,146 accurate vertices and discarded 3,743 accurate ones. At the far edge specifically, it retained 2,154 of 3,886 endpoints. Of those 1,807 matched. A rejected area still needs attention. Retention is a vertex fraction and says nothing by itself about contiguous usable area.

**Is this just keeping shorter paths?** In a post-hoc [selection test](../benchmark/selection.py) we fixed the number accepted separately in each of 96 groups (six cuts, two directions, eight row distances). All options choose from the same raw front positions. Rank the points by their minimum support so far, or treat them as equally likely. Break ties in expectation using fractional weights. Neither control needs the reference errors to rank candidates. The matched quota comes from the checked result within each evaluable group. The two comparison rankings measure selection quality and need not yield connected meshes.

| Selection rule at equal counts | PHerc0343 within 3 | PHerc0306B within 3 | Pooled within 3 | Pooled over 10 |
|---|---:|---:|---:|---:|
| Uniform within group, expected | 65.78% | 74.47% | 71.06% | 16.33% |
| Minimum M7 support so far, expected | 75.17% | 78.79% | 77.37% | 11.34% |
| Both screens | **85.01%** | **88.97%** | **87.42%** | **5.01%** |

These results favor the combined screens over response strength alone on both objects. The test does not isolate which individual check helps most. The method was already informed by these bands. We subsequently tested the fixed policy on [a third object and smaller strips](COMMUNITY.md). The margin over support ranking shrank substantially.

## Remaining evidence

The meshes might have been produced with some of the same M7 evidence. A plausible path can land on a neighboring layer, and the return check can reproduce the error. Inspect the positive row 49, column 268 example in the PHerc0306B XY gallery. The trimmed proposal departs from the reference. The background is M7. The [follow-up](COMMUNITY.md) adds native sections, surface views and a community comparison with shared seeds. Independent measures of usable extension or time saved remain open.

[Machine-readable scores](../benchmark/metrics) · [Reproduction instructions](REPRODUCE.md)
