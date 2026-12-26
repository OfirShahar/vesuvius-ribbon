# Screening on 321 ATLAS patches

If a reviewer has time for a fixed number of positions, does checking the geometry and tracing paths back to the seed help them choose? We used existing [ATLAS-15k](https://huggingface.co/datasets/Qualzz20/ATLAS-15k) recto surfaces by Qualzz20 (Samir Lerognon) on PHerc0175A and PHerc0306B. PHerc0175A was new to Ribbon. We froze the method before running this test and used every available patch in two predefined bands. No parameters were fitted.

## What changed at equal coverage?

The checks retained **16,780 of 23,112 sites (72.60%)**. For each patch and each of the eight steps, we also selected exactly as many raw Ribbon vertices by their minimum M7 support so far, averaging over ties. This controls for the number of sites and length of growth. Both policies are evaluated on identical proposed coordinates before rejection. The ranking is a diagnostic comparator and can select disconnected points.

| Policy | Within 3 voxels | Over 10 voxels | Sites evaluated |
|---|---:|---:|---:|
| Support ranking, expected | 85.39% | 1.65% | 16,780 |
| Ribbon checks | **87.46%** | **1.03%** | 16,780 |

This corresponds to 172 severe misses versus 277.4 expected, or about 38% fewer at the same count. The absolute difference is **0.63 percentage points**. The checks improved the within-three rate from 85.85% to 87.97% on PHerc0175A and from 84.73% to 86.74% on PHerc0306B. Four patches had no accepted evaluation sites. In 38 patches at least one severe miss survived. Across the dataset the screen also discarded 3,670 accurate sites. Abstention has a cost.

## How much did the growth rule itself help?

| Comparison | Sites | Two-row update | Ribbon |
|---|---:|---:|---:|
| PHerc0175A, all steps | 13,104 | 80.24% | 81.21% |
| PHerc0306B, all steps | 10,008 | 76.09% | 76.98% |
| Both, all steps | 23,112 | 78.44% | 79.38% |
| Both, step eight | 2,889 | **75.22%** | 75.11% |

These are rates of agreement within three native voxels. Ribbon won on 152 patches, tied on 60 and lost on 109 across all steps. At the far edge it placed 2,170 vertices within tolerance versus 2,173 for the two-row update. The raw endpoint advantage in the earlier full-width study did not recur. The comparison here is against the strongest internal endpoint control from that study. The [Recto comparison](COMMUNITY.md) used a different dataset.

## Protocol and limitations

Use all patches whose full z extent lies in [5600,7100) on PHerc0175A or [8200,9700) on PHerc0306B. Use original 8.64 µm volumes 20250521115057 and 20250521133212, respectively, and April 2026 M7. Sample every tenth ATLAS node in each direction starting at the top left for a nominal pitch of 20 voxels. Take the centered 13 by 13 grid with the start indices rounded down. Use rows 0–2 for tracking, rows 3–10 and columns 2–10 for scoring with the [bilinear distance](EVALUATION.md). Require a complete crop and every accessed M7 chunk. All 182 and 139 patches passed. No patch was excluded.

As a post-hoc sensitivity check, group patch centers in nonoverlapping 512-voxel cubes anchored at the scan origin, and repeat with 1,024-voxel cubes. Draw 10,000 paired bootstrap samples of occupied cubes with replacement separately within each scroll (seed 20261226). The descriptive 95% interval for the change in severe error rate after screening versus support ranking was −0.93 to −0.37 percentage points at 512 and −0.91 to −0.38 at 1,024. For the raw endpoint advantage both intervals span zero. These are within-band summaries. Nearby patches can overlap and the two scrolls are fixed. The reference generation process may share evidence with M7. Counts measure proximity to existing traces and cannot establish physical sheet identity or actual review time saved.

## Reproduce

Use the base [environment](REPRODUCE.md) plus PyArrow 26.0.1 for source extraction only. Obtain the five [listed Parquet shards](../benchmark/atlas-source.sha256), indices 2–6, from [ATLAS-15k](https://huggingface.co/datasets/Qualzz20/ATLAS-15k/tree/main) and place them in inputs/atlas-source. Use a fresh destination. The optional M7 fetch uses about 382 MB. Drop the flag if the 916 files in the [M7 manifest](../benchmark/atlas-m7.sha256) are present. The local preparation and replay were tested from those shards. The download route was not tested on a fresh machine.

```bash
python -m pip install pyarrow==26.0.1
python -m benchmark.atlas_inputs inputs/atlas-source inputs/atlas --fetch-m7
python -m benchmark.atlas inputs/atlas run/atlas
python -m benchmark.atlas_blocks run/atlas > run/atlas-blocks.json
```

[Reference totals](../benchmark/metrics/atlas.json) · [Spatial sensitivity](../benchmark/metrics/atlas-blocks.json). Each score triple lists the number selected, number within three and number over ten. The code writes local per-patch scores, grid hashes and accessed keys. No CT, ATLAS coordinates, M7 arrays or reviewer annotations are bundled.
