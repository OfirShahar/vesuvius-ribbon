# Beyond the published edge of PHerc0306B

Can a single wide extension stay on the same material? We grew a strip about **10.2 × 2.07 mm** across a lateral edge of the published surface. On the portion where we could measure agreement, Ribbon was closer than the Recto frame. The evidence beyond that edge is inconclusive. The output needs review before use.

## One continuous test

We chose this boundary from the mesh and available scan coverage, before viewing its proposed extensions. PHerc0306B was familiar from the [earlier study](COMMUNITY.md). This experiment changes the direction of travel, width and length. Its edge is the limit of a reconstruction. It may coincide with a tear, a crop, an algorithmic failure or some combination of these.

Use zero-based rows 39–98 of the original May 2025 registration. Both methods receive only columns 349–351 and propose the next twelve, 352–363. The outermost published column varies along the edge. The whole strip is approximately 5.5 times the nominal area of one earlier 17-column trial. Ribbon grows the entire strip in one operation. Recto receives a 237 by 57 grid with the nine leftmost columns fixed by linear subdivision. Its frame stage solved 11,376 cells including 83 bridged cells. The axis is the center of the volume and the focus is (1, 2), as in the earlier default comparison. The adapter uses raw CT and skips optional fiber refinement. Ribbon uses M7, potentially shared with the reference.

For scoring, reduce Recto to every fourth sample and omit one lateral row at each end. Of 696 proposed sites, 315 have a published coordinate and 187 have a full 5 by 5 reference neighborhood. The [same local distance test](EVALUATION.md) is applied only to those 187. Unscored proposals cannot be classified as correct.

| Method | Produced on evaluable overlap | Within 3 voxels | Over 10 voxels |
|---|---:|---:|---:|
| Recto frame | 187 | 83 (44.4%) | 24 |
| Ribbon | 187 | 155 (82.9%) | 6 |
| Ribbon checked | 114 | 112 (98.2% of kept) | 0 |

The checked version discarded 43 accurate overlap sites. The 73 abstentions matter when estimating how much work remains. Row 80 also illustrates why the reference edge deserves scrutiny. The last two transverse edges of the published surface measure about 35.5 and 45.1 voxels at a nominal spacing of 20. A distorted reference can penalize a physically plausible continuation.

## What is actually outside?

We counted only quads whose four predicted corners lie beyond the last published index of the same row. We additionally required each corner to lie more than ten voxels from every published vertex and every valid triangle, splitting each cell along its main diagonal. This proximity check removed no additional vertices in this trial. Interior points of a quad can still overlap the existing surface. The geometric screen below requires all four edges to span 12–30 voxels and the two triangle normals to have positive dot product. Components share an edge.

| Method | Outside sites produced / 381 | Outside area, mm² | Passing geometry, mm² | Largest passing component, mm² |
|---|---:|---:|---:|---:|
| Recto frame | 381 | 13.22 | 7.87 | 5.78 |
| Ribbon | 381 | 10.51 | 8.02 | 5.72 |
| Ribbon checked | 123 | 2.93 | 2.93 | 2.85 |

These are areas on the predicted meshes. Stretch can inflate them. Recto and Ribbon had similar largest components beyond the limit. **No area here has been verified as new, correctly unwrapped papyrus.**

## Exploratory visual check before viewing the overlays

Before inspecting proposed or held-out geometry on the five sections, a single AI reviewer examined native XY cuts at seed rows 45, 56, 68, 80 and 92. The reviewer also inspected a five-slice median to help follow ambiguous paths. The yellow line shows the three seed columns. At 40, 80, 120, 160, 200 and 220 voxels of projected travel, the reviewer estimated the layer center or left the station blank. This is an exploratory visual check by the same agent that developed the code. It lacks an independent expert assessment.

Each comparison uses the signed transverse coordinate of the intersection between a mesh and the station line in the fixed plane. Count only unique crossings as measurable. Coordinates can lie outside the displayed crop. This criterion differs from the local surface distance above. We recorded 18 tentative marks out of 30 possible. The remaining 12 were ambiguous or appeared to cross gaps. Both raw methods matched 5/18 within three voxels. Ribbon matched 14/18 within ten, Recto 10/18. Of the ten marks without a crossing on the corresponding local reference strip, Ribbon matched 0/10 within three and 6/10 within ten. Recto matched 1/10 and 4/10. This subset was examined after scoring. A few voxels of disagreement may reflect which ply was traced. The comparison cannot settle sheet identity.

At row 68, a bright band appears to end roughly 108 voxels from the seed. Both raw methods continue across a dark interval. The checked result abstains there. At row 80 the checked extension remains despite disagreement with the marks. The published mesh and both methods also disagree with some of the early visual marks on this plane. Retain the uncertainty.

## Did requiring both methods help?

A post-hoc filter requires each checked path to stay within three voxels of a Recto triangle or vertex at every output step. It left only 12 outside sites and 0.17 mm² of outside quads. On the earlier 18 strips it retained 648 sites, with 601 hits and five severe misses. Sampling the same number uniformly from already checked positions per strip and step gave 595.3 expected hits and 4.2 severe misses. The small change and large coverage cost do not justify this as a default.

## Reproduce or review

Use [the pinned setup and upstream checkout](REPRODUCE.md#three-scroll-comparison) and just the PHerc0306B mesh folder for this experiment. The dedicated manifest totals 281.5 MB, including the mesh. The optional fetch only acquires the listed Zarr files. Reserve fresh directories for all outputs. The frame runs used Torch 2.8.0+cu128 on an RTX 4090 with upstream custom kernels disabled. The continuous linear solve fell back to the CPU. The two complete runs on the same node gave identical saved positions and scores, about 49 seconds each after imports. Hardware sensitivity remains possible. Ribbon used a CPU and took about two seconds. Precomputing M7 and downloading data are excluded.

```bash
python -m benchmark.cache inputs inputs/native --boundary --fetch
python -m benchmark.cache inputs inputs/native --boundary
python -m benchmark.boundary trace inputs inputs/native run/seed-only
```

For a new independent review, open run/seed-only/index.html before inspecting any overlays. Save the JSON to a known location. Keep uncertain stations blank. Preserve the file and record its hash. No browser uploads or remote services are used. Then run the comparison. The solver checkout is expected at inputs/native/solver for this command. Link an already inspected checkout there if needed.

```bash
ln -s ../solver inputs/native/solver
python -m benchmark.boundary track inputs inputs/native run/ribbon-edge
RECTO_DEVICE=cuda python -m benchmark.boundary solve inputs inputs/native run/recto-edge
python -m benchmark.edge_score inputs inputs/native run/ribbon-edge - run/edge-report --recto run/recto-edge --render
python -m benchmark.edge_consensus inputs run/ribbon-edge run/recto-edge - run/consensus.json
```

Replace the single dash in the last two commands with the path to a saved review JSON for a visual comparison. Without marks the geometry and CT views still run. The original private annotations and images are excluded from the package. To repeat the historical sensitivity test, add `--old run/local run/default` to the consensus command after reproducing the earlier trial. Raw Ribbon and checked files here store the growth axis first. The report transposes them to match the reference. The earlier mesh is never overwritten.

[Recorded counts](../benchmark/metrics/boundary.json) · [Input checksums](../benchmark/boundary.sha256). Never score a solver run that requested missing chunks. Two incomplete GPU trials during cache preparation were discarded. New hardware can request a different set of chunks. If this occurs, record their provenance, complete the cache and use a fresh output.
