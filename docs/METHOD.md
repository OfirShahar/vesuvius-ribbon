# From a mesh edge to a checked proposal

## 1. Define the seed

A tifxyz mesh stores three coordinate images. Each pixel of the grid points to a position in the scan. Ribbon reads the images as float32, converts negative coordinates to holes and works internally in ZYX voxels. The metadata scale must be 0.05 on both axes. The nominal pitch is 20 voxels.

[Seed extraction](../ribbon/pipeline.py) takes the last three rows in growth order. Call the positions in one column A, B and C. The initial tangent is the normalized weighted displacement

```text
0.75 (C − B) + 0.25 (B − A)
```

The across-strip vector is the numerical gradient of C along columns. Its cross product with the forward displacement defines a local normal. Keep columns with finite cross-product norm above one. A seed can have gaps. Transverse coupling requires both immediate neighbors to exist.

## 2. Follow a changing tangent

The [advancing front](../ribbon/front.py) is the set of current positions across the strip. It takes four substeps per saved row. A substep predicts a position five voxels forward along each unit tangent. For interior columns the normal is refreshed from the current direction and the vector between the left and right neighbors. Endpoints retain their initial normal.

Sample 21 evenly spaced positions along that normal from -10 through +10 voxels about the prediction. Round coordinates to nearest voxels, read M7 values and threshold above 127. Out-of-volume samples contribute zero. Smooth each binary profile with a Gaussian of standard deviation 1.6 voxels. This gives a local response E. It is neither an ink measurement nor a calibrated probability.

## 3. Coordinate neighboring paths

A path can follow a nearby strong response and still depart from its neighbors. Ribbon uses four simultaneous local updates at each substep. Project the displacement between the predicted position and the current midpoint of the two neighboring points onto the normal. Clamp the projection to ±8 voxels and multiply by 0.37 to obtain target offset b. Use zero at gaps or ends.

For each integer normal offset d in the sampled range, minimize

```text
0.024 (d − b)² − E(d)
```

Fit a parabola about the minimum and limit the correction to half a voxel. Update the tangent by normalizing a mixture of 55% previous tangent and 45% observed unit displacement. Dampen 22% of its component along the transverse direction at interior columns and normalize again. Record every fourth position. The mean response at the four chosen integer offsets becomes that vertex's support.

The displacement penalty promotes short, smooth changes. It can also keep a trajectory smooth on the wrong layer. No global ordering constraint prevents crossings.

## 4. Decide which vertices to keep

The [first screen](../ribbon/screen.py) requires support of at least 0.28 and both transverse edge lengths between 12 and 30 voxels. The adjacent columns must pass as well. The first failure ends that column for the rest of the strip. This limits isolated islands and excludes the outer margin.

For the second screen, take the last three **raw** rows in reverse order. With eight new rows, the reverse seed is 8, 7, 6. Grow six rows back toward row 0. Project the difference between the return location and the original seed edge onto its original unit normal. Retain a column only if the absolute projection is at most four voxels and the first screen accepts the vertex. Undefined return errors fail. Tangential offsets alone do not fail this test.

A return trip can repeat a mistake. The front and return use the same M7 data, and agreement alone cannot prove sheet identity. Check the strip in multiple CT planes and inspect its rendered fibers before accepting it.

## 5. Preserve the original

[The writer](../ribbon/surface.py) stores float32 X, Y and Z planes and a fresh metadata file per strip. Only coordinates and scale carry through. It does not copy other source channels or flatten the surface again. Import candidate directories separately. Their default identifiers are derived from the output names, so give strips distinct identifiers when combining multiple proposals in one project.
