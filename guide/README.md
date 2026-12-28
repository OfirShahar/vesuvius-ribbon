# Illustrated guide

Run from the repository root with Python 3.10 or later.

```sh
python guide/build.py . run/guide
```

Open `run/guide/index.html` in a browser. The page is self-contained. Publish this single file at `guide/index.html` on the Pages branch. For the static README figure, evaluate the function in `banner.js` in the page context and save the SVG string it returns as `docs/ribbon.svg`. Running it changes the selected tool to Bridge.

All three drawings are original mathematical illustrations with the direction of growth running across the page. The rows and path cutoffs illustrate how to read the proposals. The display slider only reveals or hides geometry. It does not change measured results.

For Bridge, the build script converts the first two fractions for each method in [the compact comparison](../benchmark/bridge/metrics.json) back to counts out of 108 sites per patch. The top bars count deviations over ten voxels. The lower chart subtracts the halfway join’s count within three voxels from the corresponding Bridge count for each patch. For Extend and Screen, the source is the [PHerc. 211 comparison](../docs/WIDE.md). All areas use the published reference geometry. The HTML contains counts and summary statistics, with no CT, mesh coordinates or M7 arrays. See [credits and input terms](../docs/SOURCES.md).
