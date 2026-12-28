# Data, credits and scope

Ribbon was developed with AI-assisted coding and analysis. All numerical processing runs locally with the included Python code.

## Inputs

| Public data | Segment | Volume | Evaluation z range |
|---|---|---|---|
| [Vesuvius Challenge PHerc0343](https://scrollprize.org/data_browser/PHerc0343) | w047 · 20261007213123 | 20250521140437 | 9500 through 10999 |
| [Vesuvius Challenge PHerc0306B](https://scrollprize.org/data_browser/PHerc0306B) | w074 · 20261028110559 | 20250521133212 | 8200 through 9699 |

Both are original 8.64 µm reconstructions. Each uses the level-zero M7 prediction dated 20260413222639. [Source format](https://github.com/ScrollPrize/open-data/blob/main/README.md) · [M7 model card](https://huggingface.co/scrollprize/surface_m7_nnunet) · [Mesh hashes](../benchmark/input.sha256) · [Chunk hashes](../benchmark/slabs.sha256).

Credit Tony Li, OzanM., Yiheng Wang and PaulG. for the [Kaggle surface detection solution](https://www.kaggle.com/competitions/vesuvius-challenge-surface-detection/writeups/1st-place-solution-for-the-vesuvius-challenge-su) underlying M7. We read existing surface predictions from the open-data bucket. No M7 weights are included.

Credit the Vesuvius Challenge, the institutions and contributors credited on the source pages, the creators of the public meshes and the M7 surface prediction team. The [winners archive](https://scrollprize.org/winners) credits Erwin Nieuwlaar for First Letters on PHerc0343 and Liam Warner and Nicola Bodill for PHerc0306B. Their published discoveries predate this study.

The source browsers list [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). This experiment masked mesh rows, derived new proposals and measured agreement. The repository distributes code, checksums, aggregate charts, statistics, two fitted logistic models and the Bridge correction weights. Original meshes, source imagery, upstream model weights, and derived surface proposals remain separate. Respect the applicable attribution, reuse and scholarly publication terms when using the data and rendering examples.

## Downstream ink evaluation

The [follow-up sources](INK.md#sources) include PHerc. 841 and PHerc. 1447, the M7 surface predictions, YoussefMoNader’s model-assisted PHerc. 1447 surfaces and labels, and Domenico Russo’s Reader V3 and V4. We resampled CT along predicted and reference surfaces, scored ink rankings and summarized the measurements. Only statistics, a summary plot and input checksums accompany the code. The upstream data, models and labels retain their own terms.

## Additional comparison inputs

[PHerc0211](https://scrollprize.org/data_browser/PHerc0211) uses mesh 20261028201525 registered to the original scan 20250821151803 at 9.362 µm, and the corresponding 20260413222639 M7 level zero. The original papyrus is held by the Biblioteca Nazionale di Napoli “Vittorio Emanuele III” (Officina dei Papiri Ercolanesi). Scan 20250720140115 was acquired at ESRF Grenoble. The [winners archive](https://scrollprize.org/winners) credits Priyank Aranke for the earlier PHerc. 211 First Letters result. All three objects use original level-zero masked CT from the Vesuvius Challenge open-data bucket. [Comparison hashes](../benchmark/cache.sha256) list the exact mesh files and sparse arrays. [Cache verification](../benchmark/cache.py) specifies their public locations. Generated XY sections and flattened surface views are local derivatives. Preserve data attribution and check rights separately before publishing them.

## ATLAS experiments and model provenance

Credit Samir Lerognon (Qualzz20) for [ATLAS-15k](https://huggingface.co/datasets/Qualzz20/ATLAS-15k), whose dataset card lists MIT. Ribbon subsamples existing recto grids, hides rows and measures deviations from those grids. The Bridge model and the included JSON fits use this supervision on [PHerc0175A](https://scrollprize.org/data_browser/PHerc0175A) and PHerc0306B. [PHerc0800](https://scrollprize.org/data_browser/PHerc0800) and [PHerc1203](https://scrollprize.org/data_browser/PHerc1203) are held out for both the selector and [gap repair](BRIDGE.md) tests. See [development inputs](ATLAS.md) and [transfer test](RISK.md). ATLAS terms do not replace the terms for source CT or third-party predictions. Obtain those inputs separately. No individual marks are included.

The [continuous PHerc0211 test](WIDE.md) additionally calls the upstream fibre refinement on a saved Recto frame. [Wide input checksums](../benchmark/wide.sha256) cover the original mesh and the CT and M7 mirrors. No external solver code is included.

## Related work

Local growth, mesh snapping and surface optimization have substantial prior work. Relevant examples include [VC3D in villa](https://github.com/ScrollPrize/villa) and the Surfnet, recto local solver and HerculeX projects listed in the [November awards](https://scrollprize.org/winners). The internal controls are our own implementations. The [three-scroll comparison](COMMUNITY.md) uses the frame stage of [Recto Local Solver](https://github.com/nestorvfx/RectoLocalScrollSolvers/tree/54435f432b755469c4214105037507f667dd18f9) by Mihajlo Nestorović, MIT, copyright 2026 nestorvfx, obtained separately. We did not run the other systems listed here. The proposed contribution is the particular advancing front and rejection workflow, along with a reproducible test. Priority of the underlying ideas has not been established.

## License scope

The [MIT license](../LICENSE) applies to the rights held by the author in Ribbon’s original code and documentation and the original fitted parameters in [both-geom.json](../ribbon/models/both-geom.json) and [both-m7.json](../ribbon/models/both-m7.json). The same scope applies to the original [Bridge parameters](../ribbon/models/bridge.npz), trained here from initialization without third-party weights. The JSON files contain feature definitions by name, standardization statistics, logistic slopes, an intercept and a stopping threshold fitted here. They carry no third-party neural network checkpoint, scan, trace or individual label. [Fit procedure](RISK.md).

This grant does not cover external inputs, upstream software, other parties’ rights or CT-derived images. [Vesuvius Challenge open data](https://github.com/ScrollPrize/open-data/blob/main/README.md) uses [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) with source-specific conditions. The demo requests the listed public files only with the fetch flag. Keep source notices, attribution, links and a description of modifications with any permitted reuse. Check applicable permissions separately before redistributing data or images or making a scholarly publication.
