# Files with fewer bits

The measurements behind [Smaller files](../../docs/training/smaller-files.md), which explains the method and discusses the results. `released` is
always the file before, and `32-bit` the model with its original weights. [`tools/fewer_bits`](../../tools/fewer_bits/README.md) makes the files.

| File | Contents |
|---|---|
| `candidates.csv` | The settings and sizes of all files that we tried. `effect` is the option `--effect`, and `unweighted` the share of the inputs' moments that comes from all positions alike |
| `detector-dev.json`, `detector-test.json` | The detector on validation and test photos: value, change from the released file, and its 95% interval. Made by `detect.py` and `compare_detectors.py` |
| `species-dev.json`, `species-test.json` | The same for the species model. The answers were computed as in `compare.py run` of [`species_model`](../../species_model), for several files at once |
| `distances.csv` | How far the answers are from those of the 32-bit model, as the mean Kullback-Leibler divergence on validation photos. The 3,500 photos are half natural and half balanced, and only 3 of them were also used for the rounding. For the detector, it is the `effect` from [`layers.py`](../../tools/fewer_bits/layers.py), for each photo |
| `cutouts-dev.md` | The complete evaluation of the new cutout file and the one before, on all validation photos |
| `species-times.json` | How long the native program takes to name birds, with the file before, with a file that always takes one bird, and with a file that takes any number, on machines of GitHub. Made by `species_times.py` |
| `cutouts.csv`, `quality.csv` | The cutout and quality models on validation photos, made by `small_models.py` |
| `logs/detector.log`, `species.log`, `cutouts.log`, `quality.log` | The output of `quantize.py` for the four released files. For each layer: the number of weights, the bits per weight (H0, the entropy), the predicted effect in nats, and the relative squared error of the weights |
| `logs/detector-layers.log`, `species-layers.log` | The output of `layers.py`: for each layer, the predicted and the measured effect if only this layer is rounded |

The final species file is 0.06 MB larger than `s-3`, because it also contains the names of the species and the answers with which beaker
checks a GPU.
