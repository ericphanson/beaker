# Fewer bits for the same weights

These scripts round the weights of a model so that its file becomes smaller when it is compressed, with as little effect on the answers as
possible. We made the files of 31 December 2026 with them. [Smaller files](../../docs/training/smaller-files.md) explains the method, the
choice of the settings and the results.

| Script | Purpose |
|---|---|
| `prepare.py` | Choose photos, and store them as the model gets them |
| `collect.py` | Run the 32-bit model on them. For each layer, store the second moments of the inputs, and how much the answers react to a change of each output |
| `inputs.py` | The same moments from many more inputs, for the location network and the last layers of the species model |
| `quantize.py` | Choose the step sizes, round the weights, and write the new file |
| `layers.py` | Measure the effect of one layer at a time. `detector-layers.json` is the result for the detector |
| `photos.py`, `graph.py` | Read the photos, and run an ONNX file in PyTorch with gradients |
| `../finish.py` | Make the file for beaker: metadata, the answers with which browsers check a GPU, and short names |

`collect.py`, `inputs.py` and `layers.py` need a GPU to be fast (a few minutes each), and `quantize.py` takes 1 to 5 minutes on a CPU. Without
`--statistics`, it stores each weight with 8 bits, for experiments with other models.

```sh
# Detector: 400 photos
python prepare.py detect PACK --out DETECT
python collect.py detect detector-32-bit.onnx DETECT --out detect.pt
python quantize.py detector-32-bit.onnx --out ROUNDED/detector.onnx --statistics detect.pt \
    --effect 1.2e-5 --damping 0.1 --price 0.08 --layers detector-layers.json

# Species model: 2,608 crops, and 20,000 places for the location network
python prepare.py identify CROPS --out IDENTIFY
python collect.py identify species-32-bit.onnx IDENTIFY --out identify.pt
python inputs.py species-32-bit.onnx IDENTIFY PLACES.parquet --out inputs.pt
python quantize.py species-32-bit.onnx --out ROUNDED/species.onnx --statistics identify.pt \
    --effect 3.5e-10 --damping 0.03 --price 0.06 --more-inputs inputs.pt

# Cutout model: 350 birds. Quality model: 2,400 photos
python quantize.py cutout-32-bit.onnx --out ROUNDED/cutout.onnx --statistics cutout.pt --effect 1e-8 --damping 0.03 --price 0.08
python quantize.py quality-32-bit.onnx --out ROUNDED/quality.onnx --statistics quality.pt --effect 1e-8 --damping 0.1 --price 0.08
```

`quantize.py` writes a table of the layers next to the file, as JSON: the bits per weight after compression, the predicted effect, and
the relative error of the weights. For another version of a model, start with these settings, compare a few files with a larger and
smaller `--effect` on validation photos, and take the smallest one that is good enough. If the layers change, run `layers.py` again.

To test the scripts, run `uv run --with pytest,numpy,onnx,torch,zstandard pytest tools/fewer_bits`.
