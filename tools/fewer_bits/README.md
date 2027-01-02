# Fewer bits for the same weights

These scripts round the weights of a model so that its file becomes smaller when it is compressed, with as little effect on the answers as
possible. We made the files of 31 December 2026 with them. [Smaller files](../../models/smaller-files/README.md) explains the method, the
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
# Run all commands in tools/fewer_bits
uv venv --python 3.12
. .venv/bin/activate
uv pip install aiohttp numpy onnx onnxruntime opencv-python-headless pandas pillow pyarrow torch zstandard

# Detector: 400 photos of the 560 that prepare.py chooses
python prepare.py detect PACK --out DETECT
python collect.py detect detector-32-bit.onnx DETECT --count 400 --out detect.pt
python quantize.py detector-32-bit.onnx --out ROUNDED/detector.onnx --statistics detect.pt \
    --effect 1.2e-5 --damping 0.1 --price 0.08 --layers detector-layers.json
python ../finish.py detect ROUNDED/detector.onnx --name bird-orientation-detector-v3.1.0 --like RELEASED-DETECTOR.onnx \
    --out FINISHED

# Species model: 2,608 crops, and 20,000 places for the location network
python prepare.py identify CROPS --out IDENTIFY
python collect.py identify species-32-bit.onnx IDENTIFY --count 2608 --out identify.pt
python inputs.py species-32-bit.onnx IDENTIFY PLACES.parquet --out inputs.pt
python quantize.py species-32-bit.onnx --out ROUNDED/species.onnx --statistics identify.pt \
    --effect 3.5e-10 --damping 0.03 --price 0.06 --more-inputs inputs.pt
python ../finish.py identify ROUNDED/species.onnx --name bird-species-model-v2.1.0 --out FINISHED

# Cutout model: 350 birds, which a detector finds in the 560 photos
python ../../models/smaller-files/evaluation/detect.py BOXES DETECT --model released=RELEASED-DETECTOR.onnx
python prepare.py cutout DETECT --birds BOXES/released.parquet --out CUTOUT
python collect.py cutout cutout-32-bit.onnx CUTOUT --out cutout.pt
python quantize.py cutout-32-bit.onnx --out ROUNDED/cutout.onnx --statistics cutout.pt --effect 1e-8 --damping 0.03 --price 0.08
python ../finish.py cutout ROUNDED/cutout.onnx --name bird-cutout-768 --out FINISHED

# Quality model: 2,400 of the 560 photos and the 1,947 in VAL2
python prepare.py quality DETECT VAL2 --out QUALITY
python collect.py quality quality-32-bit.onnx QUALITY --count 2400 --out quality.pt
python quantize.py quality-32-bit.onnx --out ROUNDED/quality.onnx --statistics quality.pt --effect 1e-8 --damping 0.1 --price 0.08
python ../finish.py quality ROUNDED/quality.onnx --name quality-model-v2.1 --out FINISHED
```

The docstrings of the scripts describe PACK, CROPS, PLACES and VAL2. `finish.py cutout` also overwrites `beaker/src/engines/check-masks.png`,
which is part of beaker. Don't skip `finish.py` for the species model: beaker refuses the file that `quantize.py` writes, because it expects
NaN for an unknown location.

`quantize.py` writes a table of the layers next to the file, as JSON: the bits per weight after compression, the predicted effect, and
the relative error of the weights. For another version of a model, start with these settings, compare a few files with a larger and
smaller `--effect` on validation photos, and take the smallest one that is good enough. If the layers change, run `layers.py` again.

To test the scripts, run this command:

```sh
uv run --python 3.12 --with numpy,onnx,onnxruntime,opencv-python-headless,pandas,pillow,pytest,torch,zstandard pytest tools/fewer_bits
```
