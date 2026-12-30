# Fewer bits for the same weights (work in progress)

These scripts round the weights of the detector and the species model so that the files become smaller when they are compressed. They
will replace the present methods of `tools/shrink.py` and `species_model/coarsen.py`. No released file was made with them yet.

1. `collect.py` runs the 32-bit model on training or validation photos (`graph.py` runs an ONNX file in PyTorch). For each layer, it
   stores the second moments of the inputs, and how much the outputs of the model react to a change of each output of the layer.
2. `quantize.py` chooses a step size for each row and each column of a matrix, so that rounding has about the same effect on the model's outputs
   for every weight. Then it rounds one column after the other and corrects the error with the columns that follow (GPTQ).
   One number, `EFFECT`, decides how small the file gets. The model only needs Cast, Mul and Add to unpack its weights when it opens.
3. `proxy.py` compares the outputs of a file with those of the 32-bit model on a few validation photos.
