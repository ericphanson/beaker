# Log

## Phase 1: right

The graph, with its 2713 nodes, reduces to this:

- Photo to 36 x 36 patches of 384 numbers, plus position; four windows of 18 x 18 patches, each with its own copy of the
  class token: 4 x 325 = 1300 tokens.
- 12 transformer blocks, 6 heads of 64. Attention stays within a window, except in blocks 3, 6 and 9, where all 1300
  tokens see each other. The hidden layer of the MLP has 1536 numbers, with the exact GELU.
- The results of blocks 2, 5, 8 and 11 pass one shared layer norm and go side by side (1536 channels) into the projector:
  a 1 x 1 convolution to 256, six 3 x 3 convolutions of 128 channels in a chain, a 1 x 1 convolution from 640 to 256, each
  with a layer norm over the channels and SiLU, and one more layer norm.
- A linear layer, a norm and a class head score the 1296 places; the best 300 give reference boxes. The queries themselves
  are learned constants, so the scores decide only which boxes are used.
- 4 decoder layers: self-attention among 300 queries (8 heads of 32), deformable attention (16 heads, 2 points each,
  bilinear), an MLP of 2048 with ReLU. Three heads at the end.

The padding mask is all false, and the anchors are the centres of the grid, so both need no storage.

The first engine does this in 32 bits with one plain kernel per operation. `engine/stages.py` compares 46 intermediate
tensors with ONNX Runtime: they agree to within 3e-6 of their largest value. The judge finds it right, with 1/100 of the
differences that Core ML has. Speed: 15 times slower than Core ML.
