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

## The budget at the start

Multiplications and additions, in billions of pairs (GMAC):

| Part | GMAC |
| --- | --- |
| Blocks: queries, keys, values, output | 9.2 |
| Blocks: MLP | 18.4 |
| Attention products, 9 windowed blocks | 2.9 |
| Attention products, 3 global blocks | 3.9 |
| Projector | 1.9 |
| Scoring of the places | 0.3 |
| Decoder | 1.9 |
| All | 38.4 |

Rates measured with small test kernels (medians, machine busy), for a product of 1312 x 384 with 384 x 1536 in tiles by
`matmul2d` of Metal Performance Primitives, which uses the matrix hardware of the M5 cores:

| Kernel | ms | GMAC/ms |
| --- | --- | --- |
| half x half, tile 64 x 64, 4 SIMD groups | 0.035 | 22 |
| half x half, tile 32 x 64, 2 SIMD groups | 0.035 to 0.041 | 19 to 22 |
| half x half, tile 32 x 32, 1 SIMD group | 0.039 to 0.043 | 18 to 20 |
| half x int8 | the same as half x half | |
| int8 x int8 | 0.021 to 0.024 | 32 to 36 |
| half x half, ten times as many rows | 0.29 to 0.34 | 22 to 26 |

A barrier between two dispatches costs about 1 microsecond; an empty command buffer takes 0.15 to 0.2 ms from commit to
the return of `waitUntilCompleted`. So the lowest time to hope for is 38.4 / 24 = 1.6 ms of arithmetic, plus the ends of
about 100 passes, plus the round trip: near 2.2 ms, or a ratio of 0.4 to the 5.7 ms of Core ML. Whatever lies between
matrix products (norms, softmax, GELU) has to happen in registers beside them, or it adds to that.

## Phase 2: fast

1. The first engine for the matrix hardware. What it does differently from the graph:
   - All products are 32 x 64 or 16 x 64 tiles of `matmul2d`, with 16-bit inputs and 32-bit results in registers.
   - A layer norm before a product is folded into it (see the head of `shaders.metal`), so a norm needs only the mean and
     the variance of each row, and the pass before gathers those from its registers.
   - Attention never writes its 1300 x 1300 weights: 32 queries of a head go through the keys 32 at a time and keep a
     running maximum, a running sum and a running result, all in registers.
   - The layer scales are multiplied into the matrices. The grid has a border of zeros, so convolutions and bilinear
     lookups need no tests, and a 3 x 3 convolution is nine shifted matrix products.
   - Five passes per transformer block instead of about forty operations.

   Right at once, and about 0.27 of Core ML while the machine is busy. Two traps on the way. Cooperative tensors cannot
   be copied, and those with 8 columns have elements that are not valid and overwrite others when not checked. An
   accumulating `matmul2d` of 32 x 64 with an inner dimension of 16 gives wrong numbers in two of its eight 16 x 16
   blocks on macOS 26.6.2; 32 is fine.
2. A profile that can be trusted. The GPU's clock wanders with the load on the machine (the same pass takes 30 to 60 us), so
   `detect_profile` times ten runs in a row of each pass between two runs of a fixed product, and reports the median ratio
   to that product, scaled to the 29.5 us which it takes at full clock. The sum of the passes then agrees with the whole to
   4%: before this, one form of the engine seemed 30% faster than the other, which was only the clock.

   | Stage, after experiment 4 | Passes | us |
   | --- | --- | --- |
   | widen: norm, MLP in, GELU | 12 | 404 |
   | narrow: MLP out, residual | 12 | 366 |
   | world: global attention | 3 | 325 |
   | window: windowed attention | 9 | 321 |
   | project: norm, queries, keys, values | 12 | 283 |
   | join: attention out, residual | 12 | 117 |
   | Projector: gather, convolve, fuse | 8 | 182 |
   | Decoder, with scoring, choice and heads | 42 | 453 |
   | patches | 1 | 29 |
   | All, sum of the above and measured whole | 101 barriers | 2480, 2564 |

3. Tile shapes matter most where a pass ends in a wide inner dimension: 16 x 64 beats 32 x 64 by 20% in `narrow` and
   `join`. With 1312 rows, 32-row tiles make 41 rows of threadgroups for 40 cores.
5. Chunks of 64 keys gave wrong numbers. The cause was not found: the position arithmetic for 64 columns, or the accumulating
   product with an inner dimension of 64. It was slower as well (54 against 36 us), so it was not pursued.
7. 16-bit sums in attention fail the judge's limit for the confidences. Small gains in precision-sensitive places are not
   worth it. A mean difference (0.00083 against 0.00075 for Core ML) would have passed; the 99th percentile did not.
