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
   be copied, and those with 8 columns have elements that are not valid and overwrite others when not checked. A
   last chunk of 16 keys in attention gives wrong numbers, 32 is fine. (The cause: 51.)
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
5. Chunks of 64 keys gave wrong numbers (the cause: 51). It was slower as well (54 against 36 us), so it was not pursued.
7. 16-bit sums in attention fail the judge's limit for the confidences. Small gains in precision-sensitive places are not
   worth it. A mean difference (0.00083 against 0.00075 for Core ML) would have passed; the 99th percentile did not.
8. A warning. Splitting a prediction into two command buffers seemed to take 23% off, most when split in the middle. It was
   a race: the buffers are not tracked by Metal, so the second half ran beside the first, on old numbers. `engine/ab.py`
   now compares the answers to the bit as well as the times. With a fence the split is right and worth about 90 us, because
   the GPU starts while the processor still encodes.
11. What the race showed is still useful: work that overlaps fills the GPU better. The photos of a batch are independent, so
   three of them are under way at once, each in its own scratch: `many` took 30% less time.
13. Tiles of 8 rows cost as much as tiles of 16. 16 rows is the smallest useful height.
14. Attention with 16 queries at a time and not 32 took a third less time (`world` 101 to 67 us). 32 queries need about 290
   16-bit registers per thread for queries, scores, weights and sums. My explanation, not proven, is that fewer SIMD groups
   then share a core.
17. Passes could overlap without barriers if each threadgroup waited for counters that earlier ones raise. Up to 17% to gain
   (the reference product takes 29.5 us with barriers and 24.6 without). Metal gives no promise that one threadgroup goes
   on while another waits for it, and the tensors of Metal Performance Primitives cannot be declared coherent between
   threadgroups. Such an engine would be right by luck, so it was not built.
19. A single tile of 16 x 64 x 2048 takes about 23 us in one SIMD group, whether it shares the GPU with others or not: one
   SIMD group gets about a sixth of the matrix rate of a core. Small passes therefore need many small tiles, at least six
   to a core. Four SIMD groups that share the inner dimension halved this pass (20), and 32 columns instead of 64
   helped the projector and the decoder (25, 26).
24. 8-bit products (8-bit inputs as well as weights) are 1.6 times as fast, and the MLP is half of the arithmetic. Before
   building it, a test rounded only the hidden layer of the MLP to 8 bits, with a scale for each 64 numbers. The errors
   were four times those of Core ML, far over the limit.
29. The round trip of a small dispatch costs the same with Metal 4's command queue as with the old one, and spinning saves 13 us at most.
31. 8-bit weights would halve the 57 MB read for each photo. They were 12% slower, both at full clock and under sustained load,
   where the clock falls to about half. 48 different matrices are read as fast as one, so memory does not limit it.
34. Two or four 32-column tiles side by side in one threadgroup are faster than single tiles of 64: 5 to 10% for each large
   pass (34, 35, 37). Why is not known; the test kernels show the same to within 1%, on several runs. With barriers between
   passes 16 rows are best for `narrow`; without barriers 32 rows, by a third. Batches overlap, so they use 32.
38. The three neighbours in a line of a 3 x 3 convolution lie one after another in memory, so a tensor with 384 columns whose
   rows start 128 apart overlaps itself, and nine products become three. The answers stay the same to the bit.
39. Neither an empty command buffer ahead nor a first half of the photo brings the start of the GPU forward: 90 us from commit to
   start, whatever comes first.
41. The tail of 16 keys once more, because the gain would be 0.8 us in each windowed block. It is wrong in the same way when
   its product is not accumulated and when it loads its own queries. Alone, the products of `matmul2d` in all these shapes,
   accumulating or not, and the row reductions agree with plain arithmetic, so the fault is elsewhere in the kernel.
   Found in 51.
44. Photos in step beat photos that merely overlap: with one barrier for four of them, the end of a pass is paid once for
   four. Groups of 2, 3, 4, 6, 8 and 16 were tried, with one to three groups under way. Four in two groups need the least
   memory of those that cannot be told apart. My first numbers for this were worthless: the settings were weak C++ symbols,
   which the loader may share between the builds that `ab.py` loads into one process, and three groups wrote past the end of
   an array of two, a crash. The table was measured again after both were mended. Symbols of the earlier builds were
   checked: nothing of the engine is weak there, so the older comparisons stand.
45. Four passes of a block work on each token alone, so one threadgroup could take 16 or 32 tokens through all four and only
   wait for itself. The arithmetic promised up to 270 us. The test kernel was slower in all 16 shapes. Two reasons: 82 groups of
   16 rows on 40 cores mean three rounds for some cores where 2.05 would do; and with four photos in step, where that
   matters little, it was still 12% slower. Many independent small threadgroups use the matrix hardware better than one group that
   waits for its own members.
46. To see what limits a pass, take parts out of it and time what is left, wrong answers and all. `convolve`, 15.0 us: 2.9 is
   the floor of any pass, the norm 1, reading different weights 1.4, the three products 11, which is 17 GMAC/ms where 34 were
   seen elsewhere. The first guess, that cores finish unevenly, was wrong: one threadgroup for each line of the grid was slower. More and
   smaller SIMD groups helped a little (47).
48. The same for attention. In `window` (24.7 us) the exponentials, the maximum and the sum take 0.5 us together, the two products
   about 7 each, and 5 are fixed. In `world` (67 us) the products take 43 at 30 GMAC/ms, which is near the best rate, and 5
   went into one line that rescaled the running sums in every chunk of keys, though most chunks do not raise a maximum.
49. The fixed part was largely the way results were written: one register at a time, two bytes each, though each lane holds four columns
   next to each other. Four at once cost nothing in precision and helped nearly every small pass. `join` and `narrow` did
   not change.
51. The wrong tail, found at last by running `attend` alone against plain arithmetic: right with 336 keys, where the tail is
   full, and wrong with 325, where it is masked. The mask was `if (column >= last) s[i] = LOW`, a conditional store into a
   cooperative tensor of 16 x 16. Written as `s[i] = column >= last ? LOW : s[i]` it is right. The two mean the same, so this looks
   like a fault of the shader compiler of macOS 26.6.2. Other widths (32) were right both ways. No other kernel stores into a
   cooperative tensor under a condition.
54. Joining passes failed for the large products (45) and works here: three small passes over the same 19 groups of rows, where
   the floor of a pass, 2.9 us, was a good part of each.
56. Why 39, 40 and 55 did not help: the 90 us from commit to start are the GPU waking up, and it goes back to sleep at once when it
   has nothing to do, also while it waits for an event. With something small still running, the start takes 40 us.
57. A gain that was not kept. Polling a shared event instead of sleeping in `waitUntilCompleted` looked like 16%, though the
   polling itself saves only about 60 us. The rest: the same work takes the GPU 3.73 ms with the processor asleep and 3.21 ms
   with a core spinning, in short bursts on a warm machine. Sleeping for a part and polling after that gives a part of the gain. On a cool
   machine it is 3%. In continuous work the core and the GPU share one budget of power, and polling is 5% slower. The judge measures
   short bursts and would have rewarded it. Whoever needs single photos in bursts at any price can have it.
58. Threadgroups that share keys help and those that share queries, or heads that share nothing (36), do not. Together with 34, 35 and 62
   this gives one rule: tiles that read the same large input should run side by side at the same time. Rows of tiles in the
   usual order do that already for the products.
61. The profile adds up to 1821 us, the network in one piece takes 1993. At experiment 37 it was 2027 and 2066. A pass that runs ten times in a row
   finds its data in the caches, so its gains are flattered a little; `ab.py` decides. A supposed loss of 5% from the
   32 spare rows of the NaN repair was the clock: in turns, 1.006 [0.979, 1.031].
70. What was right about 57 without what was wrong. A thread that sleeps in `waitUntilCompleted` wakes 60 us after the GPU is done, so it
   now sleeps until 20 steps before the end, 0.15 ms, and polls for the rest. On a hot GPU, in stretches of 3 s in turns
   (`engine/hot.py`), this costs nothing that can be told from noise. Two traps. A timer instead of the command buffer overslept by
   hundreds of microseconds. And after polling, nobody has asked the command buffer for errors, so the answers get a mark before
   each photo, and when one is left the engine waits, asks, and fails. That was tested by leaving out the last steps on purpose.
71. The smallest hidden units that together hold a thousandth of an update number 43 in the first block, 0 to 2 in the others.
72. Seven products took 0.85 of the time of eight, close to 7/8, but tiles with half the inner dimension and 16 rows are so much worse than
   those of 32 x 32 x 384 that nothing is left.
74. The first profile of batches showed passes whose shape was only right for single photos. A batch has to equal single photos to the bit,
   which limits the choice: the order of additions must stay the same, and `convolve` with 32 rows does not give the same last bits.
77. All 16-bit types and 8-bit weights run at the same rate. Only 8 bits on both sides are faster, 0.54 of the time, and 78 shows what they
   cost: with only `project` in 8 bits, the least harmful of the large products, the errors are twice the limit. In absolute terms they are small, 0.13
   pixels and 0.0035 of confidence on average, and no box is lost. Whether that is good enough is not for this gate to say. If it were, the large
   products, about 1.0 of 1.8 ms, would take about half as long.
79. A step of a chain in one threadgroup takes 2 to 5 us, whatever little it does. So small passes with long chains are slow though they
   compute next to nothing. 80 tried to join more of them and lost for the reason of 45.
89. What is left of attention is its two products, at 30 GMAC/ms. 90, 91 and 71 looked for arithmetic that is certain to be
   empty (weights that round to 0, dead units, units below the rounding). There is next to none.
92. 49 had missed kernels that do not write from tiles. 93 follows from 87: products read their left rows faster from device
   memory than from threadgroup memory, so a pass that only sorts the photo pays for itself. For the short chains in `refer` this is not so (94).
95. The idea was that a pass in `world` is less than two tiles long, so that cores stand idle at its end. Halving the tiles made it slower, so
   that is not what costs the time.
97. Found through 96: eight photos in step won short runs and lost 10% on a hot GPU, so memory that does not fit the caches costs power. The first try was wrong:
   attention leaves the last 12 rows of its result alone, and `join` relied on them being 0. They now lie behind the shared part.
   The spare rows from the repair of the NaN fault are gone: since the tails have 16 keys (51), nothing reads past the end.
98. 27 and 28 again in another form, with the same result: work put beside a pass that leaves cores free gains nothing.
107. 108 is the only way found to let the GPU work during the copy of the photo. It gains 1% and costs 1.7%, because the passes at the front get
   shorter and there are three more of them.
110. An attempt to explain why the network takes longer than the sum of its passes (61). It is neither the change of pipelines nor of
   buffers (109). Three blocks at a time take exactly their sum, twelve without a pause 5% more, so the GPU seemed to slow down within a millisecond. In
   the last profile, on a quiet machine, the difference was 43 us instead of 130 to 170. So it depends on what else runs, and that it is a matter of power is
   a guess that fits, not something measured.
115. The only work found that is the same for every photo. In the profile it is one of eight small passes; its place beside another one makes the gain
   smaller still.
118. A test kernel can mislead: one large dispatch instead of four gained 1.9% there. In the network the four overlap, and nothing is left.
119. Shorter waits before the start gain nothing in a row of photos, as in 82.
123. The header files on this Mac are of macOS 27 and name settings for kernels that wait for each other (`forwardProgressUsage`,
   `contentionRelief`). 17 was not built because Metal promises no progress between threadgroups; it estimated up to 17%. With macOS 27 that
   could be tried again. It could not be tested here, on macOS 26.6.2.
125. Batches of 2 to 8 photos would gain 0.4 to 1.2%, those of 16 nothing.
127. The end: experiments 98 to 127, on the shapes of passes, on joining and splitting them, on waits between processor and GPU, on memory
   and its layout, and on options of Metal, gained 0.8% for single photos (103 and 115) and 1.0% for batches together.

## The budget at the end

Microseconds on the GPU for a photo, at full clock, from `detect_profile`. The start is the engine after experiment 4, which had no form of its own for
batches.

| Part | Single, start | Single, end | In batches, end | GMAC | GMAC/ms, single and in batches |
| --- | --- | --- | --- | --- | --- |
| project, join | 400 | 378 | 335 | 9.2 | 24, 27 |
| widen, narrow | 770 | 686 | 634 | 18.4 | 27, 29 |
| window, world | 646 | 305 | 266 | 6.8 | 22, 26 |
| Photo to patches | 29 | 19 | 18 | 0.4 | 21, 22 |
| Projector (gather, convolve, fuse) | 182 | 119 | 94 | 1.9 | 16, 20 |
| Scoring, choice, first queries, values | in the next | 53 | 29 | 0.5 | 10, 18 |
| Decoder and heads | 453 | 211 | 106 | 1.9 | 9, 18 |
| Sum | 2480 | 1769 | 1481 | 39.0 | 22, 26 |
| In one piece | 2564 | 1812 | 1514 | | |

The best rate measured for these products without any barrier is about 34 GMAC/ms, so 39.0 GMAC take at least 1.15 ms. (The table at the start
left out the patches and a part of the scoring.) Single photos get 0.65 of that rate and batches 0.78. The rest goes to the ends of about 100 passes, to products with a short inner side (attention,
projector), and in the decoder to passes with work for only 19 of 40 cores.

## Continuous work

`engine/sustain.py`: 20 s without a pause for each engine, twice in opposite orders, after experiment 54.

| | First second | Last 10 s | Last 10 s, of Core ML |
| --- | --- | --- | --- |
| Core ML, single photos | 5.73 ms | 7.70 ms | 1 |
| Engine, single photos | 2.35 ms | 4.08 ms | 0.53 |
| Core ML, batches of 16 | 5.70 ms | 8.79 ms | 1 |
| Engine, batches of 16 | 1.81 ms | 4.30 ms | 0.49 |

The advantage shrinks when the GPU slows down: from 0.41 to 0.53 for single photos, from 0.32 to 0.49 for batches. Batches lose
their lead over single photos altogether, though they were measured last, on a warmer machine. So the limit is then power, and what
counts is energy per photo, not how well the GPU is filled.

Again at the end, after experiment 127. The GPU slowed down far more this time, for both; why is not known.

| | First second | Last 10 s | Last 10 s, of Core ML |
| --- | --- | --- | --- |
| Core ML, single photos | 5.98 ms | 14.28 ms | 1 |
| Engine, single photos | 2.62 ms | 6.93 ms | 0.49 |
| Core ML, batches of 16 | 7.73 ms | 14.03 ms | 1 |
| Engine, batches of 16 | 2.45 ms | 5.86 ms | 0.42 |

In between, after 64 and 70, it was 0.56 and 0.58 for single photos and 0.47 for batches. The runs differ too much to say how much of this is the engine; in turns on a hot GPU,
97 alone gained 1.6 and 3.8%.

## Which Macs

Known, from Apple's feature set tables (March 2026) and the guide to Metal Performance Primitives:

- Tensors in shaders need Metal 4, so macOS 26, and a GPU of family Apple7 or later, which is every Mac with an M1 or newer.
  Before macOS 26, and on Intel, the shaders do not compile and the engine does not open.
- The matrix hardware in the GPU cores is new in the M5 (family Apple10). On older GPUs the same calls exist, without it.
- All products of this engine use it: `matmul2d` in every kernel but `awake`, `cut`, `score`, `choose` and `normal`. There is no other way
  through the network, so on an older GPU everything would run on the ordinary arithmetic units.

Not known, since this Mac has an M5 Max and nothing else was at hand:

- Whether the shaders run on an M1 to M4 at all. Their registers may hold tiles in another order. `layout` checks that when the
  engine is first opened on a GPU and a version of macOS, and the engine then fails to open. The failure was tested by breaking
  the formula on purpose.
- How fast it would be there. The tile sizes were chosen on this GPU by measuring, and nothing says that they suit another. I would expect
  Core ML to be the better choice on those Macs. According to a report on the web, llama.cpp switches its own use of these
  operations off for M1 to M4 by the name of the chip; I have not checked that in its code.
- How an M5 or M5 Pro with fewer cores behaves. Several shapes were chosen for 40 cores.

## Cases that the judge does not try

`engine/edges.py` tries them. What it found, and what is now mended:

- After one photo with NaN, every later answer of that engine was wrong. The last chunk of keys in attention runs over the
  end of the buffer. Those rows have the weight 0, but 0 x NaN is NaN, and what lay there was left over from the photo
  before. Since 51 the last chunk is shorter and reads only rows that the same photo has written. Ordinary photos were never affected. A photo with NaN or infinity still
  gets NaN as its own answer, without an error.
- An error of the GPU in the first of the two command buffers of a photo was not looked at, so the answer would have been
  wrong without a word. Found by reading the code; it has never been seen to happen, and there is no test for it.
