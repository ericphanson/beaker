# Beaker in browsers: measurements and experiments

This report has what we measured and tried from December 27, 2026 to January 1, 2027, while beaker learned to run in browsers,
including what did not work. Much of it is about models and programs that beaker no longer uses, so it explains decisions and is
not a description of the present website. [web.md](../../docs/development/web.md) describes how the website works today, and
[SPEED.md](SPEED.md) has the times of a whole visit for each version.

| Chapter | Measured | What ran the models on the CPU | Models |
|---|---|---|---|
| [Same results](#are-the-results-the-same), [times](#how-long-it-takes), [threads](#threads) | December 27 to 29, for beaker 0.7.0, unless the text says otherwise | ONNX Runtime Web 1.31.1 | those of 0.7: version 2 of the detector, version 1 of the species model, PaQ-2-PiQ for the quality |
| [ONNX Runtime Web](#onnx-runtime-web) | December 27 to 29, for 0.7.0 | ONNX Runtime Web 1.31.1 | those of 0.7. Also BiRefNet_lite, which was replaced by our own cutout model shortly before the release |
| [Our own engine](#our-own-engine), [our own build of ONNX Runtime](#our-own-build-of-onnx-runtime) | December 31, after 0.8.0 | both | those of 0.8 |
| [Hosting and storage](#hosting-and-storage) | December 27 | | |
| [Fast on slow connections](#fast-on-slow-connections) | December 29 to January 1, from 0.7.0 until after 0.8.0 | | |
| [Waiting](#waiting) | December 30, for 0.8.0 | ONNX Runtime Web | those of 0.8 |

The present models are faster and need less memory than those of 0.7:

| | In this report | Since 0.8, in ONNX Runtime Web | Comparison |
|---|---|---|---|
| Detector, 2 threads, EPYC 9575F | version 2: 1,022 ms, 440 MB | version 3: 358 ms, 181 MB | [speed](../../models/detector/training/README.md#speed) |
| Detector, WebGPU, RTX 3090 | version 2: 28.9 ms | version 3: 30.2 ms | |
| Species model, 2 threads, EPYC 9554 | version 1: 633 ms per bird, 352 MB | version 2: 278 ms, 275 MB | [speed](../../models/species/evaluation/RESULTS.md#speed) |
| Quality model | PaQ-2-PiQ | our own model: about a quarter of the time, and less memory | [results](../../models/quality/evaluation/RESULTS.md) |

The scripts are in this directory and in [models](models/README.md), and start with a comment on how to run them.

## Are the results the same?

Yes, in all three browsers:

| Compared with the native build | Result |
|---|---|
| 260 public-domain photos: pixels, thumbnails, crops as JPEG and PNG, capture time, focal length, place | identical |
| The same photos: sharpness | 53 values differ in the last digits, by a factor of at most 4 × 10⁻⁷ |
| JPEG (progressive, gray, CMYK, all 8 orientations), PNG and WebP with and without transparency, TIFF, BMP, RAW | identical, except for sharpness as above |
| HEIC, truncated files | the same error messages |
| 8 photos with 10 birds, with the detector and species model: birds, names, verdicts on sharpness, which photos to keep | the same; boxes differ by less than 0.1 pixels |
| A collage of these birds | the same arrangement, with birds shifted by a few pixels |

The RAW files were synthetic, with a preview in the format of CR2, NEF, ORF and RW2. Files from real cameras, CR3, ARW, DNG
and RAF were not tested.

On the RTX 4090 and the EPYC processor of the [next chapter](#how-long-it-takes), 40 photos had the same birds, species, poses,
habitats, verdicts and suggestions as in the native program. The boxes of the 49 birds differed by less than 0.01 pixels.

**Joints**, January 1, with the present detector: on 90 photos with 197 birds, Chromium found the same boxes and joints as the
native program, except for rounding. Visible joints differ by at most 0.0005% of the bird's length, on the CPU and with WebGPU.
Finding the joints of all birds of a photo takes 639 ms (median) with 4 threads on a busy server, where the detector takes 565 ms,
and 45 instead of 32 ms on an RTX A4500.

## How long it takes

All times are from a rented server with an EPYC 9575F and no GPU, of which we had 16 cores and which ran nothing else. The
browsers are those of Playwright 1.66.1 on Linux: Chromium 161, Firefox 162 and WebKit 27.2, which is not quite Safari.

Without a model, in milliseconds per photo, on one thread in the browser and with all cores in the native build:

| | Native | Chromium | Firefox | WebKit |
|---|---|---|---|---|
| **3 megapixels** (median of 260 photos): decode | 8 | 16 | 17 | 19 |
| thumbnail | 2 | 4 | 3 | 4 |
| sharpness of a head | 1 | 1 | 1 | 1 |
| crop as JPEG | 7 | 8 | 8 | 8 |
| **12 megapixels**: decode | 27 | 49 | 51 | 56 |
| **24 megapixels**: decode | 53 | 97 | 104 | 108 |
| thumbnail | 4 | 23 | 56 | 41 |
| crop as JPEG | 56 | 62 | 62 | 70 |
| **48 megapixels**: decode | 104 | 191 | 195 | 216 |

The large photos are enlarged small ones. Their files are smaller than those of a camera, so real photos will take longer to
decode.

With the models in ONNX Runtime Web on 4 threads (median of 8 photos of 3 megapixels, in milliseconds):

| | Chromium | Firefox | WebKit | of which in the model |
|---|---|---|---|---|
| Find the birds | 723 | 743 | 702 | 99% |
| Name them | 291 | 308 | 283 | 97% |
| Cut them out (12 photos, measured later) | 241 | | 266 | about half |
| Arrange 10 birds in a collage of 1500 × 1000 | 446 | 415 | 438 | none |

WebKit had four threads for the first two rows. It now has one, so the two models take about three times as long there as with four
([times per model](#on-the-cpu)).

So beaker's own code is fast enough, and the models are what matters. A GPU makes them much faster: with WebGPU in Chromium on an
NVIDIA RTX A4000, the detector took 32 ms, the species model 15 ms and the cutout model 40 ms per photo. That was a different
machine, so the times cannot be compared directly with the table. The first photo there took about 6 s, because the browser first
had to start the runtime, open the model and compile its shaders.

**A complete visit**, measured with `whole.mjs` in Chromium 161. The browser got the files from the same
machine, so add the time for the download. The three models had 54 MB then, which take 9 s at 50 Mbit/s without compression, and
have 18 MB now with gzip. The first two rows are the sum for the detector, the
species model and the quality model:

| | RTX 4090, WebGPU | RTX 3090, WebGPU | EPYC, 4 threads |
|---|---|---|---|
| Open the models on the first visit, including the check of the GPU | 1.9–2.8 s | 5.1 s | 1.5 s |
| The same on later visits | 1.6 s | 4.9 s | 1.4 s |
| Find the birds in a photo | 0.02 s | 0.04–0.07 s | 0.6–0.8 s |
| Name them | 0.01 s | 0.05 s | 0.3 s |
| Quality score | 0.01 s | 0.01 s | 0.06 s |
| Open the cutout model | | | 0.3–0.4 s |
| Cut out all birds of a photo | | | 0.24 s |

On the 4090 and the EPYC, the times for photos are medians of 40 photos of 3 megapixels. The first photo after opening a model
takes up to 0.3 s longer on a GPU. With one thread, the detector takes 2.1 s and the species model 0.9 s per bird.

We measured the cutouts later, when beaker had its own cutout model, on 12 photos with 13 birds. This EPYC was shared with others
and about a third slower than before. In WebKit, which had two threads then, all birds of a photo took 0.27 to 0.30 s. With one
thread, they take 0.35 to 0.39 s in both browsers. On an RTX A4000 with WebGPU, they take 0.22 s, and the cutout model opens in
1.6 s on the first visit and in 0.7 s later. Only 0.04 s of the 0.22 s are spent in the model. The rest is beaker's own code,
which enlarges the masks and cleans the colors at the edges. It has become faster since then, because it now cleans only the part
of the photo where the bird is. For one bird in a photo of 5 megapixels in Chromium, with one thread on a busy server, it takes
0.09 s instead of 0.17 s in addition to the model. The results are identical. The collage of these birds looks the same as that of
the native program in all of these browsers.

For a collage, large birds are scaled down before they are cut out, because the GUI keeps at most 1,100 pixels of each
(`most` in `cut_out`). With one thread on the busy server, a bird that is 4,334 pixels wide in a photo of 22 megapixels took
0.5 s instead of 1.7 s in Chromium, and 0.5 to 0.6 s instead of 1.7 s in WebKit. In a photo of 24 megapixels, it was 0.7 s
instead of 1.2 s and 0.7 s instead of 1.4 s. On 43 photos of the [development set](../../models/cutout/evaluation/PLAN.md) with birds
of more than 1,100 pixels, the old and new outlines overlap by 97.7% or more (median: 99.4%). For 10 of these birds, somebody
had drawn the outline by hand, and the average overlap with it went from 94.9% to 94.8%.

**Memory:** beaker's wasm memory grew to 28 MB for photos of 3 megapixels, 59 MB for 12, 116 MB for 24 and 228 MB for 48, not
counting the models. Wasm memory never shrinks, so a worker that has read one huge photo keeps that much until it is ended.
Cutting out the bird in the photo of 22 megapixels made it grow from 88 to 380 MB. Now it grows to 105 MB, because only the
part of the photo around the bird is copied.

## Threads

Wasm threads need a page that is *cross-origin isolated*. GitHub Pages can't send the two headers for that, but a service worker
of ten lines can add them (`isolate-sw.js`):

| Host | One run of the detector in Chromium, Firefox, WebKit |
|---|---|
| sends no headers | 2.1, 2.0, 2.1 s; everything works, on one thread |
| sends no headers, with the service worker | 0.57, 0.58, 0.57 s on 4 threads |
| sends the headers | 0.57, 0.60, 0.82 s on 4 threads |

Each time is the fastest of six runs. We saw no reason for the last value; other runs of the same test took 0.70 s.

- The service worker is ready after 0.05 to 0.1 s, but on the first visit the page then has to reload itself once.

**Beaker itself is built without threads.** With 4 threads, only the sharpness of a whole photo got faster (from 12 to 9 ms in
Chromium, from 14 to 7 ms in WebKit), and decoding did not. Threads would also need a nightly compiler, and a second build
for pages that are not isolated. To use more cores, read several photos in several web workers.

**WebKit sometimes crashed with more than one thread** (December 30), almost always in the first run of a model. We ran the
detector in Playwright's WebKit 27.2 on GitHub's machines, 60 times each in a new browser (`crashes.mjs` repeats
this with a newer version). Safari itself was not tested:

| Threads | Crashes on macOS | One run | Crashes on Linux | One run |
|---|---|---|---|---|
| 1 | 0 | 0.90 s | 0 | 0.76 s |
| 2, until version 0.7 | 4 | 0.51 s | 0 | 0.40 s |
| 4 | 26 | 0.76 s | 9 | 0.31 s |

That was with ONNX Runtime. Our own engine was no better on Linux: with 1, 2 and 4 threads, the detector crashed in 0, 0 and
8 of 60 browsers, and the species model with 1 and 4 threads in 0 and 5. We have not tried it on macOS.

**A second detector** (December 31), which takes every other photo as soon as the first bird has its name, needs 25 seconds
instead of 31 in WebKit for the 25 examples on 3 cores, and 19 instead of 20 in Chromium. The largest process of the browser needs
70 to 90 MB more.

## ONNX Runtime Web

With WebGPU, all models were fast enough for an app: 32 ms for the detector, 15 ms per bird for the species, and 40 ms per cutout
on an NVIDIA RTX A4000. Without it, the detector took 0.6 to 0.9 s with 4 threads, the species model 0.3 s, and the others 0.1 s.

### On the CPU

Milliseconds for one run, without the first one, in Playwright's builds of Chromium 161, Firefox 162 and WebKit 27.2 on an
AMD EPYC 9575F, with onnxruntime-web 1.31.1:

| Model | Chromium, 4 threads | Firefox | WebKit | Chromium, 1 thread | Firefox | WebKit | Native, 4 threads | Native, 1 thread |
|---|---|---|---|---|---|---|---|---|
| Detector | 605–890 | 608 | 804 | 2144 | 2165 | 2244 | 168–201 | 381–419 |
| Species, per bird | 264–355 | 247 | 253 | 867 | 889 | 891 | 73–77 | 160–170 |
| Cutout, per bird | 104 | 99 | 140 | 265 | 199 | 254 | 90 | 179 |
| Quality | 69 | 36 | 44 | 60 | 59 | 62 | 24 | 24 |

- The cutout model was measured later, with 20 runs, on a processor of the same type that others were using, too. WebKit
  already had only two threads then.
- Each other number is the median of 5 to 10 runs in a new browser. Ranges are the medians of 2 to 5 browsers. With 4 threads,
  the same configuration varied by up to 45% on this virtual machine, so differences between the browsers with 4 threads mean
  little.
- On one thread, wasm takes 4 to 5 times as long as native code for the detector and the species model, mainly because its SIMD
  vectors have 128 bits and this CPU's have 512.
- Opening a session takes 0.3 to 1 s. The first run takes about as long as the later ones, except for the quality model.
- The answers are the same as in native ONNX Runtime on 10 photos in all three browsers, with 1 and 4 threads. The largest
  difference is 0.0002 in a confidence. The page's preprocessing also matches the program: the boxes differ by at most half a
  pixel in photos of 2048 pixels, and all species are the same.

**Memory.** This is the size of the wasm memory, which never shrinks, and of the largest browser process:

| Model | wasm memory | Process |
|---|---|---|
| Detector | 444 MB | 0.6 to 0.8 GB |
| Species, version 1 | 355 MB | 0.5 to 0.75 GB |
| Cutout | 87 MB | 0.4 to 0.6 GB |
| Quality | 45 MB | 0.3 to 0.4 GB |

The files for browsers need about the same. The process of an empty page already has 0.1 to 0.25 GB. Phones close pages that use
too much memory. We had no phone to find out where that limit is. In WebKit, a whole visit as on a phone, from adding ten photos
to a saved collage and saved cutouts, needed at most 1.2 GB in one process. That is while the birds are named, and not
for the cutouts.

**An iPhone had no memory left after 19 photos** (December 30) when each model still had a worker and 4 GB of addresses of its
own. The last model to start, which cuts out birds, failed with `RangeError: Out of memory`, because Safari returns the addresses
late or never after a worker has ended ([WebKit bug 250569](https://bugs.webkit.org/show_bug.cgi?id=250569)).

**Compiling ONNX Runtime** takes 3 s of one core on our server, and each model used to do it again.

### On the GPU

Changing the model files brought factors of 2 to 20 on the GPU.

Measured on a rented NVIDIA RTX A4000 in Chromium. Milliseconds for one photo or bird, including the transfers to and from
the GPU, as the median over three browsers:

| | Detector | Species | Quality |
|---|---|---|---|
| Released file | 56 | 46 | does not open |
| `gpu-f32` | 51 | 25 | 12.6 |
| **`gpu-f32` with graph capture** | **32** | **15.4** | **6.2** |
| `gpu-f16` with graph capture | 28 | 15.6 | 6.3 |
| Native, CUDA, `gpu-f32` | 16.3 | 8.0 | 1.5 |
| wasm, 4 threads, on the same machine | 1503 | 727 | 172 |
| First visit: open the session and run it once (`gpu-f32`, capture) | 5082 | 2990 | 1259 |

The cutout model was made later. Its released file takes 40 ms with graph capture on another machine with the same card, and
114 ms on wasm with 4 threads. Opening it and running it once takes 2 s.

These times say little about other GPUs. The following does not depend on the GPU:

- **Why the graphs had to be rewritten.** ONNX Runtime Web runs an operator on the CPU if its WebGPU backend does not support it,
  and copies the data back and forth. This happened to MaxRoiPool in PaQ-2-PiQ and to Tile on 64-bit integers in version 2 of the
  detector, and it happens to 125 small operators that compute shapes in the species model. GridSample is only supported in opsets
  16 to 19. Our cutout model only has operators that run on the GPU, so it needs no other file.
- **Weights must be unpacked in 32 bits.** With 16 bits, the answers of the detector are wrong
  ([test](models/README.md#does-the-check-of-a-gpu-notice-errors)).
- **Large integers need two bytes.** There is no shader that converts 16-bit integers to 32-bit ones. So weights that need more
  than 8 bits are stored as two separate 8-bit integers.
- **8-bit weights are no problem, but do not help the GPU.** ONNX Runtime unpacks them to 32-bit floats when it opens the file.
  They only make the download smaller.
- **Graph capture** (`enableGraphCapture: true`) records the GPU commands of the first run and replays them. It requires that all
  operators run on the GPU, fixed input sizes, and input and output buffers that the page creates. Without it, ONNX Runtime
  prepares hundreds of commands again for every photo, which took 6 to 140 ms on this machine.
- **The detector needs 0.5 GB of GPU memory**, and the other three models 0.25 GB or less (as reported by `nvidia-smi`, including
  0.1 GB for the browser).
- **The first run compiles the shaders.** Together with starting the runtime, a first visitor waits about 6 s for the first
  detection after the download, and 3 to 4 s on later visits. Open the sessions while the user chooses photos.

Some combinations returned **wrong answers without an error**, which is why beaker [checks each
GPU](../../docs/development/web.md#on-the-gpu) with two photos:

- With graph capture, a graph that ends in a Reshape returns the answer of the first photo for all later ones.
  Check the last steps of each new model.
- Graph capture with `preferredLayout: 'NCHW'` gave wrong quality scores. Use the default.
- The older JSEP build (`ort.all.min.mjs`) gave wrong answers with 16-bit graphs. Use `ort.webgpu.min.mjs` or
  `ort.jspi.min.mjs`.

With graph capture, 9 of 56 sessions failed in the second run, because ONNX Runtime Web 1.31.1 releases the page's buffers
too early. With a workaround in `session_web.js` (`hold` on the benchmark page), 48 of 48 sessions worked. It uses internals of this
version, so check it again after each update of ONNX Runtime.

**Computing in 16 bits** saves 12% of the time for the detector on an RTX A4000, but the
browser must support `shader-f16`, and we have only compared its answers on 10 photos. Evaluate it with beaker's own test sets
before you ship it.

### Fewer bits

Brotli saves 11 to 15% on 8-bit weights. Fewer bits per weight save more, at a cost. We
compared the answers on 100 photos with those of the 32-bit models. The cutout model in this table is BiRefNet_lite, which
browsers do not use any more:

| Weights | Detector: MB, Brotli | Lost boxes, of 481 | Species: MB, Brotli | Different best species, of 100 | Cutout: MB, Brotli | Median IoU of the masks; masks under 0.9 |
|---|---|---|---|---|---|---|
| 16-bit | 51.4 | 0 | 48.9 | 0 | 74.8 | 1.0000; 0 |
| **8-bit, as released** | **27.8** | **0** | **26.3** | **0** | **40.4** | **0.9993; 0** |
| 6-bit | 20.2 | 6 | 19.1 | 0 | 29.2 | 0.9964; 1 |
| 5-bit | 16.3 | 20 | 15.3 | 1 | 23.5 | 0.9926; 2 |
| 4-bit in blocks of 32, the rest in 8 bits | 16.5 | 42 | 17.8 | 1 | 29.6 | 0.9954; 3 |
| 4-bit | 12.2 | 92 | 11.4 | 4 | 17.3 | 0.9763; 14 |

A lost box is one above beaker's thresholds that has no counterpart in the other answer. In the 6-bit detector, 5 of the 6
lost boxes had a confidence close to the threshold. All of this is simple rounding with one scale per row or column, without
retraining.

So we stayed with 8 bits for these models. Version 3 of the detector also has 8 bits, except for the weights that affect the
results least. They have about 5 bits, and operators of ONNX unpack them. [Smaller files](../../models/smaller-files/README.md)
has the later experiments.

### A faster cutout

**This was solved by [our own cutout model](../../models/cutout/training/README.md)**, which beaker has used since 28 December 2026: a
download of 2.6 MB that needs 87 MB of memory, takes about 0.1 s per bird with 4 threads and 0.2 to 0.3 s with one, and fails
less often than BiRefNet_lite. The rest of this section is the comparison that led to it.

For browsers without WebGPU, and for phones, BiRefNet was too slow and too large. We gave other models the same 100 crops, and
compared their masks with BiRefNet's. Times are for a whole cutout on wasm in Chromium. We ran the models in 32 bits
(BiRefNet 512 in 16):

| Model | License | Weights in 8 bits, about | 4 threads | 1 thread | wasm memory | IoU with BiRefNet: median, worst tenth below | Masks under 0.9 / 0.5 |
|---|---|---|---|---|---|---|---|
| BiRefNet_lite, 768 (used then) | MIT | 46 MB | 3.1 s | 10.5 s | 1.6 GB | 1 | |
| BiRefNet_lite, 512 | MIT | 48 MB | 1.8 s | 5.5 s | 2.2 GB | 0.978, 0.942 | 8 / 1 |
| SAM 2.1 tiny | Apache 2.0 | 39 MB | 3.3 s | 8.4 s | 1.0 GB | 0.962, 0.832 | 15 / 4 |
| EdgeTAM | Apache 2.0 | 10 MB | 0.4 s | 1.3 s | 0.2 GB | 0.956, 0.756 | 27 / 5 |
| RF-DETR Seg Medium, 432 | Apache 2.0 | 33 MB | 0.9 s | 2.5 s | 0.35 GB | 0.943, 0.834 | 21 / 3 |
| RF-DETR Seg Small, 384 | Apache 2.0 | 31 MB | 0.5 s | 1.9 s | 0.33 GB | 0.943, 0.831 | 20 / 3 |
| RF-DETR Seg Nano, 312 | Apache 2.0 | 31 MB | 0.4 s | 1.3 s | 0.33 GB | 0.935, 0.824 | 25 / 3 |
| SlimSAM 77 | Apache 2.0 | 10 MB | 1.5 s | 4.9 s | 1.8 GB | 0.946, 0.739 | 29 / 4 |
| U²-Net small | Apache 2.0 | 1.2 MB | 0.3 s | 1.1 s | 0.2 GB | 0.942, 0.676 | 35 / 7 |

BiRefNet was only the model we used, not the truth. On the birds with the largest disagreement, **RF-DETR Seg is often better
than BiRefNet**: it finds the whole body of a blurred or partly hidden bird, where BiRefNet returns a part of it. Its edges
are coarser, though, and leave a pale rim around feathers against the sky. The SAM family sometimes returns the background
instead of the bird, when the box is nearly the whole crop. U²-Net does not know what a bird is and picks whatever stands
out.

The best candidate of these was **a mask head on our own detector**. Version 2 of the detector was an RF-DETR too, and RF-DETR Seg
is the same network with a small head on the same features. In RF-DETR Seg, the masks take 17 to 24% of the time, natively on one
thread. So one network could find the birds and cut them out, without a second download. This needs training on masks of birds,
for which BiRefNet's masks that pass a check could serve, and it should run on a crop of the bird: on the whole photo, the median
IoU fell from 0.94 to 0.89, because the mask has too few pixels per bird. We trained a small network of its own instead.

### Writing our own kernels

ONNX Runtime executes a graph of 500 to 2,700 operators one after another. A hand-written engine for one model can merge
them, as [the Metal engine](../speed/RESULTS.md#the-detectors-own-engine-on-an-m5) for version 2 of the detector did
in beaker 0.7. Would the same help in a browser?

**On the CPU, faster arithmetic matters and merging operators does not.** The cutout model needs 189 billion multiply-adds,
the detector 39, the species model 16 and the quality model 2. One thread, in billions of multiply-adds per second:

| | Chromium | Firefox | WebKit |
|---|---|---|---|
| ONNX Runtime Web, detector | 18.3 | 18.1 | 17.5 |
| ONNX Runtime Web, cutout | 18.1 | 17.7 | 18.0 |
| Our own matrix product, 32 bits | 18.6 | 18.4 | 18.6 |
| The same with relaxed SIMD (fused multiply-add) | 17.3 | 16.8 | 18.7 |
| Our own product of 8-bit integers with relaxed SIMD | 111 | 63 | 57 |

This was measured on an AMD EPYC 9575F, and we first concluded from it that 32-bit arithmetic has nothing to gain. That is wrong
for other processors and for the operators between the products, as [our own engine](#our-own-engine) shows. Arithmetic in 8 bits
needs no code of ours: ONNX Runtime has the operators, and `nbits.py` writes such models ("dynamic quantization").

These are the times in milliseconds on another machine, an AMD EPYC 4565P, with the released ONNX Runtime Web and with a version
that we built with relaxed SIMD, but with ONNX Runtime's own inner loop. Two numbers are two browsers, started at different times:

| | Threads | 8-bit weights, as released | Dynamic quantization | Dynamic quantization, our build |
|---|---|---|---|---|
| Detector, Chromium | 1 | 1848, 1911 | 1132, 1148 | 832, 820 |
| | 4 | 552, 607 | 305, 335 | 241, 235 |
| Detector, Firefox | 1 | 1829 | 1052 | 1046 |
| | 4 | 555 | 356 | 351 |
| Detector, WebKit | 1 | 1813, 2637 | 1056, 1448 | 1022, 1086 |
| | 4 | 490, 509 | 308, 307 | 298, 286 |
| Species, Chromium | 1 | 745, 761 | 425, 409 | 291, 301 |
| | 4 | 217, 224 | 137, 158 | 94, 98 |
| Species, Firefox | 1 | 701 | 395 | 421 |
| | 4 | 226 | 138 | 139 |
| Species, WebKit | 1 | 714, 944 | 408, 550 | 382, 427 |
| | 4 | 205, 196 | 130, 117 | 115, 114 |
| Cutout, Chromium | 4 | 2673, 2484 | 2083, 2070 | 1869, 1813 |
| Cutout, WebKit | 4 | 2374, 2372 | 1936, 1978 | 2055, 1906 |

- **Dynamic quantization saves about 40% of the time for the detector and the species model** in all three browsers, and 17
  to 22% for the cutout. The wasm memory shrinks from 444 to 196 MB for the detector and from 355 to 83 MB for the species
  model. The files have the same size as the released ones.
- **The native program would gain as well** on a CPU: the detector took 86 instead of 168 to 201 ms with 4 threads on the
  EPYC 9575F, and the species model 39 instead of 73 to 77.
- **It changes some answers**: compared with the 32-bit models, the detector lost 6 of 481 boxes and found 2 new ones, and 4
  of 100 birds got a different best species. So these files have to be evaluated on beaker's own test sets first.
- **ARM processors gain less.** On GitHub's ARM server (Neoverse N2), 32-bit arithmetic with fused instructions was faster than
  8 bits in the same run: the detector took 726 instead of 812 ms, and the species model 381 instead of 582. We have not measured
  a phone. Because of this and the changed answers, beaker does not use dynamic quantization.
- **That build saves about another quarter in Chromium, 10% for the cutout, and next to nothing in Firefox and WebKit.** On 5
  photos, its answers were the same.

**On the GPU, a factor of up to 2 is possible for the matrix products.** With graph capture, 28 of the detector's 31 ms on an
RTX 2000 Ada are spent in shaders, 70% of that in matrix products, and Transpose, Softmax and LayerNorm are 14% together. So
merging operators, which is what our Metal engine did with everything between two products, would save at most a few
milliseconds. On the RTX A4000, CUDA runs the same graph in half the time (16.3 instead of 32 ms), so a card has room for
faster products.

The Metal engine took 1.8 ms for one photo on an M5 Max, against 5.7 ms with Core ML. But it relied on the matrix hardware
of the M5, which WebGPU cannot use. It took about 130 experiments and 2,600 lines for one version of one model. We removed it
when the model changed.

**Rust frameworks** would let us drop the JavaScript runtime:

- **[tract](https://github.com/sonos/tract)** (0.23.12) has no WebGPU backend, and we only ran it on one thread, but there it
  is about as fast as ONNX Runtime Web, with the same answers. On the EPYC 4565P, the detector took 2.0 s in Chromium, 2.1 s
  in WebKit and 2.3 s in Firefox, and the species model 0.7 to 0.8 s. The quality model took 83 to 89 ms instead of 53 to 67.
  The rewritten cutout model opened, but it had not finished 6 runs after 5 minutes. The files with dynamic quantization do
  not help: the species model does not open, and the detector is slower. With tract, beaker would be one wasm file and need
  no JavaScript runtime. The engine alone is 19.1 MB, or 2.2 MB with Brotli. This is an option for a small page that only
  finds and names birds. `ort-tract`, [mentioned above](#other-ways-to-run-the-models), uses the same engine.
- **[burn](https://github.com/tracel-ai/burn)** has a WebGPU backend and lists all our operators except MaxRoiPool, which the
  rewritten quality model no longer needs. It is actively developed. We have not tried it.
- **[candle](https://github.com/huggingface/candle)** has no WebGPU backend, and
  **[wonnx](https://github.com/webonnx/wonnx)** was archived in 2024.

At the time, we recommended this order. Beaker follows the first and the third. Instead of the fourth, we trained [a small network
of our own](../../models/cutout/training/README.md):

1. Ship `gpu-f32` with graph capture and the check against stored answers, and wasm as the fallback.
2. Run the benchmark page on real devices: a Mac, an iPhone, an Android phone and a laptop with an integrated GPU.
3. Do not use dynamic quantization: ARM processors gain more from our own engine, and it keeps the answers.
4. Train a mask head on the detector. This gives phones and CPUs a cutout, which faster kernels cannot do.
5. Only if the detector is too slow on real devices, try hand-written shaders for matrix products, as a patch to ONNX Runtime
   and not as an engine of our own. A patch helps all models, and does not have to be rewritten for a new version of a model.

### Other ways to run the models

- **The backend `ort-web` of the crate `ort`** would keep more of `session.rs`. It opened and ran the detector in all three
  browsers, but only on the page itself: in a web worker it fails with "window is not defined". It cannot read the metadata of a
  model, which beaker needs. Running a model is `async` there as well. By default it loads ONNX Runtime from cdn.pyke.io, and its
  source sends a usage event to pyke.io from any page that is not local. Our own binding has none of these problems.
- **The backend `ort-tract`** uses tract, a runtime in Rust, in place of ONNX Runtime. We did not try it here.
- **JavaScript Promise Integration** lets ordinary Rust functions wait for a promise, so `ask.rs` and all the `_async` functions
  could go. An experiment with 4 photos gave the same results in Chromium 161, Firefox 162 and WebKit 27.2. But it needs Chrome
  137, Firefox 153 and a very recent Safari, and wasm-bindgen calls its support experimental. It is worth another look in a year.

### Not measured

- Any real Mac, phone or integrated GPU, and Safari itself: WebKit here is Playwright's build for Linux.
- Several models on the GPU at once, and the effect on the battery.
- Times on a quiet physical machine. Our virtual machines had their cores to themselves, but other customers were using the
  same host.
- The accuracy of the 16-bit and dynamically quantized models on beaker's own test sets.

## Our own engine

[beaker-engine](../../beaker-engine/README.md) replaced ONNX Runtime Web on the CPU after version 0.8. The answers are the same,
except for rounding.

| | ONNX Runtime Web, our build | Our engine |
|---|---|---|
| Program, with Zstandard | 1.35 MB | 0.03 MB |
| Opening the detector | 170 to 550 ms | 3 to 10 ms |
| Memory of the detector, species, cutout and quality model | 217, 272, 87 and 35 MB | 52, 28, 35 and 5 MB |
| Download of all four models | 19.1 MB, with the gzip of GitHub Pages | 17.2 MB, with Zstandard |

These are milliseconds for one run on GitHub's machines, the best of twelve rounds in which both took turns. Other programs run
there at the same time. ONNX Runtime is our former build, with a faster inner loop than the official one. All times in this
section are for the model files of version 0.8, which have the same layers as the present ones but are 6 MB larger:

| Browser and processor | Threads | Detector | Species | Cutout | Quality |
|---|---|---|---|---|---|
| Chromium, x86 | 1 | 506 → 473 | 249 → 249 | 100 → 82 | 16 → 12 |
| | 4 | 273 → 236 | 153 → 134 | 60 → 43 | 11 → 12 |
| Firefox, x86 | 1 | 584 → 488 | 272 → 258 | 124 → 84 | 22 → 13 |
| | 4 | 286 → 249 | 144 → 135 | 59 → 45 | 22 → 16 |
| WebKit, x86 | 1 | 544 → 481 | 275 → 266 | 115 → 85 | 18 → 12 |
| Chromium, ARM (Neoverse) | 1 | 954 → 844 | 488 → 467 | 205 → 159 | 32 → 22 |
| | 4 | 309 → 265 | 175 → 152 | 66 → 49 | 28 → 23 |
| Firefox, ARM | 1 | 1036 → 847 | 505 → 468 | 225 → 160 | 36 → 22 |
| | 4 | 361 → 289 | 207 → 178 | 115 → 84 | 32 → 25 |
| Chromium, Apple silicon | 1 | 812 → 650 | 384 → 356 | 154 → 107 | 19 → 13 |
| | 3 | 401 → 269 | 212 → 152 | 90 → 55 | 18 → 10 |
| Firefox, Apple silicon | 1 | 755 → 603 | 365 → 297 | 189 → 124 | 30 → 14 |
| | 3 | 513 → 280 | 231 → 175 | 132 → 65 | 26 → 6 |
| WebKit, Apple silicon | 1 | 1089 → 884 | 481 → 481 | 220 → 163 | 28 → 19 |

These are the seconds from choosing six photos until beaker shows something, before and after the change. They are medians of
four visits in Chromium on GitHub's machines, where both versions took turns. In a later visit, the models are already there:

| Visit | First bird | First name | All names |
|---|---|---|---|
| 3 cores, Wi-Fi, first visit | 1.3 → 0.9 | 2.6 → 1.6 | 4.7 → 3.6 |
| later visit | 1.4 → 0.9 | 2.3 → 1.4 | 4.8 → 3.6 |
| 3 cores, 4 times slower, Wi-Fi, first visit | 7.6 → 6.5 | 14 → 10 | 26 → 21 |
| later visit | 7.3 → 5.5 | 12 → 8.2 | 25 → 22 |
| 3 cores, 4 times slower, 4G, first visit | 9.9 → 6.3 | 22 → 19 | 29 → 25 |
| later visit | 6.7 → 5.4 | 12 → 7.8 | 25 → 20 |
| 2 cores, 4 times slower, Wi-Fi, first visit | 12 → 9.5 | 29 → 17 | 44 → 37 |
| later visit | 12 → 8.2 | 26 → 13 | 43 → 35 |

- **Several models can run at the same time without slowing each other down.** With two threads for each of three models on 3
  cores, ONNX Runtime was 28 to 44% slower than with one, because threads that wait keep a core busy. Ours soon sleep. A visit
  therefore needs 12 s of processor time instead of 18 s on 3 cores: 9 s for the models, 1 s for preparing the photos, 1 s for
  drawing, and 1 s for the rest. Fewer threads for the smaller models did not make it faster.
- **Most of the time in a model is spent in matrix products**, which are not much faster than in our build of ONNX Runtime. Most
  of the gain comes from everything else: the functions between the products, and copies.
- **The answers were the same on 85 photos**, the 25 examples and 60 others with free licenses. No bird was found by only one of
  the two, all 110 got the same species, the chances of birds differed by at most 0.0001, and on average 6 pixels in a million of
  the cutouts by one of 255 levels. ONNX Runtime differs from itself by a third to two thirds as much when its optimizations are
  off (`engines/photos.py`).
- **Relaxed SIMD is used where a browser has it**: one instruction multiplies and adds. WebKit 27.2 has it, too, but gains little.
- **What we tried and dropped**: Winograd's method for convolutions of 3 × 3 would save at most 11% of the detector's
  multiplications, and another order of the weights does not make the files smaller.

`engines/compare.mjs` measures the speed.

## Our own build of ONNX Runtime

Our build only contains the operators of beaker's models. A visitor downloads one of two builds, here with Zstandard:

| Build | For | Official | Ours |
|---|---|---|---|
| `jspi` | browsers with JSPI | 3.08 MB | 1.73 MB |
| `asyncify` | other browsers | 4.71 MB | 2.57 MB |

The release also contains two builds for the CPU, which the site used for a short time. Its files were compiled with a faster loop for
matrix products on the CPU, which the script no longer adds, because nothing runs there.

## Hosting and storage

A page can only read files from another origin if the server sends CORS headers. We requested files with `curl` on December
27, 2026:

| Source | CORS | Compression | Notes |
|---|---|---|---|
| GitHub releases | no | no | A page cannot load the released models directly |
| GitHub Pages | yes | gzip | Same origin as the site. At most 1 GB per site and 100 GB of traffic a month |
| Hugging Face | yes | no | Made for model files. A `resolve/COMMIT/` URL never changes |
| jsDelivr | yes | Brotli | A good source for ONNX Runtime Web, which browsers may then cache for a year. It serves npm packages and files in GitHub repositories, not releases |
| raw.githubusercontent.com | yes | not checked | Browsers cache it for only 5 minutes. Not meant for this |

Beaker stores the models in the origin private file system. It can append to a file there, so a download continues where it
stopped, and reading a file takes no more memory than its size. The alternative is the Cache API:

| 120 MB in 12 parts, ms | Chromium | Firefox | WebKit |
|---|---|---|---|
| Write to the Cache API | 643 | 621 | 224 |
| Read from the Cache API | 142 | 92 | 125 |
| Write to the origin private file system | 402 | 125 | failed* |
| Read from it | 106 | 193 | failed* |
| SHA-256 of all parts | 113 | 159 | 63 |
| Unpack 10 MB with gzip | 46 | 20 | 41 |

\* The benchmark page writes from the page itself. Beaker writes in a worker, with `createSyncAccessHandle`, and that works in
WebKit, too.

With the service worker of the benchmark page, all three browsers ran a model on the second visit after we had stopped the
server.

While a deployment of GitHub Pages was running, we opened a preview every 3 seconds, in Chromium and WebKit: both showed the new
version within seconds of the end of the deployment, and no visit failed.

## Sizes

**The library**, December 29. `wasm-opt -Oz` saves only another 1% over `-O3`:

| | wasm | gzip | Brotli |
|---|---|---|---|
| Library with bindings | 3.8 MB | 1.4 MB | 1.0 MB |
| For comparison: egui 0.38 with one text field, one button and the accessibility plugin | 4.0 MB | 1.6 MB | 1.2 MB |

**The models**, January 1. The command-line tool and the website use the same files:

| | File | gzip | Zstandard | Brotli |
|---|---|---|---|---|
| Detector | 13.0 MB | 6.3 MB | 5.8 MB | 5.5 MB |
| Species | 21.1 MB | 10.3 MB | 9.3 MB | 8.7 MB |
| Cutout | 2.8 MB | 1.4 MB | 1.3 MB | 1.2 MB |
| Quality | 2.1 MB | 1.1 MB | 1.0 MB | 0.9 MB |
| Joints (add-on) | 0.8 MB | 0.7 MB | 0.7 MB | 0.7 MB |
| Water and ground (add-on) | 0.3 MB | 0.3 MB | 0.3 MB | 0.3 MB |

For our own engine, `just web-runtime` compresses them with Zstandard to 5.7, 9.2, 1.3 and 1.0 MB, 0.8 MB for the joints, and 0.3
MB for the water and the ground. A first visit therefore downloads 18 MB of models on the CPU, and 20 MB with a GPU. What runs the
models adds 0.03 MB on the CPU, and 1.7 or 2.6 MB with a GPU.

**The GUI**, January 1: the two programs of the website have 3.4 MB together. [Fast on slow
connections](#fast-on-slow-connections) says what made them smaller. What comes later is small: 52 kB for the families and traits
of all species, 0.21 MB for the complete fonts of the GUI, 86 KB for the previews of the backgrounds and 108 KB for those of the
decorations, 48 to 260 KB for each decoration, and 13 to 61 KB for each font of a title.

## Fast on slow connections

`just web-visit` opens the site twice with an empty profile and reports how long each step takes. It imitates a poor connection
(1.6 Mbit/s, 150 ms), 4G (9 Mbit/s, 60 ms) and good Wi-Fi (50 Mbit/s, 10 ms), and processors that are 4 and 6 times slower.

The first round of changes brought the following in Chromium at the size of a phone, before and after:

| Connection, processor | Something is visible | GUI reacts | All example photos | Later visit: GUI reacts | All example photos |
|---|---|---|---|---|---|
| Poor | 1.5 → 0.6 s | 28 → 16 s | 37 → 20 s | 1.6 → 0.8 s | 3.8 → 2.3 s |
| Poor, 4 times slower | 1.6 → 0.7 s | 31 → 18 s | 41 → 23 s | 3.8 → 1.0 s | 8.0 → 2.9 s |
| Poor, 6 times slower | 1.7 → 0.8 s | 30 → 17 s | 40 → 22 s | 2.7 → 2.5 s | 7.7 → 4.6 s |
| 4G | 1.1 → 0.6 s | 6.1 → 3.1 s | 9.1 → 3.9 s | 0.7 → 0.5 s | 1.4 → 0.8 s |
| 4G, 4 times slower | 1.3 → 0.9 s | 7.4 → 4.5 s | 12 → 6.6 s | 1.6 → 1.3 s | 4.3 → 2.3 s |
| 4G, 6 times slower | 1.6 → 0.7 s | 9.0 → 4.9 s | 16 → 6.9 s | 2.6 → 2.3 s | 6.7 → 3.9 s |

These are medians of three runs on a server that was busy with other work, in turn with the old and the new version. The first
visit downloads 3.6 instead of 6.1 MB, the second one 0.1 MB. The page's largest process needs 190 instead of 230 MB on the
second visit. We measured neither real phones nor Safari.

Then we split the program in two. The first visit, before and after, measured in the same way:

| Connection, processor | GUI reacts | First example photo | All example photos |
|---|---|---|---|
| Poor | 15.8 → 10.2 s | 17.7 → 12.3 s | 19.6 → 15.3 s |
| Poor, 4 times slower | 16.6 → 11.1 s | 18.8 → 13.2 s | 21.2 → 16.2 s |
| Poor, 6 times slower | 17.0 → 11.4 s | 19.4 → 13.4 s | 22.5 → 16.5 s |
| 4G | 3.3 → 2.2 s | 3.9 → 2.7 s | 4.7 → 3.4 s |
| 4G, 4 times slower | 4.2 → 3.2 s | 4.8 → 4.2 s | 6.6 → 5.2 s |
| 4G, 6 times slower | 4.6 → 3.6 s | 5.4 → 4.8 s | 8.0 → 5.9 s |
| Wi-Fi | 1.0 → 0.7 s | 1.4 → 1.2 s | 2.3 → 1.6 s |
| Wi-Fi, 4 times slower | 2.4 → 2.1 s | 3.0 → 3.1 s | 4.8 → 4.0 s |
| Wi-Fi, 6 times slower | 3.5 → 2.7 s | 4.2 → 3.8 s | 6.6 → 4.8 s |

A first visit now downloads 4.2 instead of 3.7 MB in all, because some code is in both programs, but the second one is only
downloaded after the first. Later visits take as long as before: on a processor 6 times slower, all example photos appeared
after 7.4 s with one program and after 7.6 s with two, which is within the noise (medians of 90 visits each, measured at the
same time on a busy server). The page's largest process still needs about 250 MB on the second visit.

When the download of the second program started as soon as the first one had ended, and not once it was compiled, the GUI appeared
0.4 to 0.9 s later on Wi-Fi with simulated processors 4 and 6 times slower.

What makes the difference on a poor connection is the size of the page's program, because nothing else can start before it is
there:

| Transferred | Before all changes | One program | Two programs | Smaller fonts and code |
|---|---|---|---|---|
| Page's program | 4.97 MB (gzip) | 2.96 MB (Zstandard) | 1.86 MB | 1.60 MB |
| Workers' program | the same | the same | 1.49 MB, after the page's | 1.49 MB |
| Fonts in the page's program | 0.74 MB | 0.39 MB | 0.29 MB | 0.13 MB |
| List of species in the page's program | 0.07 MB | 0.07 MB | 0.07 MB | loaded after the workers' program |
| Names of functions, for debuggers | 0.25 MB | 0 | 0 | 0 |
| Cutouts on the first page | 0.18 MB | loaded after the program | loaded after the program | loaded after the program |

Brotli would be 8% smaller than Zstandard, but only Firefox and new versions of Safari can unpack it in a script, and a decoder
takes 200 kB. Leaving out the weights and optical sizes of the fonts that beaker doesn't use saved 29 kB. Sorting each type with
the standard library made up 5% of the page's code.

What is left, with what we expect from it:

| Change | Gain | Cost |
|---|---|---|
| Show the last version at once on later visits, and load the new `index.html` meanwhile | one round trip | a new version appears one visit later |
| Remove code from egui's dependencies that beaker never runs: other font formats, and copying images | 110 kB, 0.55 s on a poor connection | the libraries have no option for it, and if an update of egui needs the code after all, the page crashes |
| Compile the crate `beaker-gui` with `opt-level = "z"` | 50 kB, 0.25 s on a poor connection | each frame takes about 4% longer |
| Compile egui's font libraries with `opt-level = "z"`, or everything with less inlining (`-inline-threshold=25`) | 10 kB, or 20 kB | each frame takes 5 to 10% longer |
| Never read a struct from a JSON array, which the code for reading settings and messages allows | 10 kB | about 150 lines that pass calls on to `serde_json` |

## Waiting

`just web-waits` goes through every step of a visit that can take a while. It measures how long each step takes, and the longest
time in which nothing on the screen changes. We ran it on December 30, 2026, in Chromium at the size of a phone, on a simulated
processor 4 times slower than the test machine, with six photos and the models of 0.8:

| Step | Poor connection | 4G | What the screen shows | Longest time without a change |
|---|---|---|---|---|
| First visit, until the GUI starts | 10 s | 2.4 s | "0.8 of 1.9 MB" and a progress bar | 0.7 s |
| Photos on the first page | 2.6 s | 2.0 s | a moving line in each empty tile | 0.8 s |
| Photos in the list of all photos | 2.2 s | 1.1 s | a moving line in each empty tile | 0.5 s |
| Opening an example photo, until it is at full sharpness | 2.0 s | 1.3 s | the photo with fewer pixels | 1.7 s |
| First collage of the examples | 6.9 s | 3.0 s | "7 of 20 cut out" and a progress bar | 0.4 s |
| Later visit | 1.5 s | 1.3 s | "Loading beaker" after 0.3 s | 0.7 s |
| Adding photos, until the first one appears | 0.7 s | 0.7 s | empty tiles | 0.3 s |
| Until the first bird is found | 68 s | 12 s | "Models 7 of 10 MB", then "Loading the models" | 0.5 s |
| Then until the first name | 60 s | 20 s | "Birds in 3 of 6", then "Models 6 of 21 MB" | 0.5 s |
| Then until all photos have names and scores | 8 s | 8 s | "Names in 3 of 6" | 0.5 s |
| First birds in a collage | 1.7 s | 1.7 s | an empty sheet | 0.3 s |
| Then until all six are cut out | 7.3 s | 7.3 s | "3 of 6 cut out" | 0.4 s |
| Switching to another collage | 1.1 s | 1.1 s | the previous collage | 0.5 s |
| Saving six cutouts | 10 s | 10 s | "Saving 3 of 6" and a progress bar | 0.3 s |

These are medians of three visits, using at most 6 cores of a server that did nothing else. Those in [SPEED.md](SPEED.md) were
measured on 3 cores. `just web-waits` now measures the first step until the GUI is on the screen, which moves about a second from
the second step to the first. The last column has the longer time of the two connections. For comparison, we ran a version from
December 29, which still had the detector of beaker 0.7 (31 MB), in the same way on 4G: the first bird took 36 s instead of 12 s,
and the first name another 39 s instead of 20 s. Before the changes that this section describes, the screen stood still for up to
8.9 s.

**Downloading the models ahead has little effect on the page.** Beaker first stores the small versions of all examples, so that
most tiles don't compete with the models for bandwidth. We scrolled through the examples on 4G with the slower processor. The
median tile appeared after 0.14 s, compared with 0.26 s without the download, but the slowest one took 0.8 to 1.0 s instead of 0.7
to 0.8 s. The page drew 26 to 27 frames per second instead of 27 to 28. There were two visits with the download and three without.

Opening the detector ahead of time as well would save about 1 s, or 4 s on the slower processor. But it would use a lot of memory
while the file dialog is open, which is when phones tend to close pages.

## One code base for the GUI

We chose one code base in egui over a second front end in HTML after a trial in December 2026. Everything except files, dialogs
and background work compiled without changes, and in HTML, the filters, the views for culling and the collage maker would have to
be written, tested and kept up to date a second time, in another language. HTML would be better at accessibility, text,
scrolling on phones, and everything else that browsers do by themselves. It is only used for the page around the GUI: the
progress of the download, and a message if WebAssembly or WebGL is missing.

**Accessibility:** the crate
[egui-web-accesskit](https://crates.io/crates/egui-web-accesskit) adds hidden HTML elements for all texts, fields and
buttons. In a small test with egui 0.38, a script could then find the button by its name and press it, in Chromium and
WebKit. The crate is new and has few users, so pin its version. We did not try a real screen reader.
