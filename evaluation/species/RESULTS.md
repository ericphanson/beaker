# The small species model

`beaker identify` uses a model with two networks: one looks at the bird, and the other one knows which species are common at a place and time of year. We trained
[a smaller image network](../../identify/README.md#small-model) to give the same answers as the present one, because the present one is slow in browsers. Can it replace the present one?

**Yes, with higher confidence thresholds.** The small model is 2.3 times as fast, and browsers download 12.7 MB instead of 26.6 MB. It identifies slightly more birds correctly than the
present model. But it failed one of the five criteria: it gave a wrong species name to more birds of species that it doesn't cover. We then raised its thresholds, as the plan required.
With them, it names about as many of these birds as the present model. This last result is from the same photos as the test, so it isn't an independent confirmation.

The [plan](../PLAN-smaller-models.md#species-model) set the criteria before the test, and the test ran once ([log](OPENED.md)). 95% confidence intervals are in brackets. They come from
resampling photographers. The test photos are by photographers without photos in the training or validation set, except for some of the `unlisted` ones ([see below](#species-that-the-model-doesnt-cover)).

| | Question | Criterion | Result | |
|---|---|---|---|---|
| S1 | Correct species, compared to the present model | at most 1.5 points fewer, no interval below −2.0 | **0.1 to 1.0 points more**, lowest interval −0.1 | passed |
| S2 | The same for species with fewer than 100 observations | at most 1.5 points fewer, no interval below −2.5 | **0.0 and 1.3 points more**, lowest interval −0.6 | passed |
| S3 | Wrong species names at the default setting | at most 0.3 points more | between 0.2 points fewer and **0.1 more** | passed |
| | Birds that get a species name | at most 5 points fewer | **0.9 to 3.7 points more** | passed |
| S4 | Birds of species that the model doesn't cover that get a species name | at most 2 points more | **2.8 points more** [2.3, 3.3] without location, **4.9 more** [4.3, 5.5] with it | **failed** |
| S5 | Download | at most 13 MB | **12.7 MB** instead of 26.6 MB | passed |
| | WebAssembly, 1 and 2 threads | at least twice as fast | **2.3 times** | passed |
| | ONNX Runtime on the CPU, 1 and 4 threads | at least twice as fast | **2.3 times** | passed |
| | WebAssembly memory | at most 80% | **78%** (275 MB instead of 352 MB) | passed |
| | WebGPU | not slower | **5.6 ms** instead of 6.7 ms | passed |

## Accuracy

| Test photos | | Present model | Small model | Difference |
|---|---|---|---|---|
| natural (19,343) | without location | 87.3% | 88.3% | +1.0 [+0.7, +1.3] |
| | with location | 93.6% | 94.1% | +0.5 [+0.3, +0.7] |
| balanced (63,356) | without location | 87.2% | 87.3% | +0.1 [−0.1, +0.3] |
| | with location | 92.7% | 93.2% | +0.5 [+0.4, +0.6] |
| rare species (7,855 of the balanced photos) | without location | 81.7% | 81.7% | 0.0 [−0.6, +0.6] |
| | with location | 86.3% | 87.6% | +1.3 [+0.8, +1.7] |

`natural` is a random sample of what people upload to iNaturalist, and `balanced` has up to 10 photos of every species. The genus and the family are also correct at least as often as
with the present model (0.1 to 0.3 points more).

How can the small network be better than the one that it imitates? It also learned from the labels, and from 646,916 photos that the present network had never seen.
We didn't train the present network with these photos, so we can't tell how much of the difference is due to them.

The first version of the small network would probably have failed S2, because it was 2.0 points worse than the present one on rare species in the validation set. We
[corrected this](../PLAN-smaller-models.md#choice-of-the-files-for-the-test) with the validation photos, before the test.

We left out 36 test photos that show almost the same picture as a training photo. With them, no difference changes by more than 0.01 points.

## Species that the model doesn't cover

The model covers 7,306 species, about two thirds of all birds. The 8,956 `unlisted` photos show other species, so any species name is wrong. This table shows how many of them get one:

| Setting | | Present model | Small model, as tested | Small model, higher thresholds |
|---|---|---|---|---|
| 98% (default) | without location | 9.4% | 12.2% | **9.5%** (+0.1 [−0.4, +0.6]) |
| | with location | 11.1% | 16.1% | **11.7%** (+0.5 [+0.1, +1.0]) |
| 95% | without location | 26.0% | 30.7% | **25.6%** |
| | with location | 43.3% | 51.9% | **42.5%** |
| 90% | without location | 53.7% | 62.0% | **51.4%** |
| | with location | 99.0% | 98.6% | 98.6% |

**The higher thresholds** were chosen with validation photos only. We removed the correct species of each photo from the list of answers, to simulate a species that the model doesn't cover,
and raised the threshold until the small model gave such photos a species name at most as often as the present model
([rule](../PLAN-smaller-models.md#after-the-test-higher-thresholds)). We wrote down the rule and the new thresholds before we applied them to the test photos, and
applied them only once. Still, we only raised them because of this test. A real confirmation would need new photos of such species.

The price is that fewer birds get a species name, but fewer of these names are wrong:

| Default setting | | Gets a species: present | small, higher thresholds | Wrong: present | small, higher thresholds |
|---|---|---|---|---|---|
| natural | without location | 69.6% | 66.1% | 2.0% | 1.5% |
| | with location | 85.2% | 84.0% | 1.7% | 1.5% |
| balanced | without location | 65.8% | 62.6% | 2.1% | 1.6% |
| | with location | 81.6% | 80.9% | 2.0% | 1.7% |

This would also pass S3. Birds of species that the model doesn't cover are rare in practice: 21 of the 19,364 natural photos show one.

7,232 of the 8,956 photos are by people who also have photos of other species in the training set. For the 1,724 photos by other people, the difference at the default setting is
+3.0 points [+1.8, +4.2] without and +6.0 [+4.7, +7.6] with location, and +0.5 [−0.7, +1.7] and +0.6 [−0.6, +1.8] with the higher thresholds.

## Speed

Times are for one bird, without decoding the photo and without the detector. We measured each file three times in turn, on an AMD EPYC 9554 and an RTX 5080, with
ONNX Runtime Web 1.31.1 and ONNX Runtime 1.32.0.

| | Present model | Small model |
|---|---|---|
| WebAssembly in Node.js, 1 / 2 / 4 threads | 1,168 / 633 / 375 ms | **511 / 278 / 166 ms** |
| ONNX Runtime on the CPU, 1 / 4 threads | 299 / 134 ms | **131 / 58 ms** |
| WebGPU in Chromium | 6.7 ms | **5.6 ms** |
| WebGPU without graph capture | 7.2 ms | **6.3 ms** |
| Opening the file, WebAssembly | 0.53 s | **0.44 s** |
| Memory, WebAssembly with 2 threads | 352 MB | **275 MB** |
| Memory of the process, ONNX Runtime | 361 MB | **267 MB** |

With WebGPU, all 7,306 probabilities of 50 photos were the same as with WebAssembly, to 0.00002.

## The present network with coarser weights

This was the alternative without training: the present network, with weights that are rounded so that they compress better. It passes its own test, because it loses at most 1 point,
including the interval. It is as slow as before and downloads 14.9 MB, so it wouldn't meet S5. The small model is more accurate, faster and smaller, so there is no reason to use this file.

| Test photos | without location | with location |
|---|---|---|
| natural | −0.5 [−0.7, −0.2] | −0.4 [−0.5, −0.2] |
| balanced | −0.5 [−0.6, −0.4] | −0.2 [−0.3, −0.2] |
| rare species | −0.5 [−0.9, −0.1] | −0.5 [−0.8, −0.2] |
| unlisted, gets a species name | +0.4 [+0.1, +0.8] | +0.3 [0.0, +0.6] |

## Limitations

- **S4 failed in the only independent test.** The higher thresholds solve the problem on the same photos, but we have no new photos to confirm it.
- **We should have found this earlier.** On the validation photos, the simulation shows the same weakness as the test. We only tried it afterwards.
- **Crops instead of whole photos.** The test ran the files that browsers download on crops made by `pack.py`, and not the program itself. We only tried the
  file in beaker on 18 photos, where it works without changes to the program.
- **Macs.** We didn't try the file with the engines for Core ML and Metal. The plan is to keep the present model there until they support the new one.
- **One machine.** On phones and other processors, the factor may differ from 2.3.
- **The same test photos were used before**, for the [results of the present model](../../identify/README.md#results), but not for choices.
- The limitations of the [present model](../../identify/README.md#limitations) also apply to the small one, for example the errors in the labels.

## Using it in beaker

We recommend the small model with the higher thresholds in browsers and on Linux. This would have to change:

- **Release:** publish `bird-species-model-v2.0.0.onnx` (21,143,326 bytes, MD5 `fdbe2d0936333814cdedc6125c9891fd`) and, for browsers, `bird-species-model-v2.0.0-web.onnx`
  (21,094,815 bytes, MD5 `c4beb904fb8438bf3392ff0547729c72`). They have the same weights as the tested file and only differ in the thresholds.
- **`beaker/src/models.rs`:** the entries for `Role::Identify`. Macs need the old entry until their engines support the new file. The input size is read from the file.
- **`tools/web_models.py`:** the name of the released file and the input size (280). The file for browsers already has the answers for the two check photos in `beaker.check`.
- **`tools/coreml.py`:** the same, once Macs should use the model.
- **Documentation:** the README, `docs/models.md`, `docs/web.md` (sizes and times), and `identify/README.md`.

The list of species is the same, so `families.txt` doesn't change.

## Files

[`results/`](results) has the numbers behind this page, as JSON. `test-small.json` and `test-present-coarser.json` are the test, and `test-small-raised.json` is the small model with the higher thresholds.
`raised-thresholds.json` has the old and new thresholds and their effect on the validation photos. To run the comparison again:

```sh
cd identify
python compare.py run bird-species-model-v1.0.0-web.onnx --data DATA --split test --out present.parquet
python compare.py run bird-species-model-v2.0.0-web.onnx --data DATA --split test --out small.parquet
python compare.py report --present present.parquet --new small.parquet --known train-photos.parquet \
    --left-out ../evaluation/species/left-out.csv
```
