# Plan: the hand-written detector in beaker

**Historic.** Beaker 0.7 contained this engine. It only supported version 2 of the detector, so we removed it together with that model.

Written on 27 December 2026, before the work, and changed after two reviews and before any measurement.

The engine is the experiment on the branch `eph/metal-detect`, commit 84f5802: Metal shaders and a host in C++ for one model, the
released detector. On an M5 Max it takes 2.2 ms for a photo where Core ML takes 5.8, and under sustained load half of
Core ML's time. On 238 photos that its author had not seen, it is as close to ONNX Runtime as Core ML is.

## Aim

`detect`, and the commands that begin with it, run faster on Macs with an M5. Nothing changes elsewhere. The engine will become
obsolete, by a new detector or by a better Core ML, and must then be easy to delete.

## Shape

**A list of engines in `session.rs`.** It now knows Core ML by name in five places. That becomes a trait with one function, `infer`,
and a list of ways to open a model without ONNX Runtime, the fastest first: Metal, Core ML. `--device auto` tries CUDA, then
the list, then the processor. An entry can say that it is not for this model or this computer, and then the next one is tried in
silence. If it fails, beaker warns, "Not using Metal: ...", and tries the next one.

**No option.** `--device` holds for all models of a run, and Metal knows only one. So there is no `--device metal`: `auto` uses
the engine where it can, and `--device coreml` avoids it. No script will then break when the engine goes. `Device::Metal` is
only the name of what ran, for the log, the window and errors.

**A folder for engines.** Changed on 27 December, after the first version of the code: adding or deleting an engine should not touch
other files. So all engines, Core ML too, are in `beaker/src/engines`, and only its `mod.rs` names them, twice: as a module and in
the list.

```
beaker/src/engines/mod.rs         the list, and what an engine has to offer
beaker/src/engines/check.rs       compares an engine's answers with ONNX Runtime's
beaker/src/engines/metadata.rs    reads what is stored in an ONNX file
beaker/src/engines/coreml.rs      Core ML
beaker/src/engines/metal_detect/  the detector's engine:
    mod.rs         when it can be used, opening, the check
    gpu.rs         compiles the shaders and runs the passes
    network.rs     the passes of the network, their memory, and how the weights lie in it
    weights.rs     reads the constants of the ONNX file
    shaders.metal  the arithmetic, from the experiment
```

To delete the engine: delete the folder and what `git grep metal_detect` finds, which is two lines in `engines/mod.rs` and one in
`Cargo.toml`, and run `just fmt`. `Device::Metal` stays, because it is the name of any engine of beaker's own on a Mac's GPU.

**The check** with the picture of a bird was mixed with Core ML's files. It becomes a small type of its own, which knows nothing of
either engine.

**Rust and not C++.** The host is written again with `objc2-metal`, which beaker has already. The shaders stay. So there is
no C++ in the build, and errors and tests work as everywhere else.

## What is left out of the experiment

| Left out | Why |
|---|---|
| Batches of four photos in step | Beaker's workers ask for one photo each. Instead, several photos are on the GPU at once. In the experiment that took 12% longer than in step (7 to 19%) |
| Prepared weights on disk, 60 MB | On several threads they are made in 20 ms |
| An archive of compiled shaders | macOS keeps compiled shaders itself. To be confirmed |
| First and last passes in command buffers of their own, polling, a kernel that keeps the GPU awake | They shorten the gap between photos, and the GPU now has the next photo already |
| Times, profile, values between passes | For the study; its branch keeps them |

How many photos are on the GPU at once is measured: 1, 2, 3 and 4, and the smallest number within 3% of the best is taken. The larger
tiles that the experiment used for batches give the same bits and are tried too.

## Safety on the GPU

Metal does not track these buffers, so the engine must keep order itself:

- One function commits, waits, looks at the status and copies the answer. Nothing between can fail or panic. Only then does the
  memory go back for the next photo.
- An answer counts only if the command buffer has completed without an error.
- Passes wait for each other where their memory overlaps. The ranges are the same as in the C++ host, field by field.
- Some memory must stay zero although nothing writes it: the borders of the grids, and the last 12 rows after attention. A test
  looks at them after several photos.
- Each prediction has an autorelease pool, because beaker's threads have none.

## When it is used

- macOS 26 or later, and a GPU of the family Apple10, which begins with the M5. Older ones do matrix products without the hardware
  that the shaders are made for.
- The detector with the MD5 that the engine was written for. Others go to ONNX Runtime, as now.
- Its answer for the picture of a bird is right: compared with ONNX Runtime the first time, and with the checksum of that answer each
  later time. The note about it belongs to this macOS, this GPU and this engine, by the MD5 of its sources and shaders.
- Three things are noted for good, and then the engine is not tried again: wrong answers, shaders that do not compile, registers laid out
  in another way. Any other error is not noted, such as that the compiler could not be started.

**In the foreground or the background?** Core ML opens in the background while the first photo is read. Then a failure cannot fall back any
more, because the run has begun. If the engine opens fast enough, it opens before the first photo, and each failure falls back.
Limit: `detect` on one photo takes no longer than before, beyond the 3% that the method cannot tell from nothing. If it does, the
engine opens in the background once a good note exists.

## Checks

1. **Same as the C++ host.** The same passes, field by field, and the same weights, byte for byte. The same answers, bit for bit, for the 238
   unseen photos: alone, from 8 threads, in several orders.
2. **Same as beaker on the processor.** The rule for Core ML in [PLAN.md](PLAN.md), with its data and its limits: `detect` on the 2,925
   development photos, and on 8 versions of each. The engine fails if a score is worse than the processor's by more than 0.2
   percentage points, or if the 95% interval excludes zero on the bad side. The 8 versions decide, and the results also give the original photos.
3. **Same each time.** `detect` on the 2,925 photos three times, two of them at the same time: the same to the last byte. The same with
   `--threads 1`.
4. **Falls back** to Core ML, with Core ML's bytes and no lost photo: with wrong answers, a shader that does not compile, and a wrong layout, with and
   without a good note from before. The next run is silent. A note of another engine does not count.
5. **Many at once.** 18 programs that start together without a note give the same answers.
6. **Others are not touched.** `--device cpu` and `--device coreml` give the same bytes as before, for all commands. CI passes on Linux, macOS and
   Windows.
7. **Long runs.** 10,000 predictions from 8 threads: memory and open files stay level.
8. **Faster.** `tools/bench.py`, before against after, in runs that take turns. The engine is worth its 1,400 lines if 600 small photos, where
   the GPU is the limit, take at least 25% less time, with the interval below 0.8 of the time before. One photo must
   not be slower, as above. Also given, without a limit: 24 and 192 large photos, `cull`, `identify`, the first run, memory.
9. **Easy to delete.** On a branch that is thrown away: delete the folder and what `git grep` finds. `just ci-dev` passes, and
   nothing of the engine is left.

Not possible here: an M5 with fewer cores. The speed is known only for an M5 Max with 40 GPU cores; on others the check protects the
answers, not the speed. GitHub's Macs have no M5. There, only the reading of the file and the layout of the weights are
tested, and the other tests end early with a message. So `just ci` has to run on an M5 before each release.

## Order of work

1. `weights.rs`, `network.rs` and predictions, against the C++ host (check 1). Number of photos at once, and time to open.
2. `session.rs` and `coreml.rs`: trait, list and the shared check, with Core ML alone. Check 6.
3. The engine enters the list. Checks 2 to 9, results, documents.

The branch is `eph/metal`, from `eph/ultra-library`. It is offered to the owner of `eph/ultra` when all checks are done.
