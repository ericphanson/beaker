# Beaker's engine

This runs beaker's models on the CPU in a browser, for visitors whose browser has no WebGPU. It takes the place of ONNX Runtime
Web there, and only knows what beaker's models need. [docs/development/web.md](../docs/development/web.md#our-own-engine) has the measurements.

| File | What it does |
|---|---|
| `convert.py` | turns ONNX files into files for the engine, and compares the results with those of ONNX Runtime. An [add-on](../docs/development/web.md#the-files-for-browsers) gets a file without the weights of its base |
| `src/` | the engine, in Rust without a standard library: `product.rs` multiplies matrices, `ops.rs` does everything else, `steps.rs` goes from one to the other, and `lib.rs` opens models and has the threads |
| `engine.js`, `helper.js` | what a web worker needs: `open(module, file, threads)` and `run(inputs)`, for one model in each worker, and `join(base, file)` for an add-on. They neither download the program nor unpack the file |
| `build.sh` | compiles the engine four times: with several threads or one, and with relaxed SIMD or without |
| `test.py`, `test.mjs` | test the converter and the loops on this processor, and the threads in browsers (`just engine-test`) |

`just web-runtime DIR` collects everything for the website in a directory.

**ONNX Runtime still does the rest.** It runs the models on the GPU in browsers (ONNX Runtime Web), and in the command-line tool and
the desktop GUI. `convert.py` also uses it, to check its results. The ONNX files stay the only ones that we release: the files for this
engine are made of them whenever the website is built.

**An operator that the engine does not know cannot break the website.** `convert.py` then stops with the names of the operator and of
its output, so the build of the website fails, and the version before stays online. The same happens with an attribute, such as another
way to resize, if `ACCEPTED` in `convert.py` does not list its value. It also stops if an output differs from that of
ONNX Runtime by more than 0.05% of the largest number.

## How it works

**The converter does whatever does not depend on the photo.** All sizes are known in advance, because the engine gets one bird at a
time, also for the species model, which can take several. So `convert.py` computes
what is constant, merges a product with the bias and the function that follow it, chooses the order of the numbers in the memory,
and gives each array its place. What is left is a list of steps with all sizes and places, which the engine follows. Reshape,
Transpose, Split and Slice take no step at all: they are another view of the same numbers.

**Nearly everything is a matrix product.** Photos have their channels last, so each pixel of the output of a convolution is a row of
a product. The weights stay in 8 bits, and are unpacked just before they are used: a strip of 16 columns and 384 rows, which fits
into the first cache of all processors. Only `Right::unpack` in `product.rs` and `unpack` in `ops.rs` read them.

**The inner loop has two forms**: 2 rows and 16 columns at a time for processors with 16 registers for vectors, and 4 rows for those
with 32 (64-bit ARM). `math::has_many_registers` finds out which one it is, because browsers don't say.

**Threads need no scheduler.** All of them go through the whole list. A step is divided into tiles, and a thread takes one tile after
the other until none is left. A helper that comes late finds nothing to do in the steps that are done, and nobody waits for it. If
a thread waits for another one for ten seconds, it gives up: `run` throws an error, and beaker opens the model again with one
thread.

**A file** is compressed with Zstandard. `beaker/src/session_web.js` unpacks it with [fzstd](https://github.com/101arrowz/fzstd) after the
download, before it stores the file. It has these parts, and `Header` in `lib.rs` describes the first one:

1. the header: 12 words with the sizes of the other parts
2. the steps
3. constants with 32 bits, and those with 16 bits
4. the weights
5. JSON for engine.js: the shapes of the inputs and outputs, and the metadata of the ONNX file

## A new model or a new operator

Run `just web-runtime DIR` with the new model in `beaker-gui/web/models.md5`. Three things can happen:

- **It works.** The script has compared the outputs for `example.jpg` and for made-up numbers. For a larger comparison, give your
  own photos to `evaluation/web/engines/photos.py`.
- **The build fails because the engine does not know an operator, or one of its attributes.** The converter has a method for each
  operator, with the name that ONNX gives it, and lists the accepted attributes in `ACCEPTED`.
  1. If the operator only moves numbers, return another view, as `Transpose` does.
  2. If it can be written with steps that exist, do that, as `BatchNormalization` does. `combine` has the arithmetic with two arrays,
     and `slow_map` the functions of one number.
  3. Otherwise write a new step: a method that calls `self.step(NUMBER, ...)`, an arm in `steps.rs` that reads the same words in the
     same order, and a function in `ops.rs`. Divide the work with `tiles.split` if it takes long.
- **The outputs differ.** Make the end of the graph an earlier node (`onnx.utils.extract_model`) until you have found the first
  one that is wrong.

Then measure it with `evaluation/web/engines/compare.mjs`. A new function of a product (`After`) or a pattern that the converter does
not recognize costs time but no accuracy, so look at the number of steps that the converter prints.
