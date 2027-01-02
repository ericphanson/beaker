# How the website works

Beaker runs entirely in the browser: a static site on GitHub Pages delivers the program and the models, and the photos never leave the computer. This page explains how the site is built, how it loads, how it runs the models, and how it is published. [gui.md](gui.md#phones-and-browsers) describes the program itself, which is the same as on the desktop, and its web worker for photos. Two reports have the measurements: [RESULTS.md](../../evaluation/web/RESULTS.md) explains why things are as they are, and [SPEED.md](../../evaluation/web/SPEED.md) has the speed of each version.

## Commands

| Command | What it does |
|---|---|
| `just web-setup` | Installs Rust's targets for browsers, and wasm-bindgen in the version of `beaker-gui/Cargo.lock`. You also need npm, Python and [uv](https://docs.astral.sh/uv/) |
| `just web` | Builds the site and serves it at http://localhost:8080/beaker/ like GitHub Pages: under a path, behind a cache, and without the headers for shared memory |
| `just web-build` | Only builds, into `target/site`. `just web-build web-quick` is faster and makes a larger download, which is enough for looking at a change |
| `just web-check` | Checks that the engine, the library and both programs of the GUI compile for browsers |
| `just web-test` | Tests in Chromium, Firefox and WebKit how the site loads (`test.mjs`), typing on a phone (`keyboard.mjs`) and what the site stores (`storage.mjs`) |
| `just web-test-photos` | Adds photos, and runs the models on them. This downloads the models |
| `just web-compare` | Tests how browsers download and open the models, and compares the results for the example photos with the native program |
| `just engine-test` | Tests the loops and the threads of [beaker-engine](../../beaker-engine/README.md) |
| `just web-waits`, `web-visit`, `web-speed` | Measure how long visitors wait, see [SPEED.md](../../evaluation/web/SPEED.md#how-to-measure) |

GitHub runs the checks and tests, too. `evaluation/web/setup.sh` installs pinned versions of Node, wasm-bindgen and the browsers on an Ubuntu machine.

## What the site consists of

| File | Contents |
|---|---|
| `index.html`, `sw.js` | The page around the GUI, and the service worker. Both are in `beaker-gui/web` |
| `app-<hash>/` | The GUI, compiled to one program for the page (`beaker-gui`) and one for its web workers (`beaker-work`), with their scripts, the fonts of the GUI, and the tables of species |
| `runtime-<hash>/` | What runs the models: [beaker-engine](../../beaker-engine/README.md) with the models converted for it, and ONNX Runtime Web for WebGPU |
| `examples-<hash>/`, `backgrounds-<hash>/`, `fonts-<hash>/` | The example photos with their cutouts, the backgrounds and decorations of collages, and the fonts of their titles |
| `models/<release>/<file>` | The ONNX files for WebGPU. `scripts/pages.py` downloads them from our releases, and checks them against `models.md5` |
| `THIRD-PARTY.txt` | The licenses of everything in the site by others, from `just web-licenses` |

Every directory except for `models` has a hash of its content in its name, so a file never changes. If you add a file to the site, put it into one of them.

## How it loads

### The service worker

`sw.js` makes three things possible:

- **Threads.** They need shared memory, which browsers only allow if the server sends two headers, and GitHub Pages can't do that. The service worker adds them. Therefore the page loads twice on the first visit, but waits only once: before it reloads, it tells the service worker which files it is going to need, so their download has already begun. WebKit sometimes drops this reload: the service worker can answer before the browser has heard from the page that it is loading. So if the page is still there after 2 seconds, it reloads again. If the service worker can't start, the site works with one thread.
- **Smaller downloads.** GitHub Pages only compresses with gzip. `pack.mjs` writes a version in Zstandard next to each program, font and table, and `sw.js` unpacks it with [fzstd](https://github.com/101arrowz/fzstd).
- **Visits without a network.** All files that a visit has used are kept, except for the models, which [beaker stores itself](#download-and-storage).

**New versions.** The service worker always loads `index.html` from GitHub, so a new version appears on the next visit, and the directories with a hash prevent that files of two versions are mixed. A version is used offline only once its page has started and both programs and the tables have arrived. So a download that breaks doesn't damage what worked before. The files of the version before stay as well, because another tab may still run it.

**GitHub's CDN** can answer with an old copy for up to ten minutes. It also remembers "not found" for as long, and its servers switch to a new version one after the other, so a new file can be missing at first and then stay missing. Queries and `Cache-Control` don't help, but the CDN takes `beaker//index.html` for a different file than `beaker/index.html`. `fresh` in `sw.js` and `another` in `session_web.js` use that. Any other code that loads a file which may be new has to do the same.

**The content security policy** in `index.html` allows no other host. So photos can't leave the computer by accident, and scripts, fonts and models have to be a part of the site.

### What is downloaded when

On a slow connection, nothing can start before the program of the page is there, so its size decides how long a visitor waits. Everything else comes after it, or only when it is needed:

| What | When |
|---|---|
| The program of the page | First |
| `families.txt` and `traits.txt`, which the page needs to sort birds and to show what is known about them | While the browser compiles that program. Birds only appear once the tables are there. After five seconds or a failure, the GUI goes on without them, and sorts again later |
| The program of the workers | When the program of the page has been compiled, and after the tables. If it started earlier, the two would compete for the processor. All workers share one compiled copy |
| The example photos | Small versions for the tiles first (`examples/small`), and the whole photo when somebody opens it |
| `species.txt`, with the names of all species, for correcting a name | When somebody opens the page of a photo, or else after the program of the workers |
| Backgrounds, decorations, fonts of titles, and their previews | When a collage uses them, or when they come into sight |
| The complete fonts of the GUI | When a text needs a letter that its Latin fonts don't have, such as a title in Greek |
| The models and what runs them | When somebody opens the dialog for photos, or earlier on a good connection ([gui.md](gui.md#the-web-worker)) |

Until the program of the workers has arrived, the page makes the thumbnails of the examples itself with the browser's own decoder (`tile` in `page.js`), and everything else waits. The GUI shows how much has arrived. If the download fails, it says so, and the page tries again after 1, 2, 4 and up to 30 seconds, or as soon as the browser is online again.

### Keeping the program of the page small

`pack.mjs` prints the compressed size of each file, and the workflow Web shows that of the page's program in its summary. To keep it small:

- **Code that only workers need stays out.** `just web-build` compiles `beaker-gui` twice, with the features `page` and `workers`. The page can decode WebP, the format of the examples, but not JPEG, RAW or TIFF, so it must not call `image::load_from_memory`, which would add all decoders. It also has no threads, no fonts for collages, and no tables of species (feature `tables`).
- **Fonts** only have the weights and optical sizes that beaker uses, and those in the program only have Latin letters ([README](../../beaker-gui/fonts/README.md)).
- **Sort with `beaker::sort`** instead of the standard library, which compiles several kilobytes for each type that is sorted. Use `gather` from the same module for ordered sets and maps, because `collect` sorts them first.
- **The profile `web`** in `beaker-gui/Cargo.toml` optimizes for size, except for the crates that decode and scale photos, work with the outputs of models, or arrange and move birds. There is no `wasm-opt`, because it makes the file smaller, but not the download.

[RESULTS.md](../../evaluation/web/RESULTS.md#fast-on-slow-connections) has what each change brought, and ideas that we haven't used yet, with their costs.

## How a model runs

In a browser, `Model::open` downloads a model by its role, stores it, and chooses how to run it:

```rust
let options = session::Options {
    models: "https://example.org/beaker/models/".into(), // contains <release>/<file>
    runtime: "https://example.org/beaker/runtime/".into(), // the files of `just web-runtime`
    ..Default::default()
};
let detector = Detector::new(Model::open(Role::Detect, &options, &watch).await?)?;
let found = detector.find_async(&photo, detector::Options::default()).await?;
```

`session_web.rs` takes the place of `session.rs`, and `session_web.js` contains its JavaScript, which wasm-bindgen copies into the package. Everything that runs a model is an `async` function with `_async` in its name, because Rust can't block in a browser. Native programs call the same functions without `_async`, and need no async runtime (`ask.rs`).

Each open model has a web worker of its own, so the page never freezes, and dropping the `Model` returns all of its memory. Ending a worker is the only way to do that, because WebAssembly never returns memory.

### Two ways

Beaker runs the models on the GPU with WebGPU and ONNX Runtime Web if there is one, and otherwise on the CPU with [beaker-engine](../../beaker-engine/README.md). `ModelRun` says which one it was. Beaker looks for a GPU before it downloads anything, because the two ways need different files: a visitor without WebGPU downloads nothing of ONNX Runtime.

If one way fails, beaker tries the next one: the CPU instead of the GPU, and then one thread instead of several. If a model fails while it is running, beaker opens it again, repeats the photo, and logs a warning. After the GPU has failed, the browser keeps the files for it, because the next visit tries it again.

### On the GPU

- **Beaker only uses a GPU that gives the right answers.** ONNX Runtime can return wrong ones on a GPU without an error ([examples](../../evaluation/web/RESULTS.md#on-the-gpu)). The metadata of each model contains the released model's outputs for two photos (for the cutout model, they are in `engines/check-masks.png`), and beaker compares them with those on this GPU, with the same tolerance as for its engines on Macs (`agree.rs`). It remembers the result for this model, browser version, GPU and version of ONNX Runtime.
- **Graph capture** records the GPU commands of the first run and replays them, which saves much of the time. It needs inputs of a fixed size, so the species model gets one bird at a time. All operators have to run on the GPU, and the page has to create the buffers. ONNX Runtime Web 1.31.1 releases these too early, so `openOnGpu` counts one more user for each. This relies on internals of that version, and fails with a message if an update changes them.
- **Models share a small GPU.** With 4 GB of memory or less, and on phones that don't tell, only one model is open at a time, and all take turns in one worker, so that ONNX Runtime starts only once. Changing the model takes long, so find the birds in many photos first, and then name them. The worker ends half a minute after the last model was closed. If one model fails on the GPU there, the others don't use it either.
- **ONNX Runtime may use 1 GB** and not 4, because browsers reserve addresses for all of it, and Safari returns them late or never ([WebKit bug 250569](https://bugs.webkit.org/show_bug.cgi?id=250569)). If there is too little memory, beaker tries again three times within 6.5 seconds, the last two times with 512 MB, which is enough for every model. `beaker-gui/web/phone.mjs` tests a visit in a browser that never returns any memory.

### On the CPU

- **Threads:** half of the cores, but at most 4. WebKit gets one thread, because it [sometimes crashed with more](../../evaluation/web/RESULTS.md#threads).
- **Several models run side by side.** An open model needs at most 52 MB, and is opened in 1 to 25 ms. With more than two cores, the GUI even opens a second detector ([gui.md](gui.md#the-web-worker)).
- **Beaker itself has no threads**, because they made hardly anything faster. To use more cores, read several photos in several workers. rayon needs no change for that: without threads, it does the work on the current one.

### Download and storage

- **Models are stored in the origin private file system**, where an interrupted download can go on, on the next visit if necessary. Beaker checks the SHA-256 once, unpacks a compressed file and stores the result in its place. An empty file `NAME.whole` then says that the model is complete. If a model can't be opened, beaker checks it again, and downloads a damaged one once more. If two workers or tabs want the same model, one of them downloads it and the other one waits. The browser's cache would not do, because every deployment of GitHub Pages changes the ETag of all files.
- **A failed download is repeated** for 31 seconds, or for 3 if the browser is offline and nothing has arrived. The same is true for the program that runs the models.
- **Without storage**, such as in a private window of WebKit, a model is only kept in memory, and nothing is downloaded ahead of time. Safari deletes what a site has stored after 7 days of use without a visit to it. The GUI calls `navigator.storage.persist()` when somebody adds photos, but everything must be able to arrive again.
- **Before and ahead:** `session::missing` returns the size of a model that isn't here yet, so that a page can ask first. `session::download` and `session::download_runtime` store a model, or what runs it, without opening it.

## Files of the models

The website uses the same model files as the command-line tool. A first visit downloads about 18 MB for all models on the CPU, or 20 MB and up to 2.6 MB of ONNX Runtime with a GPU ([sizes](../../evaluation/web/RESULTS.md#sizes)). The files store weights with few bits ([how we chose them](../../models/smaller-files/README.md)), and ONNX Runtime unpacks them to 32 bits, because 16 bits gave wrong answers. For the CPU, `just web-runtime` converts them for beaker-engine and compresses them with Zstandard.

**To release a new model:**

1. Run [`tools/finish.py`](../../tools/finish.py) on it. This stores the outputs for the check of the GPU in its metadata, and checks that the answers are still the same.
2. Enter its name, size and checksums into the table in `beaker/src/models.rs`, and its MD5 into `beaker-gui/web/models.md5`. Publish it with `tools/release_model.sh`.
3. Run `just web-runtime DIR`. If it fails, the [README of the engine](../../beaker-engine/README.md#a-new-model-or-a-new-operator) says what to do.
4. Run `just web-compare`, and `evaluation/web/whole.mjs` on a computer with a GPU, because GitHub's machines have none.

### Add-ons

The joints of birds, and the water and the ground in a photo, are found by small additions to the detector, which read its inner maps. The file of an add-on contains only this addition and belongs behind the file of the detector. An ONNX file is a Protocol Buffers message, and readers add the lists of a second message to those of the first, so the two files in a row are a valid model. This way, they need a download of 1 MB instead of two more detectors.

`tools/add_on.py` makes such a file, `Role::base` names the model that it extends, and its metadata contains the MD5 of that model. `session_web.js` joins the files before it opens them. For beaker-engine, `convert.py` converts an add-on without the weights of its base, and `join` in `engine.js` puts them back. In `models.md5`, an add-on comes after its base. If an add-on fails or is damaged, nothing changes for the detector and the other models.

In the GUI, both add-ons are a part of the model that finds birds: one entry with the size of all three files.

### Our own build of ONNX Runtime

With WebGPU, the site uses the official JavaScript from npm with our own build of its WebAssembly, which [only contains the operators of beaker's models](../../evaluation/web/RESULTS.md#our-own-build-of-onnx-runtime). They are listed in `ops.config`, and `gpu_ops.py` removes the others from the WebGPU backend, for which ONNX Runtime has no option. Browsers with JSPI (JavaScript Promise Integration) get a smaller build than others.

To change it, edit [`beaker-gui/web/ort`](../../beaker-gui/web/ort/build.sh) and open a pull request. The workflow `ort-web.yml` then compiles both builds in about 45 minutes. Compare their speed and answers with `evaluation/web/models/builds.mjs`, publish the files as a new release `onnxruntime-web-v<version>-<number>`, and update `files.sha256` and the number of the release in `beaker-gui/justfile`. An update of the npm package needs a new release as well, because the JavaScript and the WebAssembly must have the same version.

## Beaker in a page of your own

`bash evaluation/web/build.sh beaker-web beaker_web OUT` makes a package with JavaScript bindings of the library (`beaker-web/src/page.rs`). Besides the package, your page needs the files of `just web-runtime` and the models. They have to come from the same site, because GitHub's releases don't allow other sites to load them. wasm-bindgen has to have exactly the version of `beaker-web/Cargo.lock`. Threads need a page that is *cross-origin isolated*. If your host can't send the headers for that, use a service worker like `evaluation/web/isolate-sw.js`. Such a page can only load files from other sites that allow it, with CORS or a `Cross-Origin-Resource-Policy` header.

These parts of the library don't work in a browser:

| What | Why | Instead |
|---|---|---|
| `models::locate` | There is no HTTP client and no cache directory | `Model::open` |
| `photo::find`, `outputs::Outputs`, `sidecar`, and everything else that takes a path | There are no files. `std::fs` compiles, but every call fails | `photo::decode` and `outputs::encode`, which work on bytes |
| `pipeline::run` | It starts threads, which fails | A loop in a web worker |
| `std::time::Instant::now` | It compiles, but panics | The crate `web-time` |

## Publishing

Two workflows publish the site:

1. **Web** (`web.yml`) builds and tests it, on pushes to `main` and on every pull request that changes the library, the GUI or the site. It has no secrets and no write access. The result is the artifact `site`.
2. **Pages** (`pages.yml`) runs after it, always in the version on `main`. It takes the newest build of `main` and of each open pull request, adds the models, and publishes everything together. Previews are at `https://ericphanson.github.io/beaker/pr/<number>/`, and a comment on the pull request has the link and a QR code. When the pull request is closed, its preview is removed. After it has published a new commit of `main`, it visits the site with [`live.mjs`](#visiting-the-site).

Pull requests **from forks** are built, but their preview is only published when somebody with write access has read the changes, added the label `preview`, and started the workflow Pages by hand. The reason is that the whole site, and every other project at ericphanson.github.io, has the same origin: a page there can read what the site has stored in the browser, and people trust its address. Each new commit needs the label again (remove it, then add it back).

If something is missing:

| Problem | Reason |
|---|---|
| No comment on a pull request | It changes nothing that belongs to the site, or Web has not succeeded yet |
| "could not be published" | See the warnings in the log of Pages. For example, a model is not in a release yet, or adding the preview would put the whole site over [GitHub’s 1 GB limit](https://docs.github.com/en/pages/getting-started-with-github-pages/github-pages-limits) |
| The preview of a closed pull request is still there | GitHub does not start workflows for a pull request with conflicts. The next deployment removes it, and deleting the branch starts one |
| Pages fails in the job `visit` | The new site is published, but `live.mjs` has found something wrong. Its log has one line for each problem, and the artifact `visit-phone` or `visit-computer` has a screenshot for each |
| Pages fails with "the build has expired" | Artifacts are kept for 90 days. Run Web on `main`: `gh workflow run web.yml --ref main` |

GitHub Pages has a soft limit of 100 GB a month, which is enough for the first visits of about 5,000 people if each downloads 20 MB. If there are more, the models could move to Hugging Face, which allows other sites to load them. The detector and the species model are for non-commercial use, so the model card would have to say so.

`scripts/test_pages.py` tests the assembly with damaged and hostile builds: `uv run --with segno python -m unittest discover -s scripts`.

### Visiting the site

`beaker-gui/web/live.mjs` uses the site like somebody who opens it for the first time, on a phone in WebKit and on a computer in Chromium. It analyzes the 25 examples, opens every page and tab, adds a photo, and saves a collage and a GIF. While the collage loads, it checks at each change that no bird disappears or moves. It takes about two minutes, and you can run it with any address:

```bash
node beaker-gui/web/live.mjs https://ericphanson.github.io/beaker/ --shots shots
```

For a site on your computer, build it with `just web-build` and start `beaker-gui/web/serve.mjs`.

## Limitations

- **Screen readers can't read the GUI.** It is a single canvas with one empty text field for them. We tried a [crate that adds hidden HTML elements](../../evaluation/web/RESULTS.md#one-code-base-for-the-gui), which worked in a small test.
- **Searching and selecting text** doesn't work, because there is no text on a canvas.
- **Real phones and Safari** are only tested now and then by hand. Playwright has no on-screen keyboard, and its emulation of phones is wrong in Chromium: the canvas has a false size, and everything is 2.6 times too large. Use a real scale factor instead (`--force-device-scale-factor`, as in `window.mjs`).
