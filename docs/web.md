# Beaker in a browser

Beaker can run entirely in a browser: a static site downloads the program and the models, and the photos never leave the
computer. There is no such site yet. This document is for the people who will build it. It says what was tried in December
2026, what works, how long it takes, and what is missing.

## The library and the window

**In short**

- The library compiles to WebAssembly and gives the same results as the native build. It is a download of 1 MB.
- The window compiles too, and today's version finds birds and proposes what to keep in Chromium, Firefox and WebKit, at
  desktop and phone size. We recommend one egui code base for the native window and the site, not a second front end in HTML.
- Nearly all of the time is spent in the models. Without a GPU, they need several threads, and a host such as GitHub Pages
  needs a small service worker for that.
- Before there can be a site, decoding has to move to a web worker, and saving, dropping files and accessibility have to be
  added.

### What to build

| Command | Result |
|---|---|
| `bash evaluation/web/setup.sh; . ~/web-tools/env.sh` | installs wasm-bindgen, wasm-opt, Node and the browsers of Playwright on an Ubuntu machine |
| `just web-check` | checks that the bindings and the window compile for browsers |
| `bash evaluation/web/build.sh beaker-web beaker_web OUT` | the library with JavaScript bindings |
| `bash evaluation/web/build.sh beaker-gui beaker-gui OUT` | the window; `just web` builds the complete site with it (see [below](#the-site-on-github-pages)) |

The other scripts in `evaluation/web` made the measurements below, and start with a comment on how to run them. The version
of the crate `wasm-bindgen` in `Cargo.lock` has to be exactly the version of the tool that `setup.sh` installs.

| | wasm | gzip | Brotli |
|---|---|---|---|
| Library with bindings | 3.8 MB | 1.4 MB | 1.0 MB |
| Window, including the library, egui 0.30 | 6.7 MB | 2.7 MB | 2.0 MB |
| For comparison: egui 0.38 with one text field, one button and the accessibility plugin | 4.0 MB | 1.6 MB | 1.2 MB |

`wasm-opt -Oz` saves only another 1% over `-O3`.

### How the library runs a model

The page runs the models, for example with ONNX Runtime Web, because that needs JavaScript in any case. It passes beaker a
function that takes the inputs and returns a promise of the outputs. In Rust, this function is an `Engine` in
`session_web.rs`, which replaces `session.rs` in a browser.

Rust cannot block until a promise is resolved, so everything that runs a model is an `async` function: `find_async`,
`name_async`, `mask_async`, `score_async` and `cut_out_async`. Native programs call the same functions without `_async`,
which are ordinary functions and need no async runtime (`ask.rs`).

These parts of the library do not work in a browser:

| What | Why | Instead |
|---|---|---|
| `models` | no HTTP client and no cache folder | the page downloads the models |
| `photo::find`, `outputs::Outputs`, `sidecar`, and everything else that takes a path | there is no file system; `std::fs` compiles, but every call fails | `photo::decode` and `outputs::encode`, which work on bytes |
| `pipeline::run`, `Watch::wait` | they start threads, which fails | a loop in a web worker |
| `std::time::Instant::now` | it compiles, but panics | the crate `web-time`, which `beaker` already uses |

rayon needs no change: without threads it does the work on the current one.

We tried three alternatives:

- **The backend `ort-web` of the crate `ort`** would keep more of `session.rs`. It opened and ran the detector in all three
  browsers, but only on the page itself: in a web worker it fails with "window is not defined". It cannot read the metadata
  of a model, which beaker needs. Running a model is `async` there as well. By default it loads ONNX Runtime from
  cdn.pyke.io, and its source sends a usage event to pyke.io from any page that is not local. Our own binding takes about 50
  lines and has none of these problems.
- **The backend `ort-tract`** uses tract, a runtime in Rust, in place of ONNX Runtime. We did not try it here.
- **JavaScript Promise Integration** lets ordinary Rust functions wait for a promise, so `ask.rs` and all the `_async`
  functions could go. An experiment with 4 photos gave the same results in Chromium 161, Firefox 162 and WebKit 27.2. But it
  needs Chrome 137, Firefox 153 and a very recent Safari, and wasm-bindgen calls its support experimental. It is worth
  another look in a year.

### Are the results the same?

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

### How long it takes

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
| Cut them out | 3556 | 3810 | 3452 | 98% |
| Arrange 10 birds in a collage of 1500 × 1000 | 446 | 415 | 438 | none |

So beaker's own code is fast enough, and the models are what matters. A GPU makes them much faster: with WebGPU in Chromium
on an NVIDIA RTX A4000, and with rewritten model files, the detector took 32 ms, the species model 15 ms and the cutout model
167 ms per photo. That was a different machine, so the times cannot be compared directly with the table. The first photo
there took about 6 s, because the browser first has to start the runtime, open the model and compile its shaders.

**Memory:** beaker's wasm memory grew to 28 MB for photos of 3 megapixels, 59 MB for 12, 116 MB for 24 and 228 MB for 48, not
counting the models. Wasm memory never shrinks, so a worker that has read one huge photo keeps that much until it is ended.

### Threads and GitHub Pages

Wasm threads need shared memory, which browsers allow only on pages that are *cross-origin isolated*: the server has to send
two headers, and GitHub Pages cannot do that. A service worker of ten lines can add them instead
(`evaluation/web/isolate-sw.js`):

| Host | One run of the detector in Chromium, Firefox, WebKit |
|---|---|
| sends no headers | 2.1, 2.0, 2.1 s; everything works, on one thread |
| sends no headers, with the service worker | 0.57, 0.58, 0.57 s on 4 threads |
| sends the headers | 0.57, 0.60, 0.82 s on 4 threads |

Each time is the fastest of six runs. We saw no reason for the last value; other runs of the same test took 0.70 s.

- The service worker is ready after 0.05 to 0.1 s, but on the first visit the page then has to reload itself once.
- An isolated page can load files from another host only if that host allows it, with CORS or a
  `Cross-Origin-Resource-Policy` header.
- We tested this on a local server, below a path as on GitHub Pages, but not on GitHub Pages itself.

**Build beaker itself without threads.** With 4 threads, only the sharpness of a whole photo got faster (from 12 to 9 ms in
Chromium, from 14 to 7 ms in WebKit), and decoding did not. Threads would also need a nightly compiler, and a second build
for pages that are not isolated. To use more cores, read several photos in several web workers.

### The window

Today's window (egui 0.30) runs in a browser as a trial. You can open photos, look at them, and it finds the birds and
proposes which photos to keep. Of its 3,800 lines, 210 are in files only for browsers (`web.rs`, `work/web.rs`) and 540 in
the one only for native programs (`work/native.rs`); almost everything else is shared.

| | Chromium | Firefox | WebKit |
|---|---|---|---|
| Start, after the download | 0.04 s | 0.09 s | 0.05 s |
| Find the birds in 8 photos, with the detector on one thread | 17 s | 16 s | 17 s |
| Longest time without a new frame meanwhile, desktop size | 100 ms | 67 ms | 142 ms |
| The same at phone size | 150 ms | 68 ms | 332 ms |

These browsers drew without a GPU. The frames were late mainly because photos of 3 megapixels were decoded on the page's own
thread. With 24 megapixels, each photo would stop the page for more than 0.1 s.

**What does not work yet:**

- **Accessibility.** The window is a single canvas, and a screen reader sees only one empty text field. The crate
  [egui-web-accesskit](https://crates.io/crates/egui-web-accesskit) adds hidden HTML elements for all texts, fields and
  buttons. In a small test with egui 0.38, a script could then find the button by its name and press it, in Chromium and
  WebKit. The crate is new and has few users, so pin its version. We did not try a real screen reader.
- **Saving, and naming birds.** Neither is written. The names only need the same few lines as the detector. For saving, only
  Chromium can write into a folder; the other browsers can download single files or a ZIP file.
- **Dropping photos** on the window does nothing in a browser, because the window looks for their paths. The button "Open a
  folder…" opens a dialog, but was not tested further.
- **Browsers without WebGL** show an empty page. The page should say what is wrong.
- **What people expect of a web page**, such as searching or selecting its text, does not work on a canvas.

Text input works: in egui 0.38, typed text, accents and a Japanese character arrived correctly in all three browsers, and
buttons can be reached with Tab and pressed with Enter.

We could not test real phones, on-screen keyboards, Safari itself, or how smoothly a GPU draws the window. Playwright's own
phone emulation is misleading in Chromium: it reports a wrong size for the canvas, and everything appears 2.6 times too
large. With a real scale factor (`--force-device-scale-factor`, see `window.mjs`), the window looks right.

### egui or HTML?

We recommend one code base in egui, with a phone layout, for these reasons:

- It works. Everything except files, dialogs and background work compiled without changes.
- The new window has a library, filters, a view for culling and a live collage maker. In HTML, all of this would have to be
  written, tested and kept up to date a second time, in another language.
- The cost is a download of 2 MB, against more than 100 MB for the three models, and a start of 0.1 s.

HTML would be better at accessibility, text, scrolling on phones, and everything else that browsers do by themselves. Keep it
for the page around the window: the progress of the download, a message when WebGL is missing, and the statement that photos
stay on the computer. If the window turns out to be awkward on real phones, the bindings in `beaker-web` are enough for a
small HTML page for phones, for example one that makes a collage of a few photos.

### What to do next

1. **Keep the window ready for browsers.** Use threads, `std::fs`, `rfd`, `dirs` and `Instant` only in files that are
   compiled for native programs, and do everything slow behind functions that return at once and report later, as
   `beaker-gui/src/work.rs` does. Treat a photo's path as a name: in a browser, a photo has a relative path at most, and
   nothing can be looked up beside it. Run `just web-check` in CI, which finds what no longer compiles. `Instant`, `std::fs`
   and threads compile but fail when they are used, so also open the window in a browser from time to time.
2. **Move the work to a web worker**: decoding, thumbnails, sharpness, models, cutouts. `whole-worker.js` already runs the
   whole pipeline in one, with `beaker-web`. Send records as JSON, and pixels as transferable buffers. Only `work/web.rs`
   should have to change in the window.
3. **Split `session.rs`.** `session_web.rs` contains about 110 lines copied from it, because ONNX Runtime and the preparation
   of images are in the same file. With ONNX Runtime in `engines/onnx.rs`, both versions could share `Model`, `Device` and
   `image_input`.
4. **Write the missing parts**: names, dropped files, saving, the accessibility plugin, a message without WebGL.
5. **Try it on real phones and in Safari** before adding more: text input, scrolling, memory with photos of 24 and 48
   megapixels, and the service worker on GitHub Pages.

## The site on GitHub Pages

`just web` builds the site and serves it at http://localhost:8080/beaker/, in the same way as GitHub Pages: under a path, with
ten minutes of caching, and without the headers for shared memory. You need npm, `rustup target add wasm32-unknown-unknown`,
and the wasm-bindgen version from `beaker-gui/Cargo.lock` (`cargo install wasm-bindgen-cli --version ... --locked`).
`just web-build` only builds, into `target/site`, and `just web-test` checks how the result loads in Chromium, Firefox and
WebKit.

| File in the site | Comes from |
|---|---|
| `index.html`, `sw.js` | `beaker-gui/web` |
| `app-<hash>/` | the window, compiled to wasm |
| `ort-<version>/` | the npm package `onnxruntime-web`, pinned in `beaker-gui/web/package-lock.json` |
| `models.md5` | `beaker-gui/web`; lists the models that the page uses, as `MD5  RELEASE/FILE` |
| `models/<release>/<file>` | the releases of this repository; `scripts/pages.py` downloads them and checks the MD5 |

### How it loads

- **`sw.js` is a service worker that adds the headers for shared memory.** On the first visit the page therefore loads twice.
  If the service worker cannot start, the site still works, but with one thread.
- **A new version appears on the next visit.** `index.html` always comes from the network. All other files are in directories
  with a version in the name, so the service worker can keep them, and never combines files of two versions. When you add a
  file, put it into one of these directories: a file with a fixed name can be ten minutes old.
- **After the first visit the site also works offline**, except for the models. The service worker ignores them, because a
  model is too large to be kept without asking. The page has to keep them itself, by their path. Do not rely on the browser's
  cache: every deployment changes the ETag of all files, so browsers download them again.
- **The content security policy in `index.html` allows no other host.** Photos cannot leave the computer by accident, and
  scripts, fonts and models have to be part of the site.

### Previews and deployment

Two workflows publish the site:

1. **Web** (`web.yml`) builds and tests it, on pushes to `eph/ultra` and `main` and on every pull request that changes the
   library, the window or the site. It has no secrets and no write access. The result is the artifact `site`.
2. **Pages** (`pages.yml`) runs after it, always in the version on `main`. It downloads the newest build of the main site
   (`main` if it has one, otherwise `eph/ultra`) and of each open pull request, adds the models, and publishes everything
   together. Previews are at `https://ericphanson.github.io/beaker/pr/<number>/`, and a comment on the pull request has the
   link and a QR code. When the pull request is closed, its preview is removed.

Pull requests **from forks** are built, but their preview is only published when somebody with write access has read the changes,
added the label `preview`, and started the workflow Pages by hand. This is because all of the site, and every other project
at ericphanson.github.io, has the same origin: a page there can read what the site has stored in the browser, and people
trust its address. Each new commit needs the label again (remove it, then add it back).

If something is missing:

| Problem | Reason |
|---|---|
| No comment on a pull request | It changes nothing that belongs to the site, or Web has not succeeded yet |
| "could not be published" | See the warnings in the log of Pages. For example, a model is not in a release yet, or a build has more than 100 MB or 500 files |
| The preview of a closed pull request is still there | GitHub does not start workflows for a pull request with conflicts. The next deployment removes it; deleting the branch starts one |
| Pages fails with "the build has expired" | Artifacts are kept for 90 days. Run Web on the branch of the main site: `gh workflow run web.yml --ref main` |

`scripts/test_pages.py` tests the assembly with damaged and hostile builds:
`uv run --with segno python -m unittest discover -s scripts`.
