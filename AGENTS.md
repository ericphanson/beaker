# Working on beaker

[docs/README.md](docs/README.md) lists all documentation by who it is for. Before you change code, read [architecture.md](docs/development/architecture.md), which describes its structure and design principles. Before you write documentation, help texts, messages, reports or comments, read [writing.md](docs/development/writing.md).

## What beaker should be

- **One library, several programs.** The library does the work. The command-line tool, the desktop app and the website use it, and the last two share nearly all of their code.
- **A good Unix tool.** Commands can be combined with each other and with other programs, and both scripts and agents can use them.
- **Fast on old computers and slow networks.** The results must not depend on how fast a computer is, so don't shrink photos or use another model on a slow one. Small numerical differences between a CPU and a GPU are fine.
- **Fun.** Beaker should feel like ordinary software that does surprising things with your bird photos, and not like a way to run models.
- **Defaults, not limits.** Rules about what looks good only apply to what beaker chooses by itself. What somebody chooses or places by hand is always followed, and changing one bird doesn't change the others.

## Setup

You need Rust 1.93 or newer (`rustup update`), `just` and `cargo-nextest`. Both tools are available as prebuilt binaries:

```bash
curl --proto '=https' --tlsv1.2 -sSf https://just.systems/install.sh | bash -s -- --to /usr/local/bin
curl -LsSf https://get.nexte.st/latest/linux | tar zxf - -C ${CARGO_HOME:-~/.cargo}/bin   # latest/mac on macOS
just models   # download the models for the end-to-end tests, about 40 MB
```

`just --list` shows all recipes. The most important ones are:

| Command | Description |
|---|---|
| `just fmt`, `just lint` | Format the code, and run clippy, where every warning is an error |
| `just ci-dev` | Run clippy and the unit tests |
| `just ci` | Run everything that GitHub runs for the library and the command-line tool |
| `just gui-ci` | Run the checks and tests of the GUI |
| `just web` | Build the website and serve it on this computer |
| `just look OLD` | Draw all designs and backgrounds with the same birds, and show which ones look different than at the commit `OLD` |

`beaker-gui/`, `beaker-web/` and `beaker-engine/` are workspaces of their own, so run cargo in those directories to build them. The `fast` profile, which is optimized but links within seconds, only exists in the main workspace:

```bash
cargo run --profile fast --bin beaker -- boxes example.jpg
```

## Directories

| Path | Contents |
|---|---|
| `beaker/` | The library |
| `beaker-collage/`, `beaker-animation/` | Arranging, drawing and moving cutouts of birds, without any models |
| `beaker-world/` | A simulation of birds that react to food and taps, without any drawing |
| `beaker-cli/` | The command-line tool, with one file per command in `src/commands/` |
| `beaker-gui/` | The GUI for the desktop and the website |
| `beaker-engine/`, `beaker-web/` | Running the models in browsers |
| `models/` | Everything about the models, with a directory for each: `training/` has the code, logs and training curves, and `evaluation/` has the plans, labels and results. `models/README.md` summarizes what the models can do |
| `docs/` | `guide/` for people who use beaker, and `development/` for those who change it |
| `evaluation/` | Evaluation of the hand-written rules that are not about one model, measurements of speed, and experiments |
| `scripts/`, `tools/` | Scripts that make the files we ship, and scripts for GPUs, datasets and releases of models |
| `archive/` | Code of the models that beaker no longer uses, and old experiments |

## Workflow

1. Make a small change, and run the tests that are new or cover it until they pass:
   `cargo nextest run --cargo-profile fast -p beaker species` runs the tests of `beaker/` with "species" in their name.
2. Run `just fmt` and `just lint`, commit, and push. Always push, so that no work exists on one computer only.
3. Open a pull request early, and merge it when its checks on Linux have passed. If you were told to use a merge queue instead, add the branch there. Merge `main` into the branch only if there are conflicts, or if both change the same behavior.
4. Check the runs on `main` afterwards, because Macs and Windows are only tested there. To test a branch on them before merging, run `gh workflow run beaker-ci.yml --ref BRANCH`.

**If `main` is broken, repair it before you add anything.** A test that only fails sometimes, or only on slow computers, also counts as broken. Find the cause before you repeat or skip the test: it usually shows that something in the program depends on the order or the speed of events.

## Decisions

- **Measure.** Every claim about speed or quality needs a measurement that others can repeat with a script in the repository. Hand-written rules are evaluated like models: choose them on one set of photos, and report the result on another one that you haven't looked at before.
- **Look for the cause behind a bug.** If similar bugs keep coming back, don't patch the next one. Describe the system, its states and what must always be true, and find a design that guarantees it. The code should get simpler.
- **Start simple.** Only build what is needed now, and prefer one general solution to several special ones. Remove what is no longer used.
- **Break things if it helps.** We don't keep old commands, options, file formats or addresses for compatibility yet.

## Code

- Put code that several programs need into the library, and don't copy it. Where possible, a function that takes a path calls one that takes bytes, because there are no files in a browser.
- Error messages say what failed and what to do about it. No emojis, and colors only through `env_logger` styles, which respect `NO_COLOR`, `--no-color` and pipes.
- Keep each change small, and limit it to one topic.

## Tests

- Unit tests are in the module that they test. They don't use the network or any models.
- The tests in `beaker-cli/tests/cli.rs` run the actual binary with the actual models in a temporary directory. They set environment variables only for that process, because other tests run at the same time.
- Other tests that need a downloaded model are marked with `#[ignore]`. `just test` and `just gui-test` run them anyway.
- The tests in `cli.rs` fail if beaker prints a JSON field that `docs/guide/json.md` doesn't describe, so update that file if you add a field.

New tests:

- Check what is always true: nothing overlaps, what is saved and opened again is the same, a change to one bird changes only that bird. A test that repeats a number, a name or a list of the program is changed together with it and finds nothing.
- Go through the program's own list, such as `Scenery::ALL`, and not through one that is written by hand. Don't make exceptions for single entries.
- Test a function rather than a page, a page with made-up results rather than one with models, and run the actual binary only for what nothing else can tell.
- Never sleep and never read the clock. Pass the time in, and wait for a message and not for a while. A test that fails only sometimes is broken, even if it passes when it is repeated.
- Know which mistake a new test would find. If another test finds it already, leave the new one out.
- Aim at less than 5 seconds for a test, or 20 if it runs models. Fewer cases are better than a slow test.
- If you have to change a test a second time although nothing was broken, rewrite or delete it. A bad test can be deleted without a replacement.
- When a person finds a mistake, ask which test would have found it, and write that one if it is cheap.

## Files that should not be committed

Don't commit output files (`*_cutout.png`, `*_crop-*.jpg`, `*_boxes.jpg`), models, credentials, or photos without a free license. The example images in the root directory are used by the README and the tests, so don't delete them.

## Troubleshooting

- **A model can't be downloaded.** `beaker models` shows which models are missing and where they are stored. If your network blocks `github.com` or `release-assets.githubusercontent.com`, copy the file to that directory, or pass it with `--model-path`.
- **The build fails in `ort-sys`.** It probably couldn't download ONNX Runtime from `cdn.pyke.io`.
- **A commit is rejected.** The pre-commit hooks may have fixed some files. Check the changes with `git diff`, stage them, and commit again.
