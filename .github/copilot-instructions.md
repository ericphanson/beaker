# Working on beaker

This page has the commands and facts you need to work on the code. See [`AGENTS.md`](../AGENTS.md) for the coding standards, [`docs/architecture.md`](../docs/architecture.md) for the structure of the code, and [`docs/writing.md`](../docs/writing.md) for the style of documentation, help texts and messages.

## Setup

You need Rust 1.93 or newer (`rustup update`), `just` and `cargo-nextest`. Both tools are available as prebuilt binaries:

```bash
curl --proto '=https' --tlsv1.2 -sSf https://just.systems/install.sh | bash -s -- --to /usr/local/bin
curl -LsSf https://get.nexte.st/latest/linux | tar zxf - -C ${CARGO_HOME:-~/.cargo}/bin   # latest/mac on macOS
just models   # download the models for the end-to-end tests, about 100 MB
```

## Commands

| Command | Description |
|---|---|
| `just ci-dev` | Run clippy and the unit tests |
| `just ci` | Check the formatting, run clippy, build the release binary, run all tests, and run the binary on the example photos |
| `just test` | Run all tests |
| `just fmt` | Format the code |
| `just smoke-test` | Run the release binary on the example photos |
| `just gui-ci` | Run the checks and tests for `beaker-gui/`, which is a separate workspace |

You don't need to run all of this before a pull request. Run `just fmt`, `just lint`, and the tests that are new or cover your change, because GitHub Actions runs everything on Linux for each pull request. Macs and Windows are only tested on `main`, so check the runs there after merging.

To try out a change, use the `fast` profile. It is optimized, but links within seconds:

```bash
cargo run --profile fast --bin beaker -- boxes example.jpg
```

## Directories

| Path | Contents |
|---|---|
| `beaker/src/` | The library |
| `beaker-cli/src/` | The command-line tool: arguments, progress display, and one file per command in `commands/` |
| `beaker-cli/tests/cli.rs` | End-to-end tests, which run the actual binary with the actual models |
| `beaker-gui/` | The desktop app, which uses the same library |
| `detector_model/`, `species_model/`, `cutout_model/`, `quality_model/` | Data preparation, training, evaluation and export of the models |
| `evaluation/` | Evaluation of the hand-written rules |
| `tools/` | Scripts to rent GPUs, store datasets, run benchmarks, and quantize and release models |
| `archive/` | Code of the models that beaker no longer uses, and old experiments |

## Tests

- Unit tests are in the module that they test. They don't use the network or any models.
- The tests in `beaker-cli/tests/cli.rs` run the binary in a temporary directory. They only set environment variables for that process.
- Tests outside `cli.rs` that need a downloaded model are marked with `#[ignore]`. `just test` and `just gui-test` run them anyway.
- One test compares the fields listed in `docs/json.md` with the JSON output of all commands, so update that file if you change a field.

## Files that should not be committed

Don't commit output files (`*_cutout.png`, `*_crop-*.jpg`, `*_boxes.jpg`), models, credentials, or photos without a free license. The example images in the root directory (`example*.jpg`, `example_cutout.png` and `example-no-bg.png`) are used by the README and the tests, so don't delete them.

## Troubleshooting

- **A model can't be downloaded.** `beaker models` shows which models are missing and where they are stored. If your network blocks `github.com` or `release-assets.githubusercontent.com`, copy the file to that directory, or pass it with `--model-path`.
- **A commit is rejected.** The pre-commit hooks may have fixed some files. Check the changes with `git diff`, stage them, and commit again.
