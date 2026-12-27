# Working on beaker

Commands and facts. [`AGENTS.md`](../AGENTS.md) has the standards, and
[`docs/architecture.md`](../docs/architecture.md) says how the code fits together.

## Set up

Rust 1.93 or later (`rustup update`), and two tools as binaries:

```bash
curl --proto '=https' --tlsv1.2 -sSf https://just.systems/install.sh | bash -s -- --to /usr/local/bin
curl -LsSf https://get.nexte.st/latest/linux | tar zxf - -C ${CARGO_HOME:-~/.cargo}/bin   # latest/mac on macOS
just models   # downloads the models, about 120 MB, for the end-to-end tests
```

## Commands

| Command | What it does |
|---|---|
| `just ci-dev` | clippy and the unit tests. **Before every push** |
| `just ci` | formatting, clippy, release build, all tests, the program on the example photos. **Before a pull request** |
| `just test` | all tests |
| `just fmt` | format |
| `just smoke-test` | run the release binary on the example photos |
| `just gui-ci` | the same for `beaker-gui/`, which is a workspace of its own |

To try something: `cargo run --profile fast --bin beaker -- boxes example.jpg`. The `fast`
profile is optimised but links in seconds.

## Where things are

| Path | What |
|---|---|
| `beaker/src/` | the library |
| `beaker-cli/src/` | the program: arguments, progress, and `commands/` with one file per command |
| `beaker-cli/tests/cli.rs` | end-to-end tests: the real program with the real models |
| `beaker-gui/` | desktop app on the same library |
| `detector/`, `identify/` | data, training, evaluation and export of the detector and the species model |
| `tools/` | renting GPUs, storing datasets, benchmarks, shrinking and releasing models |
| `detect_rfdetr/`, `quality_model/`, `cutout_model/`, `pose_model/` | how the other models were made, and experiments |

## Tests

- Unit tests sit in the module they test. They use no network and no model.
- `beaker-cli/tests/cli.rs` runs the program in a temporary folder. Settings from the environment are
  given to that process only.
- A test that needs a downloaded model outside `cli.rs` is `#[ignore]`d; `just test` and
  `just gui-test` run it.

## Do not commit

Results (`*_cutout.png`, `*_crop-*.jpg`, `*_boxes.jpg`), model files, credentials,
or photos that are not free to share. `example*.jpg` and `example-no-bg.png` are used by the README
and the tests: keep them.

## When something fails

- **A model does not download.** `beaker models` shows what is missing and where it goes. In a
  network without access to `github.com` and `objects.githubusercontent.com`, put a copy of the file
  there, or name it with `--model-path`.
- **A commit is refused.** The pre-commit hooks may have fixed files: look at `git diff`, stage, and
  commit again.
