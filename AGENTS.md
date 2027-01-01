> Vigorous writing is concise. A sentence should contain no unnecessary words, a paragraph no unnecessary sentences, for the same reason that a drawing should have no unnecessary lines and a machine no unnecessary parts. This requires not that the writer make all his sentences short, or that he avoid all detail and treat his subjects only in outline, but that he make every word tell.

— "Elementary Principles of Composition", _The Elements of Style_

# Agent Development Guide

How we plan, decide and write code in this repository. The setup, all commands and the structure of the directories are in [copilot-instructions.md](.github/copilot-instructions.md), and [docs/retrospectives](docs/retrospectives/README.md) explains why some of these rules are here.

## Focus Areas

- **Rust (`beaker/`, `beaker-cli/`, `beaker-gui/`)**: `beaker/` is the library, `beaker-cli/` the command-line tool, and `beaker-gui/` the desktop app. Check the `beaker-ci.yml` and `beaker-gui-ci.yml` workflows.
- **Python/Training**: Separate top-level environments. New models test against CLI requiring both directories.

## Proposal Planning & Technical Decision Making

When developing proposals, technical plans, or architectural changes, align with these core principles:

### Evidence-Based Development
- **Back all performance claims with real benchmarks** - no made-up numbers
- **Measure before optimizing** - implement timing infrastructure and collect actual data
- **Script reproducible benchmarks** - provide scripts for others to validate claims

### Simplicity and Incrementalism
- **Look for the cause behind a bug** - if similar bugs keep coming back, don't patch the next one. Describe the system, its states and what must always be true, and find a design that guarantees it. The code should get simpler
- **Start simple** - especially when evidence doesn't point to large benefits from complexity
- **Eliminate redundancy** - consolidate similar functions and remove code duplication aggressively
- **Use generic solutions** - prefer reusable implementations over model-specific code
- **Accept breaking changes** - don't prioritize backwards compatibility during development

### Ergonomics Over Performance
- **Prioritize user experience** - when performance gains are modest (< 5%), choose user ergonomics
- **Separate concerns cleanly** - APIs should make sense without requiring codebase-wide context
- **Use configuration-based coordination** - expand existing config mechanisms for cross-API communication

### Parallel Development Planning
- **Structure work into orthogonal issues** - independent, well-scoped GitHub issues for concurrent execution
- **Document dependencies explicitly** - ensure each maintains working test state
- **Phase conservatively** - move complex optimizations to later phases

### Technical Debt Reduction
- **Unify tooling** - consolidate multiple scripts with similar purposes
- **Apply consistent patterns** - use same architectural patterns across similar components
- **Design maintainable interfaces** - APIs that automatically benefit from future enhancements

## API Tool Usage Guidelines

**Always prioritize GitHub API tools over browser automation** when available:

**Use GitHub API tools for:**
- GitHub Actions workflows and logs
- Pull requests, issues, and comments
- Repository contents, commits, and security alerts

**Only use browser tools when:**
- Required information unavailable via GitHub API
- Testing actual user interface functionality
- Working with non-GitHub websites

## Development Workflow

1. Make a small change, and run the tests that are new or cover it until they pass:
   `cargo nextest run --cargo-profile fast -p beaker species` runs the tests of `beaker/` with "species" in their name.
2. Run `just fmt` and `just lint`, commit, and push. Always push, so that no work exists on one computer only.
3. Open a pull request early, and merge it when its checks on Linux have passed. If you were told to use a merge queue instead, add the branch there. Merge `main` into the branch only if there are conflicts, or if both change the same behavior.
4. Check the runs on `main` afterwards, because Macs and Windows are only tested there. To test a branch on them before merging, run `gh workflow run beaker-ci.yml --ref BRANCH`.

**If `main` is broken, repair it before you add anything.** A test that only fails sometimes, or only on slow computers, also counts as broken. Find the cause before you repeat or skip the test: it usually shows that something in the program depends on the order or the speed of events.

## Writing

Read [docs/writing.md](docs/writing.md) before you write documentation, help texts, messages, reports or comments.

## Coding Standards

### DRY (Don't Repeat Yourself)
- Extract common functionality into reusable functions/modules
- Avoid duplicating code across files
- Use configuration files for repeated values
- **Implement functions ergonomically**: When possible, implement path-based functions via byte-based versions (e.g., `calculate_md5(path)` via `calculate_md5_bytes()`)

### YAGNI (You Aren't Gonna Need It)
- Implement only what's currently needed
- Avoid over-engineering solutions
- Keep interfaces simple and focused
- **Inline trivial wrappers**: Replace 1-line wrapper functions with direct calls to avoid unnecessary indirection

### Code Style Standards for Rust code
- **Output**: No emojis. Use color only through `env_logger` styles, which respect `NO_COLOR`, `--no-color` and pipes
- **Consistent formatting**: Use `cargo fmt` for automatic code formatting
- **Clear error messages**: Include context and suggestions in error messages

### Good PR Characteristics
- **Small diff**: Minimize the number of changed lines
- **Simple and targeted**: Address one specific issue per PR
- **Breaking changes are acceptable**: Don't prioritize backwards compatibility at this development stage
- **Preserve example files**: Do not delete `example-no-bg.png`, `example_cutout.png` and the `example*.jpg` files, which the README and the tests use
- **No test artifacts**: Do not commit test output files (crops, cutouts, JSON Lines), temporary files, or build artifacts

### Test Environment Variable Isolation
Environment variable functionality is tested using integration tests with subprocess execution, which avoids race conditions by setting environment variables only on subprocesses rather than modifying the global process environment.

## Troubleshooting

See [copilot-instructions.md](.github/copilot-instructions.md#troubleshooting). If the build fails in `ort-sys`, it probably couldn't download ONNX Runtime from `cdn.pyke.io`.
