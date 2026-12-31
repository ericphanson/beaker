> Vigorous writing is concise. A sentence should contain no unnecessary words, a paragraph no unnecessary sentences, for the same reason that a drawing should have no unnecessary lines and a machine no unnecessary parts. This requires not that the writer make all his sentences short, or that he avoid all detail and treat his subjects only in outline, but that he make every word tell.

— "Elementary Principles of Composition", _The Elements of Style_

# Agent Development Guide

This document provides development philosophy, planning guidance, and detailed troubleshooting for agents working in the Beaker codebase.

**For quick, actionable instructions and validated commands, see [`.github/copilot-instructions.md`](.github/copilot-instructions.md).** This guide focuses on decision-making, standards, and complex problem resolution.

## Prerequisites

**CRITICAL: Install `just` and `cargo-nextest` before doing anything else:**

```bash
# Fast installation using pre-built binary (~1s vs 60s compilation)
curl --proto '=https' --tlsv1.2 -sSf https://just.systems/install.sh | bash -s -- --to /usr/local/bin

# Install cargo-nextest using pre-built binary (fast - ~1s vs 60s compilation)
curl -LsSf https://get.nexte.st/latest/linux | tar zxf - -C ${CARGO_HOME:-~/.cargo}/bin
# For macOS, use: curl -LsSf https://get.nexte.st/latest/mac | tar zxf - -C ${CARGO_HOME:-~/.cargo}/bin
# If pre-built binary fails (service down), fallback to: cargo install cargo-nextest --locked
```

All development workflows use `just` commands, and tests require `cargo-nextest`. Without these tools installed, you cannot run builds, tests, or CI validation.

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

**CRITICAL REQUIREMENTS:**
1. **Use `just` commands** where there is one. To run single tests, use `cargo nextest run` with a filter
2. **Before pushing:** run `just fmt`, `just lint`, and the tests that are new or cover what you changed
3. **Leave the full test suite to GitHub Actions**, which runs it on Linux for every pull request
4. **After merging, check the runs on `main`**, because Macs and Windows are only tested there
5. The justfile is the single source of truth for all development workflows

**All commands, and where things are: [copilot-instructions.md](.github/copilot-instructions.md).**

### Quick Reference

```bash
# Install just (REQUIRED for all development) - Fast pre-built binary method
curl --proto '=https' --tlsv1.2 -sSf https://just.systems/install.sh | bash -s -- --to /usr/local/bin

# Install cargo-nextest (REQUIRED for running tests) - Fast pre-built binary method
curl -LsSf https://get.nexte.st/latest/linux | tar zxf - -C ${CARGO_HOME:-~/.cargo}/bin
# For macOS, use: curl -LsSf https://get.nexte.st/latest/mac | tar zxf - -C ${CARGO_HOME:-~/.cargo}/bin
# If pre-built binary fails, fallback to: cargo install cargo-nextest --locked

# Common development tasks
just fmt            # Auto-format code
just lint           # Format check + clippy
just build-release  # Build release binary
just test           # Run all tests

# Run the tests that cover your change
cargo nextest run --cargo-profile fast -p beaker species   # tests of beaker/ with "species" in their name

# If a change affects almost everything, or GitHub Actions isn't available
just ci-dev         # Clippy and unit tests (~80s with changes, ~3s without)
just ci             # Everything (~3.5-7m)

# See all available commands
just --list
```

### Development Workflow for Agents

1. Make a change, and run the tests that are new or cover it until they pass
2. Run `just fmt` and `just lint`, commit, and push
3. Open the pull request early, and keep it small. A new commit cancels the checks of the previous one
4. Merge it when the checks have passed. Merge `main` into the branch only if there are conflicts, or if the two change the same behavior
5. Check the runs on `main`, and fix what Macs and Windows find. To test a branch on them before merging, start the workflow by hand: `gh workflow run beaker-ci.yml --ref BRANCH`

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
- **CI validation**: All checks on GitHub have passed

### Test Environment Variable Isolation
Environment variable functionality is tested using integration tests with subprocess execution, which avoids race conditions by setting environment variables only on subprocesses rather than modifying the global process environment.

## Troubleshooting

### Network and Firewall Issues

#### Common Issues
- ONNX model downloads may fail due to firewall restrictions
- GitHub API access may be blocked
- Certificate validation errors in restricted environments

#### Solutions
If you encounter download or connection issues:
1. **Request allowlisting** for these URLs:
   - `api.github.com` (for GitHub API access)
   - `github.com` (for repository access)
   - `release-assets.githubusercontent.com` (for asset downloads)
   - Any ONNX Runtime download URLs

2. **Common Error Messages**:
   - `tls connection init failed`
   - `InvalidCertificate(UnknownIssuer)`
   - `ConnectionFailed`
   - `Transport { kind: ConnectionFailed }`

3. **Workarounds**:
   - Some commands like `cargo fmt --check` and `cargo clippy` may work without network access
   - Use pre-built binaries if available
   - Work in an environment with proper network access

Contact your network administrator to allowlist the required URLs.

### Build Failures
- **Network Issues**: `ort` downloads ONNX Runtime during the first build. For network/firewall errors, see Network and Firewall Issues above.
- **Update toolchain**: `rustup update`
- **Clear build cache**: `cargo clean` then rebuild
- **Try offline mode**: `cargo build --offline` (may fail if dependencies missing)

### Test Failures
- **Check test images**: Ensure `example.jpg`, `example-2-birds.jpg` are present
- **Check the models**: `beaker models` lists them; `just models` downloads them (~100 MB)
- **Verify environment**: Check `ONNX_MODEL_CACHE_DIR` if set

### Pre-commit Issues

- **Emergency bypass**: Use `git commit --no-verify` sparingly, then immediately fix issues
- **Common fixes**: Run `cargo fmt`, `cargo clippy --fix --allow-dirty`, `ruff format`, `ruff check --fix`
- **Reinstall hooks**: `pre-commit clean && pre-commit install`

### PR Conflicts and Pushing Changes

- **Always push your work**: Use `report_progress` before finishing
- **Resolve conflicts**: Merge `origin/main`, fix conflicts, use `report_progress` again
- **Fix commit failures**: Address pre-commit issues, then retry `report_progress`
- **Emergency bypass**: `git commit --no-verify` only when urgent, then fix immediately

Remember: **The goal is small pull requests that are merged soon.**
