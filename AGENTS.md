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

- **Rust CLI (`beaker/`)**: Focus on the `beaker/` subdirectory for CLI app changes. Check `beaker-ci.yml` workflow.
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
1. **Always use `just` commands** - Never use raw cargo/bash commands for development tasks
2. **REQUIRED before pushing: `just ci-dev`** - Fast validation (~80s with changes, ~3s without)
3. **REQUIRED before creating PR: `just ci`** - Full CI validation ensures changes will pass CI on first attempt
4. The justfile is the single source of truth for all development workflows

**For complete build/test commands and validated timings, see [copilot-instructions.md](.github/copilot-instructions.md).**

**For pre-commit troubleshooting and pushing changes, see [copilot-instructions.md](.github/copilot-instructions.md).**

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

# REQUIRED before pushing
just ci-dev         # Fast CI: clippy + lib/bin tests (~80s with changes, ~3s without)

# REQUIRED before creating PR
just ci             # Full CI workflow - comprehensive validation (~3.5-7m)

# See all available commands
just --list
```

### Development Workflow for Agents

**During active development (iterating on changes):**
1. Make code changes
2. Run `just ci-dev` to validate (~80s first time, ~3s if re-validating)
3. Fix any issues found
4. Repeat until tests pass

**Before pushing changes (REQUIRED):**
1. Run `just ci-dev` successfully
2. Ensure all tests pass
3. Commit your changes
4. Push to the remote branch

**Before creating a pull request (REQUIRED):**
1. Run `just ci` successfully (full validation ~3.5-7m)
2. Ensure all tests and integration tests pass
3. Create the pull request

**Never skip these validation steps** - they prevent CI failures and wasted time.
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
- **Output**: No emojis. Colour only through `env_logger` styles, which respect `NO_COLOR`, `--no-color` and pipes
- **Consistent formatting**: Use `cargo fmt` for automatic code formatting
- **Clear error messages**: Include context and suggestions in error messages

### Good PR Characteristics
- **Small diff**: Minimize the number of changed lines
- **Simple and targeted**: Address one specific issue per PR
- **Breaking changes are acceptable**: Don't prioritize backwards compatibility at this development stage
- **Preserve example files**: Do not delete `example-no-bg.png` and the `example*.jpg` files, which the README and the tests use
- **No test artifacts**: Do not commit test output files (*.beaker.toml, *.beaker.json), temporary files, or build artifacts
- **CI validation**: Always run `just ci` before finalizing to ensure CI passes on first attempt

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
   - `objects.githubusercontent.com` (for asset downloads)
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
- **Check the models**: `beaker models` lists them; `just models` downloads them (~220 MB)
- **Verify environment**: Check `ONNX_MODEL_CACHE_DIR` if set

### Pre-commit Issues

**For detailed pre-commit troubleshooting, see [copilot-instructions.md](.github/copilot-instructions.md).**

Brief summary:
- **Emergency bypass**: Use `git commit --no-verify` sparingly, then immediately fix issues
- **Common fixes**: Run `cargo fmt`, `cargo clippy --fix --allow-dirty`, `ruff format`, `ruff check --fix`
- **Reinstall hooks**: `pre-commit clean && pre-commit install`

### PR Conflicts and Pushing Changes

**For complete pushing workflow and troubleshooting, see [copilot-instructions.md](.github/copilot-instructions.md).**

**Key points:**
- **Always push your work**: Use `report_progress` before finishing
- **Resolve conflicts**: Merge `origin/main`, fix conflicts, use `report_progress` again
- **Fix commit failures**: Address pre-commit issues, then retry `report_progress`
- **Emergency bypass**: `git commit --no-verify` only when urgent, then fix immediately

Remember: **The goal is PRs that pass CI on the first attempt.**
