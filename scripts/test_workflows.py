"""Tests that a change of any crate of ours starts the workflows that build it."""

import re
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).parent.parent


def crates(crate):
    """The directory of a crate and those of ours that it depends on."""
    manifest = tomllib.loads((ROOT / crate / "Cargo.toml").read_text())
    tables = [manifest.get(name, {}) for name in ("dependencies", "dev-dependencies")]
    for target in manifest.get("target", {}).values():
        tables.append(target.get("dependencies", {}))
    found = {crate}
    for table in tables:
        for dependency in table.values():
            if isinstance(dependency, dict) and "path" in dependency:
                found |= crates(Path(dependency["path"]).name)
    return found


class Workflows(unittest.TestCase):
    def test_every_crate_is_watched(self):
        built = {
            "web": {"beaker-gui"},
            "beaker-gui-ci": {"beaker-gui"},
            "beaker-ci": {"beaker-cli", "beaker-web"},
        }
        for workflow, programs in built.items():
            text = (ROOT / f".github/workflows/{workflow}.yml").read_text()
            lists = re.findall(r"paths:.*\n((?: +- .*\n)+)", text)
            self.assertTrue(lists)
            needed = set().union(*map(crates, programs))
            if workflow == "web":
                needed -= {"beaker-cli"}  # Only the tests need it
            for crate in needed:
                for paths in lists:
                    self.assertIn(f"- '{crate}/**'", paths, workflow)


if __name__ == "__main__":
    unittest.main()
