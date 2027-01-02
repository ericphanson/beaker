"""Tests that the files and headings exist to which the documentation, comments and programs refer."""

import re
import subprocess
import unittest
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parent.parent
# A link of Markdown or HTML to this repository, and not to another website or to a heading of the same page
LINK = re.compile(
    r'(?:\]\(<?|^\[[^\]\n]+\]: *<?|(?:src|href)=")(?![a-z]+:|//)([^)\s">]+)', re.M
)
CODE = re.compile(r"^ *(```+|~~~+).*?^ *\1|`[^`\n]+`", re.M | re.S)
# A page in a comment, a message or a link of a program
PAGE = re.compile(
    r"(?<![\w./-])(?:https://github\.com/ericphanson/beaker/blob/main/)?"
    r"((?:docs|models|evaluation)/[\w./-]*\.md)\b"
)
PROGRAMS = (".rs", ".toml", ".py", ".sh", ".mjs", ".js", ".html", ".txt", ".yml")


def files():
    names = subprocess.run(
        ["git", "-C", ROOT, "ls-files", "-z"], capture_output=True, check=True
    ).stdout.decode()
    for name in names.split("\0")[:-1]:
        path = ROOT / name
        if path.is_file() and not path.is_symlink():
            yield name, path


def headings(text):
    """The anchors that GitHub gives to the headings of a page."""
    found = {}
    text = re.sub(r"^ *(```+|~~~+).*?^ *\1", "", text, flags=re.M | re.S)
    for title in re.findall(r"^#{1,6} +(.+?) *#*$", text, re.M):
        title = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", title).lower()
        anchor = re.sub(r"[^\w\- ]", "", title).replace(" ", "-")
        number = found[anchor] = found.get(anchor, -1) + 1
        yield f"{anchor}-{number}" if number else anchor
    yield from re.findall(r'(?:id|name)="([^"]+)"', text)


class Links(unittest.TestCase):
    def test_links_between_pages(self):
        broken = []
        for name, path in files():
            if path.suffix != ".md":
                continue
            for link in LINK.findall(CODE.sub("", path.read_text())):
                file, _, heading = unquote(link).partition("#")
                target = path.parent / file if file else path
                if not target.exists():
                    broken.append(f"{name}: {link}")
                elif heading and target.suffix == ".md":
                    if heading not in headings(target.read_text()):
                        broken.append(f"{name}: {link} (no such heading)")
        self.assertEqual(broken, [])

    def test_pages_in_programs(self):
        broken = []
        for name, path in files():
            if path.suffix in PROGRAMS or path.name == "justfile":
                for page in PAGE.findall(path.read_text()):
                    if not (ROOT / page).exists():
                        broken.append(f"{name}: {page}")
        self.assertEqual(broken, [])


if __name__ == "__main__":
    unittest.main()
