"""Tests of pages.py with a made-up GitHub: uv run --with segno python -m unittest discover -s scripts"""

import hashlib
import io
import json
import os
import shutil
import stat
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import pages

HERE, FORK = 1, 2
ADDRESS = "https://ericphanson.github.io/beaker/"
MODEL, MD5 = b"weights", hashlib.md5(b"weights").hexdigest()


def archive(files, link=None):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as out:
        for name, content in files.items():
            out.writestr(name, content)
        if link:
            entry = zipfile.ZipInfo(link[0])
            entry.external_attr = (stat.S_IFLNK | 0o777) << 16
            out.writestr(entry, link[1])
    return data.getvalue()


def site(text="hello", **files):
    return archive({"index.html": text, "app/app.js": "run()"} | files)


class GitHub:
    """Answers the few requests that pages.py makes."""

    def __init__(self):
        self.runs, self.artifacts, self.pulls, self.comments, self.labeled = (
            [],
            [],
            [],
            [],
            {},
        )
        self.written = []

    def build(self, branch, day, build, event="push", repository=HERE, expired=False):
        """A successful run of that day. Without a build it has no artifact."""
        run = {
            "id": 100 + len(self.runs),
            "event": event,
            "head_branch": branch,
            "head_sha": f"{day:040}",
            "head_repository": {"id": repository},
        }
        self.runs.insert(0, run)
        if build is not None:
            artifact = {
                "id": 500 + len(self.artifacts),
                "name": "site",
                "expired": expired,
            }
            artifact |= {
                "created_at": f"2026-12-{day:02}T00:00:00Z",
                "run": run["id"],
                "data": build,
            }
            self.artifacts.append(artifact)

    def pull(self, number, branch, repository=HERE, label=None, commit=0):
        labels = [{"name": "preview"}] if label else []
        head = {"ref": branch, "repo": {"id": repository} if repository else None}
        head["sha"] = f"{commit:040}"
        self.pulls.append({"number": number, "head": head, "labels": labels})
        if label:
            created = f"2026-12-{label:02}T00:00:00Z"
            event = {
                "event": "labeled",
                "label": {"name": "preview"},
                "created_at": created,
            }
            self.labeled[number] = [event, {"event": "closed"}]

    def comment(self, number, body, login="github-actions[bot]"):
        url = f"https://api.github.com/repos/x/y/issues/{number}"
        self.comments.append(
            {
                "id": len(self.comments),
                "issue_url": url,
                "body": body,
                "user": {"login": login},
            }
        )

    def gh(self, path, *options, output=None):
        url = urlsplit(path)
        query = {key: values[0] for key, values in parse_qs(url.query).items()}
        match url.path.split("/"):
            case ["pages"]:
                answer = {"html_url": ADDRESS}
            case ["actions", "workflows", "web.yml", "runs"]:
                wanted = (query["event"], query["branch"])
                runs = [
                    run
                    for run in self.runs
                    if (run["event"], run["head_branch"]) == wanted
                ]
                answer = {"workflow_runs": runs}
            case ["actions", "runs", run, "artifacts"]:
                found = [
                    {**a, "data": None} for a in self.artifacts if a["run"] == int(run)
                ]
                answer = {"artifacts": found}
            case ["actions", "artifacts", artifact, "zip"]:
                data = next(
                    a["data"] for a in self.artifacts if a["id"] == int(artifact)
                )
                output.write(data)
                return
            case ["pulls"]:
                answer = self.pulls
            case ["issues", "comments"]:
                answer = [self.comments[:1], self.comments[1:]]
            case ["issues", number, "events"]:
                answer = [self.labeled[int(number)]]
            case ["issues", *_]:
                self.written.append((path, options[-1]))
                answer = {}
        return json.dumps(answer).encode()


class Pages(unittest.TestCase):
    def setUp(self):
        self.github = GitHub()
        self.fetched, self.published = [], b""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.site = Path(temporary.name) / "site"
        environment = {"GITHUB_REPOSITORY": "x/y", "GITHUB_REPOSITORY_ID": str(HERE)}
        for change in [
            patch.object(pages, "gh", self.github.gh),
            patch.object(pages, "urlopen", self.urlopen),
            patch.dict(os.environ, environment),
        ]:
            change.start()
            self.addCleanup(change.stop)

    def urlopen(self, url, timeout):
        if url.startswith(ADDRESS):
            return io.BytesIO(self.published)
        self.fetched.append(url)
        return io.BytesIO(MODEL)

    def assemble(self):
        self.comments, self.commit = pages.assemble(self.site)
        files = [file for file in self.site.rglob("*") if file.is_file()]
        self.assertFalse(any(file.is_symlink() for file in self.site.rglob("*")))
        return {str(file.relative_to(self.site)): file.read_bytes() for file in files}

    def test_newest_build_of_each_open_pull_request(self):
        self.github.build("eph/ultra", 1, site("old main"))
        self.github.build("eph/ultra", 2, site("main"))
        self.github.build("a", 1, site("old a"), "pull_request")
        self.github.build("a", 3, site("a"), "pull_request")
        self.github.build("a", 4, None, "pull_request")  # Closed and reopened
        self.github.build("b/c", 2, site("b"), "pull_request")
        self.github.build("closed", 2, site("closed"), "pull_request")
        self.github.pull(12, "a")
        self.github.pull(13, "b/c")
        self.github.pull(14, "without a build")
        self.github.pull(15, "a", repository=None)
        files = self.assemble()
        self.assertEqual(files["index.html"], b"main")
        self.assertEqual(files["pr/12/index.html"], b"a")
        self.assertEqual(files["pr/12/app/app.js"], b"run()")
        self.assertEqual(files["pr/13/index.html"], b"b")
        self.assertTrue(files["qr/12.png"].startswith(b"\x89PNG"))
        self.assertEqual(len(files), 8)
        self.assertEqual(self.comments.keys(), {12, 13})
        self.assertIn(ADDRESS + "pr/12/\n", self.comments[12])
        self.assertIn(f"{3:040}", self.comments[12])

    def test_main_comes_first(self):
        self.github.build("eph/ultra", 5, site("branch"))
        self.github.build("main", 1, site("push"))
        self.github.build("main", 2, site("by hand"), "workflow_dispatch")
        self.github.build("main", 9, site("fork"), "pull_request", repository=FORK)
        self.assertEqual(self.assemble()["index.html"], b"by hand")

    def test_only_a_new_main_site_is_visited(self):
        self.github.build("eph/ultra", 11, site())
        self.assemble()
        self.assertEqual(self.commit, "")  # Its program must not run in pages.yml
        shutil.rmtree(self.site)
        self.github.build("main", 12, site())
        self.github.build("a", 13, site("a"), "pull_request")
        self.github.pull(1, "a")
        commit = f"{12:040}"
        for published, new in [("", commit), ("9" * 7, commit), (commit[:7], "")]:
            self.published = f"{published} 2026-12-12T00:00:00+00:00\n".encode()
            self.assemble()
            self.assertEqual(self.commit, new)
            shutil.rmtree(self.site)

    def test_without_a_main_site(self):
        self.github.build("a", 3, site("a"), "pull_request")
        self.github.pull(12, "a")
        files = self.assemble()
        self.assertIn(b"Coming soon", files["index.html"])
        self.assertEqual(files["pr/12/index.html"], b"a")

    def test_an_expired_or_bad_main_site_stops_the_deployment(self):
        self.github.build("main", 1, site(), expired=True)
        with self.assertRaisesRegex(ValueError, "expired"):
            self.assemble()
        self.github.build("main", 2, site(**{"pr/12/index.html": "not a preview"}))
        with self.assertRaises(FileExistsError):
            self.assemble()

    def test_unpacked_files_must_fit_the_space_left_on_the_site(self):
        data = archive({"index.html": b"x" * 1000, "tree": b"y" * 100})
        self.assertLess(len(data), 1000)
        with self.assertRaisesRegex(ValueError, "1100 bytes"):
            pages.unpack(io.BytesIO(data), self.site, 1099)
        self.assertFalse(self.site.exists())
        pages.unpack(io.BytesIO(data), self.site, 1100)
        self.assertEqual((self.site / "tree").stat().st_size, 100)

    def test_a_build_can_have_many_small_files(self):
        self.github.build("main", 1, site(**{str(i): "bird" for i in range(501)}))
        self.assertEqual(len(self.assemble()), 503)

    def test_models_share_the_space_left_after_unpacking(self):
        listed = f"{MD5}  v1/a.onnx\n{MD5}  v1/b.onnx\n"
        self.github.build("main", 1, site(**{"models.md5": listed}))
        size = len(b"hellorun()") + len(listed) + 2 * len(MODEL)
        with patch.object(pages, "SITE_LIMIT", size - 1):
            with self.assertRaisesRegex(ValueError, "no room.*v1/b.onnx"):
                self.assemble()
        with patch.object(pages, "SITE_LIMIT", size):
            self.assemble()
            self.assertEqual(pages.space(self.site), 0)

    def test_failed_previews_leave_no_models_or_codes(self):
        listed = f"{MD5}  v1/a.onnx\n{'0' * 32}  v1/b.onnx\n"
        self.github.build("main", 1, site())
        self.github.build("a", 1, site(**{"models.md5": listed}), "pull_request")
        self.github.pull(1, "a")
        self.assertEqual(self.assemble().keys(), {"index.html", "app/app.js"})

    def test_bad_builds_do_not_stop_the_others(self):
        hello = {"index.html": "hello"}
        bad = {
            "not a zip": b"hello",
            "no index": archive({"other.html": "hello"}),
            "parent": archive(hello | {"../../index.html": "bad"}),
            "absolute": archive(hello | {"/tmp/beaker-bad.html": "bad"}),
            "backslash": archive(hello | {"..\\bad.html": "bad"}),
            "hidden": archive(hello | {".git/config": "bad"}),
            "newline": archive(hello | {"a\n::warning::b": "bad"}),
            "link": archive({}, link=("index.html", "/etc/passwd")),
            "linked directory": archive(hello | {"a/b": "bad"}, link=("a", "/tmp")),
            "file as a directory": archive(
                {"index.html/a": "bad", "index.html": "bad"}
            ),
            "bomb": archive(hello | {"zeros": bytes(10_000)}),
            "wrong checksum": site(**{"models.md5": f"{'0' * 32}  v1/a.onnx\n"}),
            "model elsewhere": site(**{"models.md5": f"{MD5}  ../../evil/a.onnx\n"}),
            "model without a release": site(**{"models.md5": f"{MD5}  a.onnx\n"}),
            "list that is no text": site(**{"models.md5": b"\xff\xfe"}),
        }
        self.github.build("main", 1, site("main"))
        for number, (branch, build) in enumerate(bad.items(), 1):
            self.github.build(branch, 1, build, "pull_request")
            self.github.pull(number, branch)
        self.github.build("good", 1, site("good"), "pull_request")
        self.github.pull(99, "good")
        with patch.object(pages, "SITE_LIMIT", 10_000):
            files = self.assemble()
        link = files.pop("pr/8/index.html")  # `zipfile` writes links as files
        self.assertEqual(link, b"/etc/passwd")
        self.assertEqual(files.pop("qr/8.png")[1:4], b"PNG")
        expected = {
            "index.html",
            "app/app.js",
            "pr/99/index.html",
            "pr/99/app/app.js",
            "qr/99.png",
        }
        self.assertEqual(files.keys(), expected)
        self.assertEqual(files["index.html"], b"main")
        for number in {*range(1, len(bad) + 1)} - {8}:
            self.assertIn("could not be published", self.comments[number])

    def test_a_large_site_leaves_builds_out(self):
        self.github.build("main", 1, site("main"))
        for number in [1, 2, 3]:
            self.github.build(str(number), 1, site(big=bytes(1000)), "pull_request")
            self.github.pull(number, str(number))
        with patch.object(pages, "SITE_LIMIT", 3500):
            files = self.assemble()
        self.assertIn("pr/2/big", files)
        self.assertNotIn("pr/3/big", files)
        self.assertIn("could not be published", self.comments[3])

    def test_models_are_downloaded_once(self):
        listed = {"models.md5": f"{MD5}  v1/a.onnx\n"}
        self.github.build("main", 1, site("main", **listed))
        self.github.build("a", 1, site("a", **listed), "pull_request")
        self.github.pull(12, "a")
        self.assertEqual(self.assemble()["models/v1/a.onnx"], MODEL)
        self.assertEqual(self.fetched, [pages.MODELS + "v1/a.onnx"])

    def test_forks_need_a_label_newer_than_the_build_of_their_newest_commit(self):
        self.github.build("main", 1, site("main"))
        self.github.build("a", 9, site("not from the fork"), "pull_request")
        for day in [2, 4]:
            self.github.build(
                "a", day, site(f"build {day}"), "pull_request", repository=FORK
            )
        self.github.pull(1, "a", repository=FORK, commit=4)
        self.github.pull(2, "a", repository=FORK, commit=4, label=5)
        self.github.pull(3, "a", repository=FORK, commit=4, label=3)
        self.github.pull(
            4, "a", repository=FORK, commit=6, label=7
        )  # Commit 6 did not build
        self.github.pull(
            5, "a", repository=FORK, commit=2, label=3
        )  # Back to an old commit
        files = self.assemble()
        self.assertEqual(files["pr/2/index.html"], b"build 4")
        for number in [1, 3, 4, 5]:
            self.assertNotIn(f"pr/{number}/index.html", files)
            self.assertIn("label `preview`", self.comments[number])

    def test_comments(self):
        self.github.comment(1, pages.MARK + "\nold")
        self.github.comment(2, pages.MARK + "\nsame")
        self.github.comment(3, pages.MARK + "\nclosed")
        self.github.comment(4, pages.MARK + "\nby somebody else", login="mallory")
        self.github.comment(5, "about something else")
        comments = {
            1: "new",
            2: "same",
            4: "first",
        }
        pages.comment(comments)
        paths = [path for path, _ in self.github.written]
        self.assertEqual(
            paths, ["issues/comments/0", "issues/comments/2", "issues/4/comments"]
        )
        self.assertIn("was removed", self.github.written[1][1])


if __name__ == "__main__":
    unittest.main()
