#!/usr/bin/env python3
"""Puts beaker's website together from finished builds. .github/workflows/pages.yml runs it.

    pages.py assemble SITE   # the main site, a preview of each open pull request, and the models
    pages.py comment         # update the comments that link to the previews
    pages.py models SITE     # only download the models for the build in SITE

A build is the artifact `site` of the workflow Web. Anybody can open a pull request, so builds are
untrusted. They are checked and unpacked into a directory of their own, but nothing in them is ever
executed, and a bad build is left out without stopping the others.
"""

import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

BRANCHES = ["main", "eph/ultra"]  # The main site comes from the first one with a build
MODELS = "https://github.com/ericphanson/beaker/releases/download/"
LABEL = "preview"  # Publishes the preview of a pull request from a fork
MARK = "<!-- preview -->"
NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.+-]*")

MB = 1_000_000
ARCHIVE_LIMIT, MODEL_LIMIT = 100 * MB, 100 * MB
BUILD_LIMIT = 110 * MB  # Unpacked, including the game and its art and sound.
SITE_LIMIT = 900 * MB  # GitHub allows 1 GB
FILE_COUNT_LIMIT = 500


def gh(path, *options, limit=100 * MB):
    """Calls GitHub's API with the token in GH_TOKEN."""
    command = ["gh", "api", f"repos/{os.environ['GITHUB_REPOSITORY']}/{path}", *options]
    for wait in [2, 10, None]:
        with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
            answer = process.stdout.read(limit + 1)
            if len(answer) > limit:
                process.kill()
                raise ValueError(f"{path} is larger than {limit} bytes")
        if process.returncode == 0:
            return answer
        if wait:
            time.sleep(wait)
    raise ValueError(f"GitHub's API does not answer to {path}")


def api(path, *options):
    return json.loads(gh(path, *options))


def fetch(url):
    with urlopen(url, timeout=60) as response:
        return response.read(MODEL_LIMIT + 1)


def require(condition, problem):
    if not condition:
        raise ValueError(problem)


def builds(event, branch, repository):
    """The builds of a branch, newest first: successful runs with their artifacts `site`."""
    query = f"event={event}&branch={quote(branch, safe='')}&status=success&per_page=100"
    for run in api(f"actions/workflows/web.yml/runs?{query}")["workflow_runs"]:
        # A fork can have a branch of the same name.
        if (run["head_repository"] or {}).get("id") == repository:
            for artifact in api(f"actions/runs/{run['id']}/artifacts")["artifacts"]:
                if artifact["name"] == "site":
                    yield run, artifact


def main_build(repository):
    for branch in BRANCHES:
        events = ["push", "workflow_dispatch"]
        found = [next(builds(event, branch, repository), None) for event in events]
        if any(found):
            return max(filter(None, found), key=lambda build: build[1]["created_at"])
    return None


def approved(pull, run, artifact):
    """Whether somebody with write access added the label when this build of the newest commit was there.
    Later commits need the label again."""
    if LABEL not in [label["name"] for label in pull["labels"]]:
        return False
    path = f"issues/{pull['number']}/events?per_page=100"
    events = [event for page in api(path, "--paginate", "--slurp") for event in page]
    labeled = [
        e for e in events if e["event"] == "labeled" and e["label"]["name"] == LABEL
    ]
    last = max((event["created_at"] for event in labeled), default="")
    return run["head_sha"] == pull["head"]["sha"] and artifact["created_at"] < last


def unpack(archive, folder):
    with zipfile.ZipFile(io.BytesIO(archive)) as build:
        files = [file for file in build.infolist() if not file.is_dir()]
        require(len(files) <= FILE_COUNT_LIMIT, f"{len(files)} files")
        # `zipfile` never writes more than this size, whatever the compressed data contains.
        size = sum(file.file_size for file in files)
        require(size <= BUILD_LIMIT, f"{size} bytes")
        for file in files:
            parts = file.filename.split("/")
            require(
                all(NAME.fullmatch(part) for part in parts), f"name {file.filename!r}"
            )
            target = folder.joinpath(*parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with build.open(file) as source, target.open("xb") as copy:
                shutil.copyfileobj(source, copy)
    require((folder / "index.html").is_file(), "no index.html")


def add_models(build, site):
    """Downloads what models.md5 lists, lines of `MD5  RELEASE/FILE`, to the same path in models/."""
    listed = build / "models.md5"
    for line in listed.read_text().splitlines() if listed.exists() else []:
        md5, path = line.split()
        parts = path.split("/")
        require(len(parts) == 2 and all(map(NAME.fullmatch, parts)), f"model {path!r}")
        target = site.joinpath("models", *parts)
        if target.exists() and hashlib.md5(target.read_bytes()).hexdigest() == md5:
            continue
        model = fetch(MODELS + path)
        require(
            hashlib.md5(model).hexdigest() == md5, f"wrong checksum for model {path}"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(model)


def add(artifact, folder, site):
    try:
        require(
            not artifact["expired"], "the build has expired, run the workflow Web again"
        )
        folder.mkdir(parents=True)
        unpack(gh(f"actions/artifacts/{artifact['id']}/zip", limit=ARCHIVE_LIMIT), folder)
        add_models(folder, site)
        size = sum(file.stat().st_size for file in site.rglob("*") if file.is_file())
        require(size <= SITE_LIMIT, "the site has no room for it")
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        raise


def is_live(commit, address):
    """Whether this commit is published already. GitHub's CDN can have an old answer, but takes a path with
    more slashes for another file."""
    slashes = "/" * (1 + int(time.time()) // 5 % 100)
    try:
        now = fetch(f"{address}{slashes}commit.txt").decode().split()
    except OSError:
        return False
    return bool(now) and commit.startswith(now[0])


def assemble(site):
    """Returns the comment for each pull request that has a build, and the commit of the main site if it is new.

    pages.yml runs a program of this commit, so it may only be one of the default branch."""
    address = api("pages")["html_url"]
    repository = int(os.environ["GITHUB_REPOSITORY_ID"])
    main, commit = main_build(repository), ""
    if main:
        run, artifact = main
        add(artifact, site, site)
        print(f"main site: {run['head_branch']} {run['head_sha']}")
        if run["head_branch"] == "main" and not is_live(run["head_sha"], address):
            commit = run["head_sha"]
    else:
        site.mkdir()
        (site / "index.html").write_text(
            "<!doctype html><title>Beaker</title>Coming soon\n"
        )
    (site / "pr").mkdir()
    (site / "qr").mkdir()

    comments = {}
    for pull in api("pulls?state=open&sort=updated&direction=desc&per_page=100"):
        number, head = pull["number"], pull["head"]
        if not head["repo"]:  # The fork was deleted
            continue
        build = next(builds("pull_request", head["ref"], head["repo"]["id"]), None)
        if not build:
            continue
        if head["repo"]["id"] == repository or approved(pull, *build):
            comments[number] = add_preview(number, build, site, address)
        else:
            print(f"#{number}: waits for the label {LABEL}")
            comments[number] = (
                f"The website builds from commit {build[0]['head_sha']}. Its preview is not published yet, "
                "because this pull request comes from a fork. After reading the changes, maintainers can "
                f"publish it by adding the label `{LABEL}` and running the workflow Pages. Later commits "
                "need the label again: remove it and add it back."
            )
    return comments, commit


def add_preview(number, build, site, address):
    """Returns the comment for the pull request."""
    import segno  # Only here, so that the other commands need nothing but Python

    run, artifact = build
    try:
        add(artifact, site / "pr" / str(number), site)
    except Exception as error:
        print(f"::warning::#{number} is left out: {str(error)!r}")
        return (
            f"The preview of commit {run['head_sha']} could not be published. The log of the workflow Pages "
            "has the reason."
        )
    print(f"#{number}: {run['head_sha']}")
    url, code = f"{address}pr/{number}/", f"qr/{number}.png"
    segno.make_qr(url).save(str(site / code), scale=5)
    return (
        f"**Preview:** {url}\n\nBuilt from commit {run['head_sha']}. To open it on a phone, scan this code:"
        f'\n\n<img src="{address}{code}" width="165" alt="QR code for {url}">'
    )


def comment(comments):
    """Creates or updates one comment on each pull request. It is recognized by its first line."""
    ours = {}
    for page in api("issues/comments?per_page=100", "--paginate", "--slurp"):
        for old in page:
            by_us = old["user"]["login"] == "github-actions[bot]"
            if by_us and old["body"].startswith(MARK):
                ours[int(old["issue_url"].rsplit("/", 1)[1])] = old
    gone = (
        "The preview was removed. Previews exist while a pull request is open, for up to 90 days after its "
        "last build."
    )
    for number in sorted(ours.keys() | comments.keys()):
        body = f"{MARK}\n{comments.get(number, gone)}"
        if number not in ours:
            api(f"issues/{number}/comments", "--raw-field", f"body={body}")
        elif ours[number]["body"].strip() != body:
            path = f"issues/comments/{ours[number]['id']}"
            api(path, "--method", "PATCH", "--raw-field", f"body={body}")


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["assemble", site]:
            comments, commit = assemble(Path(site))
            with open(os.environ["GITHUB_OUTPUT"], "a") as output:
                output.write(f"comments={json.dumps(comments)}\ncommit={commit}\n")
        case ["comment"]:
            comments = json.loads(os.environ["COMMENTS"])
            comment({int(number): body for number, body in comments.items()})
        case ["models", site]:
            add_models(Path(site), Path(site))
        case _:
            sys.exit(__doc__)
