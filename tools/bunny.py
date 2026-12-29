#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["httpx>=0.28"]
# ///
"""Upload and download beaker's datasets, checkpoints and results, which are stored on Bunny.

    tools/bunny.py ls [PATH]              list a directory
    tools/bunny.py put LOCAL REMOTE       upload a file or a directory, including its subdirectories
    tools/bunny.py get REMOTE LOCAL       download a file or a directory, including its subdirectories
    tools/bunny.py sign FOLDER [--hours]  create a temporary URL for reading a directory

All paths are relative to `beaker/`. The storage zone is shared with other projects, and the access key works for all of
them. To protect their files, this tool refuses any path outside `beaker/`, and has no command to delete files.

Never copy the access key to a rented machine. Use `sign` instead, which creates a read-only link to a single directory.
Keep the link secret until it expires. The credentials are read from environment variables (see `.envrc.local.example`).
"""

import argparse
import base64
import hashlib
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from urllib.parse import quote

import httpx

PREFIX = "beaker"


def env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        sys.exit(f"{name} is not set; load it from .envrc.local")
    return value


def remote_path(path: str) -> str:
    """Adds the project's prefix to `path`. Exits with an error if the result would be outside of it."""
    parts = PurePosixPath(path.strip("/")).parts
    if ".." in parts or (parts and parts[0].endswith(":")):
        sys.exit(f"refusing remote path {path!r}")
    if parts and parts[0] == PREFIX:
        parts = parts[1:]
    return "/".join((PREFIX, *parts))


def host(name: str) -> str:
    return env(name).removeprefix("https://").removeprefix("http://").strip("/")


def storage_url(remote: str) -> str:
    return f"https://{host('BUNNY_STORAGE_ENDPOINT')}/{env('BUNNY_STORAGE_ZONE')}/{quote(remote)}"


def client() -> httpx.Client:
    return httpx.Client(
        headers={
            "AccessKey": env("BUNNY_STORAGE_KEY"),
            "User-Agent": "beaker-tools/0.1",
        },
        timeout=httpx.Timeout(60, read=600, write=600),
        limits=httpx.Limits(max_connections=16),
    )


def listing(http: httpx.Client, remote: str) -> list[dict]:
    response = http.get(storage_url(remote) + "/")
    response.raise_for_status()
    return response.json()


def files_below(http: httpx.Client, remote: str) -> list[tuple[str, int]]:
    found = []
    for item in listing(http, remote):
        path = f"{remote}/{item['ObjectName']}"
        found += (
            files_below(http, path) if item["IsDirectory"] else [(path, item["Length"])]
        )
    return found


def upload(http: httpx.Client, local: Path, remote: str) -> None:
    digest = hashlib.sha256()
    with local.open("rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            digest.update(block)
    for attempt in range(5):
        try:
            with local.open("rb") as f:
                response = http.put(
                    storage_url(remote),
                    content=iter(lambda: f.read(1 << 20), b""),
                    headers={
                        "Checksum": digest.hexdigest().upper(),
                        "Content-Length": str(local.stat().st_size),
                    },
                )
            response.raise_for_status()
            print(f"put {remote} ({local.stat().st_size / 1e6:.1f} MB)", flush=True)
            return
        except httpx.HTTPError as error:
            print(f"retrying {remote}: {type(error).__name__}", file=sys.stderr)
            time.sleep(2**attempt)
    sys.exit(f"could not upload {local}")


def download(http: httpx.Client, remote: str, local: Path) -> None:
    local.parent.mkdir(parents=True, exist_ok=True)
    part = local.with_name(local.name + ".part")
    with http.stream("GET", storage_url(remote)) as response:
        response.raise_for_status()
        with part.open("wb") as f:
            for block in response.iter_bytes(1 << 20):
                f.write(block)
    part.rename(local)
    print(f"got {remote}", flush=True)


def sign(folder: str, hours: float) -> str:
    """Creates a URL with a directory token of Bunny in its path. Append `/file` to read a file in `folder`."""
    scope = f"/{remote_path(folder)}/"
    expires = int(time.time() + hours * 3600)
    text = f"{env('BUNNY_AUTH_PRIVATE_TOKEN')}{scope}{expires}token_path={scope}"
    token = (
        base64.urlsafe_b64encode(hashlib.sha256(text.encode()).digest())
        .decode()
        .rstrip("=")
    )
    signature = (
        f"bcdn_token={token}&token_path={quote(scope, safe='')}&expires={expires}"
    )
    return (
        f"https://{host('BUNNY_PULL_ENDPOINT')}/{signature}{quote(scope.rstrip('/'))}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("ls").add_argument("path", nargs="?", default="")
    put = commands.add_parser("put")
    put.add_argument("local", type=Path)
    put.add_argument("remote")
    get = commands.add_parser("get")
    get.add_argument("remote")
    get.add_argument("local", type=Path)
    signer = commands.add_parser("sign")
    signer.add_argument("folder")
    signer.add_argument("--hours", type=float, default=6)
    args = parser.parse_args()

    if args.command == "sign":
        print(sign(args.folder, args.hours))
        return
    with client() as http, ThreadPoolExecutor(8) as pool:
        if args.command == "ls":
            for item in listing(http, remote_path(args.path)):
                size = "folder" if item["IsDirectory"] else f"{item['Length']:,}"
                print(f"{size:>16}  {item['ObjectName']}")
        elif args.command == "put":
            remote = remote_path(args.remote)
            if args.local.is_dir():
                files = [p for p in sorted(args.local.rglob("*")) if p.is_file()]
                jobs = [
                    (p, f"{remote}/{p.relative_to(args.local).as_posix()}")
                    for p in files
                ]
            else:
                jobs = [(args.local, remote)]
            list(pool.map(lambda job: upload(http, *job), jobs))
        else:
            remote = remote_path(args.remote)
            files = (
                files_below(http, remote)
                if "." not in PurePosixPath(remote).name
                else []
            )
            jobs = [
                (path, args.local / Path(path).relative_to(remote)) for path, _ in files
            ] or [(remote, args.local)]
            list(pool.map(lambda job: download(http, *job), jobs))


if __name__ == "__main__":
    main()
