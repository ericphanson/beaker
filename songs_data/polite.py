"""HTTP with a cache on disk and at most one request per second and host."""

import hashlib
import json
import time
from pathlib import Path
from urllib.parse import urlsplit

import httpx

AGENT = "beaker-songs-research/0.1"
PAUSE = 1.1
# Wikimedia answers with 429 and a wait of ten minutes after about ten files in a row, if the user agent has no address.
PAUSES = {"upload.wikimedia.org": 20}


class Polite:
    def __init__(self, cache: Path):
        self.cache = cache
        self.last: dict[str, float] = {}
        self.http = httpx.Client(
            headers={"User-Agent": AGENT}, timeout=120, follow_redirects=True
        )

    def get(
        self,
        url: str,
        params: dict | None = None,
        suffix: str = ".json",
        tries: int = 6,
    ) -> Path:
        """The answer as a file, which is downloaded only once."""
        full = str(httpx.URL(url, params=params) if params else httpx.URL(url))
        host = urlsplit(full).hostname or "other"
        file = (
            self.cache
            / host
            / (hashlib.sha256(full.encode()).hexdigest()[:24] + suffix)
        )
        if file.exists():
            return file
        file.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(tries):
            time.sleep(
                max(
                    0.0,
                    self.last.get(host, 0) + PAUSES.get(host, PAUSE) - time.monotonic(),
                )
            )
            try:
                answer = self.http.get(full)
            except httpx.TransportError:
                answer = None
            self.last[host] = time.monotonic()
            if answer is not None and answer.status_code == 200:
                partial = file.with_name(file.name + ".part")
                partial.write_bytes(answer.content)
                partial.rename(file)
                return file
            if answer is not None and answer.status_code not in (
                429,
                500,
                502,
                503,
                504,
            ):
                raise RuntimeError(f"{answer.status_code} for {full}")
            if attempt + 1 == tries:
                break
            wait = answer.headers.get("retry-after", "") if answer is not None else ""
            seconds = int(wait) if wait.isdigit() else 15 * 2**attempt
            print(
                f"{host}: {answer.status_code if answer is not None else 'no answer'}, waiting {seconds} s",
                flush=True,
            )
            time.sleep(seconds)
        raise RuntimeError(f"no answer from {full}")

    def json(self, url: str, params: dict | None = None) -> dict:
        file = self.get(url, params)
        try:
            return json.loads(file.read_bytes())
        except ValueError:
            file.unlink()
            raise
