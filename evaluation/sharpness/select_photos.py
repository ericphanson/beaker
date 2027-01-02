# /// script
# requires-python = ">=3.12"
# dependencies = ["fastexcel", "httpx", "numpy", "opencv-python-headless", "pillow", "polars"]
# ///
"""Choose the photos on which the blur measure is evaluated, and write files.parquet.

    uv run select_photos.py choose FOLDER --birds species.parquet
    uv run fetch.py FOLDER --list FOLDER/candidates.parquet --not commons
    uv run select_photos.py finish FOLDER --packs PACKS

This is how the list was made. The sites change, so it finds other photos today: to work with the
photos of the evaluation, run fetch.py alone, which reads the committed list. What the sites answer
is kept in FOLDER/raw, so that a second run asks nothing twice.
"""

import argparse
import collections
import functools
import gzip
import hashlib
import io
import itertools
import json
import re
import struct
import tarfile
import time
import zipfile
from pathlib import Path

import cv2
import httpx
import numpy as np
import polars as pl
from PIL import ExifTags, Image

from fetch import AGENT, big_file, checksum, client, get, member, patient

cv2.setNumThreads(1)
PARTS = ("dev", "test1", "test2", "test3")
LIST = Path(__file__).parent / "files.parquet"
# By how many of 256 bits two copies of a photo differ at most.
COPY = 24
# And two photos of a series that show one bird in one place, but are not the same file twice.
ALIKE = range(11, 113)
# Photos uploaded to iNaturalist from 2026 on are test sets of other projects.
BEFORE = "2026"
OPEN = {"cc0", "cc-by", "cc-by-nc", "cc-by-sa", "cc-by-nc-sa"}


def number(*what) -> int:
    """The same number between 0 and 2^32 for the same words, everywhere."""
    text = "|".join(["beaker-sharpness", *map(str, what)])
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)


def person(name: str) -> str:
    """A photographer's name without what differs between sites."""
    return re.sub(r"[^\w]|_", "", name.lower())


def cached(path: Path, make):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = list(make())
        half = path.with_suffix(".part")
        with gzip.open(half, "wt") as f:
            f.writelines(json.dumps(row) + "\n" for row in rows)
        half.rename(path)
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f]


class Site:
    """One request at a time, `pause` seconds apart, and as long as the site asks when it is busy."""

    def __init__(self, url: str, pause: float):
        self.url, self.pause = url, pause
        self.client = httpx.Client(headers=AGENT, timeout=60)

    def ask(self, **parameters) -> dict:
        for _ in range(30):
            time.sleep(self.pause)
            try:
                answer = self.client.get(self.url, params=parameters)
            except httpx.TransportError:
                time.sleep(20)
                continue
            if answer.status_code == 200 and "error" not in answer.json():
                return answer.json()
            time.sleep(int(answer.headers.get("retry-after", 20)))
        raise SystemExit(f"{self.url} does not answer")


# --- iNaturalist: photographers who call their own photo blurry ------------------------------------

WORDS = """blurry|blurred|out of focus|not in focus|not sharp|fuzzy photo|camera shake|unscharf|
borrosa|borroso|desenfocada|flou|floue|sfocata|wazig|desfocada""".replace("\n", "")
BLURRY = re.compile(
    r"\b(blurr?y|blurred|out[- ]of[- ]focus|unsharp|camera shake|motion blur|fuzzy (?:photo|pic|image)|"
    r"not (?:very |quite |really |so |super )?(?:sharp(?![- ]shin)|in focus)|unscharf\w*|borros[ao]s?|"
    r"desenfocad[ao]s?|floue?s?|sfocat[ao]|wazig\w*|desfocad[ao]s?)\b",
    re.I,
)
# Something else is blurred, or another photo, or less than usual.
ELSE = re.compile(
    r"background|foreground|backdrop|video|(?:less|least|not|n't|isn't|without) (?:\w+ )?(?:blur|out of)|"
    r"(?:other|first|second|third|last|next|previous) (?:photo|pic|image|shot|one)|(?:one|some) of |"
    r"blurr(?:y|ed) (?:into|streak|malar|line|mark|border|edge|breast|spot|wing|vision)|photo \d",
    re.I,
)


def inat_words():
    site = Site("https://api.inaturalist.org/v1/observations", 1.2)
    seen = {}
    for word in WORDS.split("|"):
        below = {}
        while True:
            found = site.ask(
                taxon_id=3,
                photos="true",
                per_page=200,
                order_by="id",
                order="desc",
                search_on="description",
                q=word,
                photo_license=",".join(sorted(OPEN)),
                **below,
            )["results"]
            if not found:
                break
            below = {"id_below": found[-1]["id"]}
            for o in found:
                seen[o["id"]] = {
                    "id": o["id"],
                    "description": o["description"],
                    "observed_on": o["observed_on"],
                    "created_at": o["created_at"],
                    "user": o["user"]["id"],
                    "taxon": {"name": (o.get("taxon") or {}).get("name")},
                    "photos": [
                        {
                            "id": p["id"],
                            "url": p["url"],
                            "license": p["license_code"],
                            "dim": p.get("original_dimensions"),
                        }
                        for p in o["photos"]
                    ],
                }
    yield from seen.values()


def own_photo_is_blurry(o: dict) -> bool:
    text, photos = o["description"] or "", o["photos"]
    return (
        len(photos) == 1
        and photos[0]["license"] in OPEN
        and max((photos[0]["dim"] or {"width": 0}).values()) >= 800
        and o["created_at"] < BEFORE
        and len(text) <= 300
        and BLURRY.search(text) is not None
        and ELSE.search(text) is None
    )


def inat_photographers(blurry: list[dict]):
    """For each photographer the 30 bird observations before the blurry one: the same camera and hand."""
    site = Site("https://api.inaturalist.org/v2/observations", 1.1)
    for o in blurry:
        yield {
            "blurry": o,
            "before": site.ask(
                user_id=o["user"],
                taxon_id=3,
                photos="true",
                per_page=30,
                order_by="id",
                order="desc",
                id_below=o["id"],
                photo_license=",".join(sorted(OPEN)),
                fields="(id:!t,observed_on:!t,description:!t,user:(login:!t),taxon:(name:!t),"
                "photos:(id:!t,url:!t,license_code:!t,original_dimensions:(width:!t,height:!t)))",
            )["results"],
        }


def inat(web: httpx.Client, raw: Path, photographers: int):
    """A photo its photographer calls blurry, another by the same person, and pairs of one scene."""
    words = cached(raw / "inat-words.jsonl.gz", inat_words)
    first = {}
    for o in sorted(
        filter(own_photo_is_blurry, words), key=lambda o: number("inat", o["id"])
    ):
        first.setdefault(o["user"], o)
    chosen = sorted(first.values(), key=lambda o: number("inat user", o["user"]))
    chosen = chosen[:photographers]
    print(f"{len(words)} observations, {len(first)} photographers, {len(chosen)} taken")

    def row(o, photo, login, truth, pair=None):
        url = photo["url"]
        return {
            "source": "inat",
            "name": str(photo["id"]),
            "people": [login],
            "truth": truth,
            "pair": pair,
            "species": (o.get("taxon") or {}).get("name"),
            "license": photo.get("license") or photo["license_code"],
            "url": re.sub(r"/square\.", "/original.", url),
        }

    for entry in cached(
        raw / "inat-photographers.jsonl.gz", lambda: inat_photographers(chosen)
    ):
        blurry, before = entry["blurry"], entry["before"]
        if not before:
            continue
        login = before[0]["user"]["login"]
        yield row(blurry, blurry["photos"][0], login, "blurry")

        def usable(p):
            size = p.get("original_dimensions") or {}
            return (
                p["license_code"] in OPEN
                and max((n or 0 for n in size.values()), default=0) >= 800
            )

        before = [
            o | {"photos": [p for p in o["photos"] if usable(p)]}
            for o in before
            if o["observed_on"] != blurry["observed_on"]
            and not BLURRY.search(o["description"] or "")
        ]
        before.sort(key=lambda o: number("control", o["id"]))
        control = next((o for o in before if o["photos"]), None)
        if control:
            yield row(control, control["photos"][0], login, "not said")
        series = [o for o in before if o is not control and 2 <= len(o["photos"]) <= 8]
        found = ((o, most_alike(web, o["photos"], raw / "small")) for o in series[:9])
        for o, two in itertools.islice((pair for pair in found if pair[1]), 2):
            for photo in two:
                yield row(o, photo, login, None, f"inat-{o['id']}")


def most_alike(web: httpx.Client, photos: list[dict], small: Path) -> list[dict] | None:
    """The two photos of a series that are most alike. Any two are often of different birds."""
    small.mkdir(exist_ok=True)
    looks = []
    for photo in photos:
        path = small / f"{photo['id']}.jpg"
        if not path.exists():
            path.write_bytes(get(web, photo["url"].replace("/square.", "/small.")))
        looks.append(look(path.read_bytes(), cv2.IMREAD_GRAYSCALE))
    apart = {
        (i, j): int(np.bitwise_count(looks[i] ^ looks[j]).sum())
        for j in range(len(photos))
        for i in range(j)
    }
    i, j = min(apart, key=lambda k: (apart[k], k))
    return [photos[i], photos[j]] if apart[i, j] in ALIKE else None


# --- Wikimedia Commons: what reviewers of "Quality images candidates" say about birds ---------------

LINE = re.compile(
    r"^(?:File|Image):(.+?)\|\s*\{\{\s*[^|{}]*?(Promotion|Decline)\s*\|(.*)$", re.M
)
SIGNED = re.compile(
    r"\[\[:?(?:User|Benutzer|Utilisateur|Special|User talk)[^\]]*\]\]|\{\{[^}]*\}\}|<[^>]*>|"
    r"\d\d:\d\d, \d+ \w+ \d{4} \(UTC\)|--",
    re.I,
)
UNSHARP = re.compile(
    r"\bun-?sharp(?!en)|not? (?:\w+ ){0,3}(?:sharp\b|sharpness|in focus)|"
    r"n't (?:\w+ ){0,3}(?:sharp\b|sharpness|in focus)|"
    r"(?:lacks?|lacking|insufficient|poor|low|missing|bad|weak) (?:\w+ ){0,2}(?:sharpness|focus)|"
    r"sharpness (?:\w+ ){0,3}(?:not|insufficient|low|poor|missing|too|lacking)|"
    r"(?:out of|off|missed|wrong|outside) (?:the )?focus|\boof\b|"
    r"(?:motion|too|bit|slightly|very|is|are|somewhat|quite|partly|little) blur\w*|"
    r"blurr?y (?:bird|head|eye|subject|image)|"
    r"(?:too|bit|slightly|very|quite|little|rather) (?:too )?soft\b|not enough sharp|"
    r"(?:could|should) be sharper|unscharf|focus (?:is |was )?(?:\w+ )?(?:on|at) the (?!eye|head|bird)|"
    r"camera shake|shaken",
    re.I,
)
# The blur is not on the bird, or on a part of it that beaker does not judge.
BESIDE = re.compile(
    r"(?:background|foreground|branch|backdrop|bg|wings?|tail|legs?|feet|flower|leaves|grass|water)\b"
    r"[^.;,]{0,25}(?:blur|soft|unsharp|out of focus|not sharp|not in focus|oof)|"
    r"(?:blurr?y|blurred|unsharp|soft|out of focus|oof) (?:\w+ )?"
    r"(?:background|foreground|branch|bg|backdrop|wings?|tail|legs?|leaves|grass|bokeh)",
    re.I,
)
NOISY = re.compile(r"\bnois[ey]|grain", re.I)
SIZES = (1_900_000, 12_000_000)  # pixels at least, bytes at most
SHOT = ("camera", "iso", "focal", "aperture", "exposure")
# Photos of each kind: of one photographer, a few of whom have hundreds, and in all.
MOST = {
    "not sharp": (10, 1000),
    "noisy": (10, 1000),
    "good": (3, 480),
    "good, high ISO": (3, 120),
}


def commons() -> Site:
    # Without contact details the limit is ten requests a minute.
    return Site("https://commons.wikimedia.org/w/api.php", 6.2)


def everything(site: Site, **parameters):
    more = {}
    while True:
        answer = site.ask(format="json", formatversion=2, **parameters, **more)
        yield answer["query"]
        if "continue" not in answer:
            return
        more = answer["continue"]


def review_pages():
    site = commons()
    prefix = "Quality images candidates/Archives"
    found = everything(
        site,
        action="query",
        list="allpages",
        apnamespace=4,
        aplimit=500,
        apprefix=prefix,
    )
    titles = [page["title"] for query in found for page in query["allpages"]]
    for i in range(0, len(titles), 50):
        for query in everything(
            site,
            action="query",
            prop="revisions",
            rvprop="content",
            rvslots="main",
            titles="|".join(titles[i : i + 50]),
        ):
            for page in query["pages"]:
                if "revisions" in page:
                    text = page["revisions"][0]["slots"]["main"]["content"]
                    yield {"title": page["title"], "text": text}


def reviews(pages: list[dict], birds: set[str]) -> dict[str, dict]:
    """The last review of each photo with the scientific name of a bird."""
    found = {}
    for page in pages:
        for line in LINE.finditer(page["text"]):
            name = line[1].replace("_", " ").strip()
            # The bars inside links are not the one between nomination and review.
            body = re.sub(r"\[\[[^\]]*\]\]", lambda m: m[0].replace("|", " "), line[3])
            nomination, _, review = body.partition("|")
            names = re.findall(
                r"([A-Z][a-z]+[ _']+[a-z]{3,})\b", f"{name} {nomination}"
            )
            species = {re.sub(r"[ _']+", " ", n) for n in names} & birds
            if not species:
                continue
            text = " ".join(SIGNED.sub(" ", review).split())
            found[name] = {
                "species": min(species),
                "promoted": line[2] == "Promotion",
                "unsharp": UNSHARP.search(text) is not None,
                "beside": BESIDE.search(text) is not None,
                "noisy": NOISY.search(text) is not None,
            }
    return found


def ratio(value) -> float | None:
    """A number of the EXIF data, which may be a fraction such as 1/500 or a list."""
    if isinstance(value, list):
        value = next((v["value"] for v in value if v.get("name") == 0), None)
    try:
        over, _, under = str(value).partition("/")
        return float(over) / float(under or 1)
    except (ValueError, ZeroDivisionError):
        return None


def image_info(names: list[str]):
    site = commons()
    for i in range(0, len(names), 50):
        for query in everything(
            site,
            action="query",
            prop="imageinfo",
            iiprop="url|size|sha1|mime|user|metadata|extmetadata",
            iiurlwidth=330,
            iiextmetadatafilter="Artist|LicenseShortName",
            titles="|".join("File:" + n for n in names[i : i + 50]),
        ):
            asked = {n["to"]: n["from"] for n in query.get("normalized", [])}
            for page in query["pages"]:
                if "imageinfo" in page:
                    info = page["imageinfo"][0]
                    extra = info["extmetadata"]
                    shot = {tag["name"]: tag["value"] for tag in info["metadata"] or []}
                    title = asked.get(page["title"], page["title"])
                    yield {
                        "name": title.removeprefix("File:"),
                        "artist": re.sub(
                            r"<[^>]*>", " ", extra.get("Artist", {}).get("value", "")
                        ),
                        "license": extra.get("LicenseShortName", {}).get("value"),
                        **{k: info[k] for k in ("url", "size", "width", "height")},
                        **{
                            k: info.get(k) for k in ("mime", "user", "sha1", "thumburl")
                        },
                        "camera": shot.get("Model"),
                        "iso": ratio(shot.get("ISOSpeedRatings")),
                        "focal": ratio(shot.get("FocalLength")),
                        "aperture": ratio(shot.get("FNumber")),
                        "exposure": ratio(shot.get("ExposureTime")),
                    }


def verdict(review: dict) -> str | None:
    """What the reviewer says of the bird's sharpness, if that is clear."""
    if review["beside"] or review["promoted"] and review["unsharp"]:
        return None
    if review["promoted"]:
        return "good"
    if review["unsharp"]:
        return "not sharp"
    return "noisy" if review["noisy"] else None


def commons_birds(raw: Path, birds: set[str]):
    found = reviews(cached(raw / "commons-reviews.jsonl.gz", review_pages), birds)
    truths = {name: v for name, r in found.items() if (v := verdict(r))}
    print(f"{len(found)} reviews of birds: {collections.Counter(truths.values())}")
    for info in cached(raw / "commons-info.jsonl.gz", lambda: image_info([*truths])):
        name = info["name"]
        if (
            info["mime"] != "image/jpeg"
            or info["width"] * info["height"] < SIZES[0]
            or info["size"] > SIZES[1]
            or name not in truths
        ):
            continue
        truth = truths[name]
        # One in seventeen, too few to say anything about noise, so they are drawn apart.
        if truth == "good" and (info["iso"] or 0) >= 1600:
            truth = "good, high ISO"
        yield {
            "source": "commons",
            "name": hashlib.sha256(name.encode()).hexdigest()[:12],
            "people": [info["user"] or "", info["artist"]],
            "truth": truth,
            "noisy": found[name]["noisy"],
            "species": found[name]["species"],
            "license": info["license"],
            "url": info["url"].partition("?")[0],
            "thumb": info["thumburl"],
            "checksum": "sha1:" + info["sha1"],
            "bytes": info["size"],
            **{k: info[k] for k in ("width", "height", *SHOT)},
        }


# --- Photos of other things, with measurements or people's opinions of their blur -------------------

HUB = "https://huggingface.co/datasets/"
VIZWIZ = "https://vizwiz.cs.colorado.edu/"


def zip_index(web: httpx.Client, volumes: list[str]) -> dict[str, tuple[str, int, int]]:
    """Name: (volume, offset, packed size) of the files in a zip archive on a server."""
    last = volumes[-1]
    size = int(web.head(last).headers["content-length"])
    tail = get(web, last, Range=f"bytes={size - 70_000}-{size - 1}")
    end = struct.unpack("<4sHHHHIIH", tail[tail.rfind(b"PK\5\6") :][:22])
    length, start = end[5], end[6]
    if (wide := tail.rfind(b"PK\6\6")) >= 0:
        length, start = struct.unpack("<4sQHHIIQQQQ", tail[wide:][:56])[8:]
    directory = get(web, last, Range=f"bytes={start}-{start + length - 1}")
    found, at = {}, 0
    while directory[at : at + 4] == b"PK\1\2":
        head = struct.unpack("<4sHHHHHHIIIHHHHHII", directory[at : at + 46])
        packed, size, names, extras, notes, volume = head[8:14]
        offset, rest = head[16], directory[at + 46 :]
        name, extra = rest[:names].decode("utf8", "replace"), rest[names:][:extras]
        while extra:
            kind, length = struct.unpack("<HH", extra[:4])
            if kind == 1:
                # What does not fit in 32 bits, in this order
                large = list(
                    struct.unpack(f"<{length // 8}Q", extra[4:][: length // 8 * 8])
                )
                size, packed, offset = (
                    large.pop(0) if value == 2**32 - 1 else value
                    for value in (size, packed, offset)
                )
            extra = extra[4 + length :]
        if packed:
            found[name] = (volumes[volume], offset, packed)
        at += 46 + names + extras + notes
    return found


def spaq(web: httpx.Client, raw: Path, photos: int):
    """Phone photos whose sharpness people rated from 0 to 100. All with animals, and any others."""
    base = HUB + "IntMeGroup/IQA/resolve/main/"
    with zipfile.ZipFile(
        big_file(web, base + "Annotations-20230923T014400Z-001.zip", raw / "spaq.zip")
    ) as notes:

        def table(name):
            return pl.read_excel(notes.read(f"Annotations/{name}.xlsx"))

        rows = (
            table("MOS and Image attribute scores")
            .join(table("Scene category labels"), on="Image name")
            .join(table("EXIF_tags").select("Image name", "ISO"), on="Image name")
        )
    volumes = [f"{base}SPAQ.z{i:02}" for i in range(1, 7)] + [base + "SPAQ.zip"]
    index = zip_index(web, volumes)
    order = sorted(
        rows.iter_rows(named=True),
        key=lambda r: (r["Animal"] < 0.5, number("spaq", r["Image name"])),
    )
    for row in order[:photos]:
        name = row["Image name"]
        url, offset, packed = index[f"TestImage/{name}"]
        yield {
            "source": "spaq",
            "name": name.removesuffix(".jpg"),
            # Neighbours in the list may show the same scene.
            "people": [f"spaq {int(name.removesuffix('.jpg')) // 10}"],
            "truth": "animal" if row["Animal"] >= 0.5 else "other",
            "score": row["Sharpness"],
            "iso": ratio(row["ISO"]),
            "url": url,
            "offset": offset,
            "packed": packed,
            "member": name,
            "license": "research and education only",
        }


def bid(web: httpx.Client, raw: Path):
    """Real blur of four kinds, each photo graded by at least ten people."""
    url = HUB + "chaofengc/IQA-PyTorch-Datasets/resolve/main/BID.zip"
    index = zip_index(web, [url])
    grades = pl.read_excel(member(web, *index["BID/DatabaseGrades.xls"]))
    kinds = member(web, *index["BID/ImageDatabase/DatabaseClasses.m"]).decode()
    kinds = [int(k) for k in re.findall(r"\d+", kinds)]
    names = ["none", "out of focus", "simple motion", "complex motion", "other"]
    for row in grades.iter_rows(named=True):
        i = row["Image Number"]
        name = f"DatabaseImage{i:04}.JPG"
        archive, offset, packed = index[f"BID/ImageDatabase/{name}"]
        yield {
            "source": "bid",
            "name": f"{i:04}",
            "people": [f"bid {i // 10}"],
            "truth": names[kinds[i - 1] - 1],
            "score": row["Average Subjective Grade"],
            "url": archive,
            "offset": offset,
            "packed": packed,
            "member": name,
            "license": "not stated",
        }


def vizwiz(web: httpx.Client, photos: int):
    """Phone photos by blind people. The score is how many of five viewers called it blurred."""
    notes = get(web, VIZWIZ + "VizWiz_final/image_quality/annotations.zip")
    with zipfile.ZipFile(io.BytesIO(notes)) as notes:
        rows = [
            r
            for part in ("train", "val")
            for r in json.loads(notes.read(f"{part}.json"))
        ]
    rows.sort(key=lambda r: number("vizwiz", r["image"]))
    for row in rows[:photos]:
        name = row["image"]
        yield {
            "source": "vizwiz",
            "name": name.removesuffix(".jpg"),
            "people": [name],
            "score": row["flaws"]["BLR"],
            "url": VIZWIZ + "VizWiz_visualization_img/" + name,
            "license": "CC BY 4.0",
        }


def dpdd():
    """The same scene at f/4 and at f/22: defocus of a real lens."""
    for file in [
        f"{part}-0000{i}-of-00003" for part in ("val", "test") for i in range(3)
    ]:
        url = f"{HUB}JacobLinCool/DPDD/resolve/main/combined/{file}.parquet"
        shots = (
            pl.scan_parquet(url).select(pl.col("source").struct.field("path")).collect()
        )
        for i, shot in enumerate(shots["path"]):
            # The camera's number, such as 1P0A0894. Shots that follow each other may share a place.
            shot = shot.removesuffix(".png")
            for kind, truth in (("source", "defocused"), ("target", "in focus")):
                yield {
                    "source": "dpdd",
                    "name": f"{shot}-{kind}",
                    "people": [f"dpdd {int(shot[-4:]) // 40}"],
                    "truth": truth,
                    "pair": f"dpdd-{shot}",
                    "url": url,
                    "member": f"{i}/{kind}",
                    "license": "MIT",
                }


def realblur(web: httpx.Client, raw: Path, each: int):
    """The same view through a telephoto lens, shaken and not, by two cameras behind a mirror."""
    url = HUB + "rimchang/RealBlur/resolve/main/RealBlur-Tele.tar.gz"
    names = raw / "realblur.txt"
    if not names.exists():
        with tarfile.open(big_file(web, url, raw / "realblur.tar.gz")) as tar:
            names.write_text("\n".join(tar.getnames()))
    pattern = r"(RealBlur-J-Tele\w+/scene(\d+)/)blur/blur_(\d+)\.png"
    scenes = {}
    for name in names.read_text().split("\n"):
        if found := re.fullmatch(pattern, name):
            scenes.setdefault(found[2], []).append((int(found[3]), found[1]))
    for scene, shots in sorted(scenes.items()):
        shots.sort()
        for k in range(each):
            i, folder = shots[round(k * (len(shots) - 1) / (each - 1))]
            for kind, truth in (("blur", "shaken"), ("gt", "still")):
                yield {
                    "source": "realblur",
                    "name": f"{scene}-{i:02}-{kind}",
                    "people": [f"realblur {scene}"],
                    "truth": truth,
                    "pair": f"realblur-{scene}-{i:02}",
                    "url": url,
                    "member": f"{folder}{kind}/{kind}_{i}.png",
                    "license": "CC BY 4.0",
                }


# --- What a photo is ------------------------------------------------------------------------------


def look(data: bytes, how=cv2.IMREAD_REDUCED_GRAYSCALE_4) -> np.ndarray:
    """256 bits that two copies of a photo share, whatever their size and compression."""
    small = cv2.imdecode(np.frombuffer(data, np.uint8), how)
    if small is None:
        raise ValueError("not a photo")
    small = cv2.resize(small, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
    waves = cv2.dct(small)[:16, :16].ravel()
    return np.packbits(waves > np.median(waves))


def copies(a: np.ndarray, b: np.ndarray, bits: int = COPY) -> np.ndarray:
    """Pairs of rows of `a` and `b` that differ in at most `bits` of 256."""
    a, b = (x.reshape(len(x), 32).copy().view(np.uint64) for x in (a, b))
    found = []
    for i in range(0, len(a), 64):
        apart = np.bitwise_count(a[i : i + 64, None] ^ b[None]).sum(-1)
        found.append(np.argwhere(apart <= bits) + [i, 0])
    return np.concatenate(found) if found else np.empty((0, 2), int)


def looks_of_training(packs: Path, to: Path) -> np.ndarray:
    """The looks of the photos beaker's detector was trained and tested on (models/detector/training/pack.py)."""
    if not to.exists():
        looks = []
        for table in (packs / "train.parquet", packs / "test.parquet"):
            with table.with_suffix(".bin").open("rb") as f:
                for offset, size in pl.read_parquet(
                    table, columns=["offset", "size"]
                ).rows():
                    f.seek(offset)
                    looks.append(look(f.read(size)))
        np.save(to, np.stack(looks))
    return np.load(to)


# The luminance table of the JPEG standard, which programs scale by their "quality".
STANDARD = 3_688 / 64


def facts_of_thumbnails(rows: list[dict], folder: Path):
    """Commons hands out originals slowly. Its own data and a thumbnail say enough to choose."""
    folder.mkdir(exist_ok=True)
    with client() as web:
        for row in rows:
            path = folder / f"{row['name']}.jpg"
            if not path.exists():
                time.sleep(1)
                path.write_bytes(patient(web, row["thumb"], {}))
            yield {"look": look(path.read_bytes(), cv2.IMREAD_GRAYSCALE)}


def facts(path: Path) -> dict:
    data = path.read_bytes()
    with Image.open(path) as photo:
        tags = photo.getexif()
        shot = tags.get_ifd(ExifTags.IFD.Exif)
        tables = getattr(photo, "quantization", None)
        width, height = photo.size

    def value(tag):
        try:
            found = shot.get(tag)
            return float(found[0] if isinstance(found, tuple) else found)
        except (TypeError, ValueError, ZeroDivisionError, IndexError):
            return None

    quality = None
    if tables:
        scale = 100 * float(np.mean(tables[0])) / STANDARD
        quality = round(100 - scale / 2 if scale <= 100 else 5000 / scale)
    return {
        "checksum": checksum(path.parent.name, data),
        "bytes": len(data),
        "width": width,
        "height": height,
        "quality": quality,
        "camera": str(tags.get(ExifTags.Base.Model) or "").strip("\0 ") or None,
        "iso": value(ExifTags.Base.ISOSpeedRatings),
        "focal": value(ExifTags.Base.FocalLength),
        "aperture": value(ExifTags.Base.FNumber),
        "exposure": value(ExifTags.Base.ExposureTime),
        "look": look(data),
    }


# --- The list -------------------------------------------------------------------------------------

COLUMNS = {
    "id": pl.String,  # source and name
    "source": pl.String,
    "split": pl.String,
    "group": pl.String,  # a photographer, a scene or a place
    "pair": pl.String,  # two photos of one bird or scene
    "truth": pl.String,
    "score": pl.Float64,  # people's opinion: spaq sharpness, bid grade, vizwiz votes for blur
    "noisy": pl.Boolean,  # the reviewer complains of noise
    "species": pl.String,
    "license": pl.String,
    "path": pl.String,
    "url": pl.String,
    "member": pl.String,
    "offset": pl.Int64,
    "packed": pl.Int64,
    "checksum": pl.String,
    "bytes": pl.Int64,
    "width": pl.Int64,
    "height": pl.Int64,
    "quality": pl.Int64,  # of the JPEG
    "camera": pl.String,
    "iso": pl.Float64,
    "focal": pl.Float64,
    "aperture": pl.Float64,
    "exposure": pl.Float64,
}


def groups(rows: list[dict]) -> list[str]:
    """The same group for all names that one photographer has, on both sites."""
    leader = {}

    def find(name):
        while leader.setdefault(name, name) != name:
            name = leader[name]
        return name

    for row in rows:
        names = [n for n in map(person, row["people"]) if n] or [row["url"]]
        for name in names:
            leader[find(name)] = find(names[0])
        row["people"] = names
    return [f"{number('group', find(row['people'][0])):08x}" for row in rows]


@functools.cache
def earlier(column: str, key: str = "id") -> dict:
    """From the last list. A photographer whose photos were seen must not move to a sealed part."""
    return (
        dict(pl.read_parquet(LIST).select(key, column).rows()) if LIST.exists() else {}
    )


def choose(options):
    raw = options.folder / "raw"
    birds = set(pl.read_parquet(options.birds)["scientific"])
    with client() as web:
        rows = [
            *inat(web, raw, 1100),
            *commons_birds(raw, birds),
            *spaq(web, raw, 330),
            *bid(web, raw),
            *vizwiz(web, 800),
            *dpdd(),
            *realblur(web, raw, 8),
        ]
    for row, group in zip(rows, groups(rows)):
        row["group"] = group
        row["id"] = f"{row['source']}-{row['name']}"
        ending = (row.get("member") or row["url"]).rsplit(".", 1)[-1].lower()
        ending = "png" if row["source"] in ("dpdd", "realblur") else ending
        row["path"] = f"unsorted/{row['source']}/{row['name']}.{ending}"
    counts, kept = collections.Counter(), []
    for row in sorted(rows, key=lambda r: number("order", r["id"])):
        truth = row.get("truth")
        if row["source"] == "commons":
            each, total = MOST[truth]
            if counts[truth, row["group"]] == each or counts[truth] == total:
                continue
            counts.update([truth, (truth, row["group"])])
        kept.append(row)
    for row in kept:
        row["path"] = earlier("path").get(row["id"], row["path"])
    table = pl.DataFrame(kept, schema=COLUMNS | {"thumb": pl.String}, strict=False)
    table = table.unique("id", maintain_order=True)
    table.write_parquet(options.folder / "candidates.parquet")
    print(
        table.group_by("source", "truth")
        .agg(
            pl.len(),
            pl.col("group").n_unique().alias("groups"),
            pl.col("bytes").sum() / 1e9,
        )
        .sort("source", "truth")
    )


def finish(options):
    """Drop copies, share the groups out among the parts, and move the photos to their part."""
    table = pl.read_parquet(options.folder / "candidates.parquet")
    usable = []
    chosen = list(table.iter_rows(named=True))
    reviewed = [
        r | {"name": r["path"].rsplit("/")[-1].split(".")[0]}
        for r in chosen
        if r["thumb"]
    ]
    for row, found in zip(
        reviewed, facts_of_thumbnails(reviewed, options.folder / "raw/thumbs")
    ):
        usable.append(row | found)
    for row in chosen:
        if row["thumb"] is None:
            try:
                found = facts(options.folder / row["path"])
            except (OSError, ValueError) as problem:
                print(row["id"], problem)
                continue
            usable.append(row | {k: v for k, v in found.items() if v is not None})
    print(f"{len(table)} chosen, {len(usable)} usable")
    looks = np.stack([row.pop("look") for row in usable])

    known = {
        i
        for i, _ in copies(
            looks,
            looks_of_training(options.packs, options.folder / "raw/training-looks.npy"),
        )
    }
    print(f"{len(known)} are like a photo beaker was trained or tested on")
    same = {}
    for i, j in copies(looks, looks):
        a, b = usable[i], usable[j]
        if i < j and (a["group"] != b["group"] or a["checksum"] == b["checksum"]):
            same[int(j)] = int(i)
    print(f"{len(same)} are like a photo of another group, or the same file")
    dropped = known | set(same)
    lost = {usable[i]["pair"] for i in dropped} - {None}
    rows = [
        r for i, r in enumerate(usable) if i not in dropped and r["pair"] not in lost
    ]
    # A pair of which one photo could not be downloaded is no pair.
    pairs = collections.Counter(r["pair"] for r in rows)
    rows = [r for r in rows if r["pair"] is None or pairs[r["pair"]] == 2]

    # Group after group, in the order of a hash, goes to the part that has the fewest photos like its own.
    members = collections.defaultdict(list)
    for row in rows:
        members[row["group"]].append(row)
    have = {part: collections.Counter() for part in PARTS}
    for group in sorted(members, key=lambda g: number("part", g)):
        kinds = collections.Counter((r["source"], r["truth"]) for r in members[group])
        kind = max(kinds, key=lambda k: (kinds[k], str(k)))
        # number() breaks ties, so that no part is always the first.
        part = earlier("split", "group").get(group) or min(
            PARTS, key=lambda p: (have[p][kind], number(group, p))
        )
        have[part] += kinds
        for row in members[group]:
            row["split"] = part
            old = options.folder / row["path"]
            row["path"] = row["path"].replace("unsorted", part)
            new = options.folder / row["path"]
            new.parent.mkdir(parents=True, exist_ok=True)
            if old.exists():
                old.rename(new)
    rows = [{name: row[name] for name in COLUMNS} for row in rows]
    table = pl.DataFrame(rows, schema=COLUMNS, strict=False).sort("id")
    table.write_parquet(LIST, compression_level=19)
    print(table.group_by("source", "split").len().sort("source", "split"))


def main():
    arguments = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    arguments.add_argument("step", choices=["choose", "finish"])
    arguments.add_argument("folder", type=Path, help="where fetch.py puts the photos")
    arguments.add_argument(
        "--birds", type=Path, help="table of bird species, column `scientific`"
    )
    arguments.add_argument(
        "--packs", type=Path, help="folder with the detector's training data"
    )
    options = arguments.parse_args()
    {"choose": choose, "finish": finish}[options.step](options)


if __name__ == "__main__":
    main()
