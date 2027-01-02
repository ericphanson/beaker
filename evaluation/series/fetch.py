# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pillow", "polars"]
# ///
"""The photos that beaker's rules about series are evaluated on.

    uv run evaluation/series/fetch.py photos DIR [--part dev]   get the photos listed in files.parquet
    uv run evaluation/series/fetch.py counts                    make-up of the parts
    uv run evaluation/series/fetch.py trained PACK ROWS COCO    listed photos that the detector learned from
    uv run evaluation/series/fetch.py known DIR INFO PAGES      people whose photos chose a rule elsewhere

How the list was made, in this order:

    list DIR              crawl the sources (hours: Commons allows 10 requests a minute)
    choose DIR            pick series, download them, drop copies, split, write files.parquet
                          (--known FILE: a parquet with `dhash` of the photos beaker was trained on)

Photos land in DIR/photos/<part>/<source>/<set>/, one folder per outing, as beaker would get them. Those
that come without a capture time in the file get it, and the zoom if known, from the source's own record.
"""

import argparse
import csv
import datetime as dt
import gzip
import hashlib
import io
import json
import re
import struct
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

import numpy as np
import polars as pl
from PIL import Image
from PIL.TiffImagePlugin import IFDRational

LIST = Path(__file__).with_name("files.parquet")
AGENT = {"User-Agent": "beaker-tools/0.1"}
# Commons hands originals to a robot only now and then, but keeps copies ready in these widths.
COPIES = [3840, 1920, 1280]
SOURCES = ["flickr", "pairs", "commons", "framing", "archive", "zebras"]
PARTS = ["dev", "test-1", "test-2", "test-3"]
SEED = "beaker-series-1"
# Hashes of 256 bits that differ in no more than this are copies of one photo. Of 671 photos within 48
# bits of a training photo, 4 were copies on closer comparison, all of them within 8.
SAME = 8
# Two copies that the hash missed, at 13 and 18 bits: `trained` finds them by their numbers on Flickr.
TRAINED_ON = {"flickr-5218507714", "flickr-9655589717"}
Image.MAX_IMAGE_PIXELS = None

ALBUMS = "https://huggingface.co/datasets/thaoshibe/YFCC100M-Albums/resolve/main/"
COMMONS = "https://commons.wikimedia.org/w/api.php"
ZEBRAS = "https://storage.googleapis.com/public-datasets-lila/wild-me/gzgc.coco.tar.gz"
# One item of the photographer who put whole bursts on the Internet Archive.
BURST = "dsc-8872_american-goldfinch"

# Items looked at while the source was judged. They are in no part.
SEEN = """
621-6124_just-a-mallard
curiousdove-dsc0423
dsc-0122_why-hello-there
dsc-0188_dandelion-gosling
dsc-0355_a-delightful-visitor
dsc-0568_tree-dissection
dsc-0901_ducky
dsc-0934_sharing
dsc-1385_the-grackle
dsc-1950_wintertime-feast
dsc-2464_quartet-of-noise
dsc-2503_spring-is-here
dsc-2680_spring-in-snow
dsc-2881_pine-sparrow
dsc-2892_a-little-melancholy
dsc-2897_four-vancouver-seagull-photos-2024
dsc-3241_playing-in-the-snow
dsc-3470_feeding-time
dsc-4191_huh-whos-back-there
dsc-4396_morning-chickadee
dsc-8553_inquisitive-robin
dsc-9070_i-chickadee
dsc5631_robin-reflections
""".split()

BIRD = re.compile(
    r"\b(birds?|birding|birdwatching|heron|egret|ducks?|mallard|geese|goose|swans?|gulls?|seagulls?"
    r"|eagle|hawk|falcon|kestrel|osprey|owl|robin|sparrow|finch|warbler|woodpecker|hummingbird"
    r"|kingfisher|cormorant|pelican|flamingos?|storks?|cranes?|plover|sandpiper|ibis|grebe|coot"
    r"|moorhen|parrots?|penguins?|puffins?|vultures?|vogel|vögel|oiseaux?|aves?|pájaros?|uccell[io]"
    r"|鳥|птица)\b",
    re.I,
)
# What of these is not also the name of a team, a street, a hotel or a machine.
SURE = re.compile(
    r"\b(birds?|birding|birdwatching|birdlife|herons?|egrets?|mallards?|geese|goslings?|ducks"
    r"|ducklings?|swans?|cygnets?|gulls?|seagulls?|kestrels?|ospreys?|owls?|sparrows?|warblers?"
    r"|woodpeckers?|hummingbirds?|kingfishers?|cormorants?|pelicans|flamingos|storks?|plovers?"
    r"|sandpipers?|grebes?|coots?|moorhens?|parrots|penguins|puffins?|vultures?|raptors?|terns?"
    r"|starlings?|blackbirds?|bluebirds?|chickadees?|buzzards?|bald eagles?|golden eagles?"
    r"|red.tailed hawks?|aves|oiseaux?|vögel|pájaros?|uccelli?)\b|鳥|птица",
    re.I,
)
SCANNER = re.compile(r"scan|noritsu|epson|\bSP-\d{4}|SLP1000|d-lab", re.I)
UNSURE = re.compile(r"\b(football|hockey|baseball|basketball|skating|rubber)\b", re.I)
# For the Archive, whose photographer also shoots skateboards. All 20 items looked at show a bird.
BURST_BIRD = re.compile(
    r"\b(birds?|goldfinch|heron|ducks?|duckling|mallards?|gulls?|seagulls?|robins?|hawks?|eagles?"
    r"|owls?|sparrows?|warblers?|woodpeckers?|chickadees?|swans?|goose|geese|goslings?|kingfishers?"
    r"|egrets?|finch|finches|blue ?jays?|cardinals?|grackles?|starlings?|doves?|pigeons?"
    r"|nuthatch(?:es)?|terns?|mergansers?|cormorants?|crows?|wrens?|kinglets?|blackbirds?|peacocks?"
    r"|flamingos?|penguins?|turkeys?|flicker|vireo|catbird|thrush|swallows?|sandpiper|killdeer"
    r"|falcon|osprey|vulture|teal|bufflehead|goldeneye|loon|grebe|coot|hummingbird|junco|waxwing"
    r"|mockingbird|kestrel)\b",
    re.I,
)
# The number at the end of a title that is a camera's file name.
NUMBER = re.compile(
    r"(?:^|[\s_\-(])_?(?:[A-Z0-9]{2,4})?[ _-]?(\d{4,7})(?:\.\w{3,4})?\)?$", re.I
)


def key(*what):
    return hashlib.sha256(":".join([SEED, *map(str, what)]).encode()).hexdigest()


def get(url, span=None, tries=5):
    headers = AGENT | ({"Range": f"bytes={span[0]}-{span[1] - 1}"} if span else {})
    for wait in range(tries):
        try:
            with urllib.request.urlopen(
                urllib.request.Request(url, headers=headers), timeout=90
            ) as reply:
                if span and reply.status != 206:
                    raise OSError("no byte ranges")
                return reply.read()
        except urllib.error.HTTPError as error:
            if error.code in (401, 403, 404, 410):
                raise
            time.sleep(int(error.headers.get("retry-after") or 15 * (wait + 1)))
        except OSError:
            time.sleep(10 * (wait + 1))
    raise OSError(f"cannot fetch {url}")


def text(value):
    return urllib.parse.unquote_plus(value or "").strip()


def words(photo):
    return text(photo["title"]) + " " + text(photo["usertags"]).replace(",", " ")


# ── Listing ──────────────────────────────────────────────────


def list_flickr(meta):
    """Of every user, the photos with a bird word and what was taken within 10 minutes of one."""
    csv.field_size_limit(10**9)
    users = csv.DictReader(io.StringIO(get(ALBUMS + "users.csv").decode()))
    paths = sorted({p for user in users for p in user["csv_paths"].split(";")})
    keep = "photoid uid datetaken dateuploaded capturedevice title usertags licenseurl"
    keep += " serverid secret"

    def near(path):
        table = get(ALBUMS + path).decode("utf8", "replace").replace("\0", "")
        photos = []
        for photo in csv.DictReader(io.StringIO(table)):
            try:
                taken = dt.datetime.fromisoformat(photo["datetaken"][:19]).timestamp()
            except (ValueError, TypeError):
                continue
            if photo["marker"] == "0":
                photos.append((taken, bool(BIRD.search(words(photo))), photo))
        birds = np.array(sorted(t for t, bird, _ in photos if bird) or [np.inf])
        return [
            {k: photo[k] for k in keep.split()} | {"bird": bird}
            for taken, bird, photo in sorted(photos, key=lambda p: p[0])
            if np.abs(birds - taken).min() <= 600
        ]

    with (
        gzip.open(meta / "near-birds.jsonl.gz", "wt") as out,
        ThreadPoolExecutor(3) as pool,
    ):
        for photos in pool.map(near, paths):
            out.writelines(json.dumps(photo) + "\n" for photo in photos)


def commons(last=[0.0], **query):  # noqa: B006 - remembers the time of the last request
    data = urllib.parse.urlencode(
        query | {"action": "query", "format": "json", "formatversion": 2, "maxlag": 5}
    ).encode()
    while True:
        time.sleep(max(0.0, last[0] + 6.3 - time.time()))
        last[0] = time.time()
        try:
            request = urllib.request.Request(COMMONS, data=data, headers=AGENT)
            with urllib.request.urlopen(request, timeout=180) as reply:
                answer = json.load(reply)
            if "error" not in answer:
                return answer
            time.sleep(8)
        except urllib.error.HTTPError as error:
            time.sleep(int(error.headers.get("retry-after") or 30) + 2)
        except OSError:
            time.sleep(15)


def commons_record(title, info):
    wanted = "DateTimeOriginal SubSecTimeOriginal FocalLength Model Orientation Rating".split()
    exif = {
        m["name"]: m["value"] for m in info.get("metadata") or [] if m["name"] in wanted
    }
    same = {k: info.get(k) for k in "user width height sha1 url mime".split()}
    return same | {
        "title": title,
        "uploaded": info["timestamp"],
        "bytes": info["size"],
        "exif": exif,
    }


def list_commons(meta):
    """Bird pictures that people marked as good, then what their photographers uploaded around them."""
    props = "user|timestamp|size|url|sha1|metadata|mime"
    uploads = defaultdict(set)
    with open(meta / "marks.jsonl", "w") as out:
        for mark, search in [
            ("FP", 'deepcategory:"Featured pictures of birds"'),
            ("VI", 'deepcategory:"Valued images of birds"'),
            # Two halves, because a search ends after 10,000 results.
            ("QI", 'deepcategory:"Quality images of birds" filew:<4000'),
            ("QI", 'deepcategory:"Quality images of birds" filew:>3999'),
        ]:
            ask = dict(
                generator="search", gsrnamespace=6, gsrlimit=500, gsrsearch=search
            )
            ask |= dict(prop="imageinfo", iiprop=props)
            more = {}
            while more is not None:
                answer = commons(**ask, **more)
                for page in answer.get("query", {}).get("pages", []):
                    for info in page.get("imageinfo", []):
                        record = commons_record(page["title"], info) | {"mark": mark}
                        out.write(json.dumps(record) + "\n")
                        if "bot" not in record["user"].lower():
                            uploads[record["user"]].add(record["uploaded"])
                more = answer.get("continue")
    margin = dt.timedelta(hours=12)
    place = {}
    with open(meta / "near.jsonl", "a") as out:
        users = sorted(uploads, key=lambda u: hashlib.sha256(u.encode()).hexdigest())
        while (
            users
        ):  # one request for each in turn, so that it can be stopped at any time
            left = []
            for user in users:
                times = sorted(dt.datetime.fromisoformat(t[:19]) for t in uploads[user])
                at = place.get(user, dt.datetime.min)
                times = [t for t in times if t + margin > at]
                if not times:
                    continue
                start = max(at, times[0] - margin)
                answer = commons(
                    list="allimages",
                    aisort="timestamp",
                    aiuser=user,
                    aistart=start.isoformat() + "Z",
                    ailimit=500,
                    aiprop=props,
                )
                for info in answer["query"]["allimages"]:
                    out.write(json.dumps(commons_record(info["title"], info)) + "\n")
                    start = max(
                        start, dt.datetime.fromisoformat(info["timestamp"][:19])
                    )
                if "continue" in answer:
                    place[user] = start + dt.timedelta(seconds=1)
                    left.append(user)
            users = left


def list_archive(meta):
    """Every item of the one photographer: raw files, the finished picture and its settings."""
    creator = json.loads(get(f"https://archive.org/metadata/{BURST}"))["metadata"][
        "creator"
    ]
    query = {
        "q": f'creator:"{creator}" AND mediatype:image',
        "rows": 5000,
        "output": "json",
        "fl[]": "identifier",
    }
    found = get(
        "https://archive.org/advancedsearch.php?" + urllib.parse.urlencode(query)
    )
    for item in json.loads(found)["response"]["docs"]:
        path = meta / f"{item['identifier']}.json"
        if not path.exists():
            path.write_bytes(get(f"https://archive.org/metadata/{item['identifier']}"))
            time.sleep(0.6)


def list_zebras(meta):
    with urllib.request.urlopen(urllib.request.Request(ZEBRAS, headers=AGENT)) as reply:
        for member in (archive := tarfile.open(fileobj=reply, mode="r|gz")):
            if member.name.endswith("instances_train2020.json"):
                (meta / "zebras.json").write_bytes(archive.extractfile(member).read())
                return


# ── Choosing series ──────────────────────────────────────────


def runs(photos, linked):
    out = [[photos[0]]]
    for before, photo in zip(photos, photos[1:]):
        if linked(before, photo):
            out[-1].append(photo)
        else:
            out.append([photo])
    return out


def pick(series, most):
    """At most `most` photos of each photographer, series in an order that nobody chose."""
    used = Counter()
    for one in sorted(series, key=lambda s: key(s[0]["set"])):
        if used[one[0]["who"]] + len(one) <= most or not used[one[0]["who"]]:
            used[one[0]["who"]] += len(one)
            yield one


def was_timed(photo):
    """Whether the time is that of the shot. Flickr fills a missing one with the time of upload, by
    Pacific or universal clocks, and a scanner gives the time of the scan."""
    if "dateuploaded" not in photo or SCANNER.search(text(photo["capturedevice"])):
        return False
    uploaded = dt.datetime.fromtimestamp(int(photo["dateuploaded"]), dt.timezone.utc)
    behind = (uploaded.replace(tzinfo=None) - photo["t"]).total_seconds()
    return all(abs(behind - hours * 3600) > 10 for hours in (0, 7, 8))


def choose_flickr(meta):
    """Two kinds. `flickr`: stretches in which the camera's numbers have no gap, so no shot was left out;
    every photo within 10 minutes of the one before. `pairs`: of each further person, two uploads in a
    row, 1 to 5 s apart; something between them may be missing. Flickr gives no more than 1024 pixels to
    those without an account, and removes the EXIF block."""
    by = defaultdict(dict)
    for path in sorted(meta.glob("near-birds*.jsonl.gz")):
        with gzip.open(path, "rt") as lines:
            for photo in map(json.loads, lines):
                number = NUMBER.search(text(photo["title"]))
                photo["number"] = int(number[1]) if number else None
                photo["t"] = dt.datetime.fromisoformat(photo["datetaken"][:19])
                about = words(photo)
                photo["bird"] = bool(SURE.search(about)) and not UNSURE.search(about)
                if was_timed(photo):
                    by[photo["uid"], photo["capturedevice"]][photo["photoid"]] = photo

    def row(photo, source, name):
        where = f"{photo['serverid']}/{photo['photoid']}_{photo['secret']}_b.jpg"
        return {
            "id": f"flickr-{photo['photoid']}",
            "source": source,
            "set": name,
            "who": key("flickr", photo["uid"])[:12],
            "url": f"https://live.staticflickr.com/{where}",
            "page": f"https://www.flickr.com/photo.gne?id={photo['photoid']}",
            "licence": f"CC {photo['licenseurl'].split('/')[-3].upper()} 2.0",
            "taken": photo["t"].isoformat(),
            "camera": text(photo["capturedevice"]),
            "bird_word": photo["bird"],
        }

    def seconds(a, b):
        return (b["t"] - a["t"]).total_seconds()

    def unbroken(a, b):
        return b["number"] == a["number"] + 1 and seconds(a, b) <= 600

    stretches, pairs = [], []
    for (_, camera), photos in by.items():
        photos = sorted(
            photos.values(), key=lambda p: (p["t"], p["number"] or 0, p["photoid"])
        )
        numbered = [p for p in photos if p["number"] is not None]
        for run in runs(numbered, unbroken) if numbered else []:
            # Many equal times were not set by a camera.
            enough = len({p["t"] for p in run}) > len(run) / 3
            if len(run) >= 3 and enough and any(p["bird"] for p in run):
                name = key("flickr", run[0]["photoid"])[:12]
                stretches.append([row(p, "flickr", name) for p in run[:16]])
        for a, b in zip(photos, photos[1:]):
            if camera and a["bird"] and b["bird"] and 1 <= seconds(a, b) <= 5:
                name = key("pairs", a["photoid"])[:12]
                pairs.append([row(p, "pairs", name) for p in (a, b)])
    stretches = list(pick(stretches, 16))
    known = {s[0]["who"] for s in stretches}
    pairs = pick([s for s in pairs if s[0]["who"] not in known], 2)
    return stretches + list(pairs)[:1600]


def read_commons(meta):
    """What each uploader took with each camera, in order, and which of it people marked."""
    marks, photos = defaultdict(set), {}
    for name in ("near.jsonl", "marks.jsonl"):
        with open(meta / name) as lines:
            for photo in map(json.loads, lines):
                if "mark" in photo:
                    marks[photo["sha1"]].add(photo["mark"])
                try:
                    when = photo["exif"]["DateTimeOriginal"][:19]
                    photo["t"] = dt.datetime.strptime(when, "%Y:%m:%d %H:%M:%S")
                except (KeyError, TypeError, ValueError):
                    continue
                if photo["mime"] == "image/jpeg" and "bot" not in photo["user"].lower():
                    photos[photo["sha1"]] = photo
    by = defaultdict(list)
    for photo in photos.values():
        exif = photo["exif"]
        photo["subsec"] = str(exif.get("SubSecTimeOriginal") or "").strip()
        zoom = re.match(r"([1-9]\d*)/([1-9]\d*)$", str(exif.get("FocalLength")))
        photo["focal_mm"] = int(zoom[1]) / int(zoom[2]) if zoom else None
        if photo["subsec"].isdigit():
            photo["t"] += dt.timedelta(seconds=float("0." + photo["subsec"]))
        photo["tall"] = photo["height"] > photo["width"]  # Commons turns it upright
        by[photo["user"], exif.get("Model")].append(photo)
    for mine in by.values():
        mine.sort(key=lambda p: (p["t"], p["title"]))
    return by, marks


def copy_width(photos):
    """The widest copy that Commons keeps ready of each of these photos."""
    narrowest = min(p["width"] for p in photos)
    return next((wide for wide in COPIES if wide < narrowest), None)


def framing_changes(before, photo):
    """Whether the zoom or the way the camera was held changed between two shots; `None` if either is
    cropped, as an odd shape or a differing size tells."""
    zooms = before["focal_mm"], photo["focal_mm"]
    if all(zooms) and abs(zooms[0] - zooms[1]) > 0.1 * max(zooms):
        return True
    sides = [sorted((p["width"], p["height"])) for p in (before, photo)]
    shape = sides[0][1] / sides[0][0]
    whole = sides[0] == sides[1] and min(abs(shape - 3 / 2), abs(shape - 4 / 3)) < 0.01
    return before["tall"] != photo["tall"] if whole else None


def choose_commons(meta):
    """Two kinds. `commons`: shots at most 30 s apart by one uploader and camera, of which people marked
    some and not others. `framing`: two shots in a row, at most 5 s apart, between which the zoom changed
    or the camera turned; of anything, not only birds."""
    by, marks = read_commons(meta)

    def row(photo, source, name, wide):
        user, sha1 = photo["user"], photo["sha1"]
        subsec = "." + photo["subsec"] if photo["subsec"].isdigit() else ""
        taken = photo["t"].replace(microsecond=0).isoformat() + subsec
        return {
            "id": f"{source}-{sha1[:16]}",  # by which its file is found again
            "source": source,
            "set": name,
            "who": key("commons", user)[:12],
            "taken": taken,
            "camera": photo["exif"].get("Model"),
            "focal_mm": photo["focal_mm"],
            "kept": bool(marks.get(sha1)) if source == "commons" else None,
            "marks": "+".join(sorted(marks.get(sha1, []))),
            "sha1": sha1,
            "copy_width": wide,
            "title": photo["title"],
        }

    def near(seconds):
        return lambda a, b: (b["t"] - a["t"]).total_seconds() <= seconds

    marked, framing = [], []
    for mine in by.values():
        for run in runs(mine, near(30)):
            good = sum(bool(marks.get(p["sha1"])) for p in run)
            if 0 < good < len(run) <= 12 and (wide := copy_width(run)):
                name = key("commons", run[0]["sha1"])[:12]
                marked.append([row(p, "commons", name, wide) for p in run])
        for pair in zip(mine, mine[1:]):
            if near(5)(*pair) and copy_width(pair) and framing_changes(*pair):
                name = key("framing", pair[0]["sha1"])[:12]
                framing.append([row(p, "framing", name, COPIES[-1]) for p in pair])
    # No photo twice.
    used, pairs = {p["sha1"] for one in marked for p in one}, []
    for pair in sorted(framing, key=lambda s: key(s[0]["set"])):
        if not used & (new := {p["sha1"] for p in pair}):
            used |= new
            pairs.append(pair)
    chosen = [*pick(marked, 16), *pick(pairs, 8)]
    credit([p for one in chosen for p in one])
    return chosen


def credit(photos):
    """Adds page, licence and who took it, which matters more than who uploaded it."""
    titles = {p["title"]: p for p in photos}
    for k in range(0, len(titles), 50):
        answer = commons(
            titles="|".join(list(titles)[k : k + 50]),
            prop="imageinfo",
            iiprop="extmetadata",
            iiextmetadatafilter="Artist|LicenseShortName",
        )
        for page in answer["query"]["pages"]:
            info = (page.get("imageinfo") or [{}])[0].get("extmetadata") or {}
            photo = titles[page["title"]]
            # Not the address, because file names hold the names of people.
            photo["page"] = f"https://commons.wikimedia.org/?curid={page.get('pageid')}"
            photo["licence"] = info.get("LicenseShortName", {}).get("value")
            artist = re.sub(r"<[^>]*>", "", info.get("Artist", {}).get("value", ""))
            if artist.strip() and "unknown" not in artist.lower():
                photo["artist"] = key("commons", artist.strip().lower())[:12]


def choose_archive(meta):
    """Whole bursts of birds as raw files. The one that has settings (.xmp) or a finished picture of the
    same name is the shot that the photographer kept."""
    out, used = [], set()
    for path in sorted(meta.glob("*.json")):
        item = json.loads(path.read_text())
        about = item.get("metadata", {})
        said = " ".join(str(about.get(k)) for k in ("title", "description", "subject"))
        licence = (about.get("licenseurl") or "").rstrip("/").split("licenses/")[-1]
        files = {
            f["name"]: f.get("md5")
            for f in item.get("files", [])
            if f.get("source") == "original"
        }
        raws = sorted(f for f in files if f.lower().endswith(".nef"))
        raws = [r for r in raws if files[r] not in used]  # a few items share files
        if about.get("identifier") in SEEN:
            continue
        if len(raws) < 3 or not BURST_BIRD.search(re.sub(r"<[^>]*>", " ", said)):
            continue
        done = [
            f for f in files if f.lower().endswith((".xmp", ".jpg", ".tif", ".tiff"))
        ]
        kept = {
            r for r in raws if any(Path(f).name.startswith(Path(r).stem) for f in done)
        }
        used |= {files[r] for r in raws}
        name = about["identifier"]
        out.append(
            [
                {
                    "id": f"archive-{key(name, raw)[:16]}",
                    "source": "archive",
                    "series": key("archive", name)[:12],
                    "who": key("archive", "1")[:12],
                    "url": f"https://archive.org/download/{name}/{urllib.parse.quote(raw)}",
                    "page": f"https://archive.org/details/{name}",
                    "licence": f"CC {licence.upper().replace('/', ' ')}",
                    "kept": raw in kept if len(kept) == 1 else None,
                }
                for raw in raws
            ]
        )
    return out


def choose_zebras(meta):
    """Handheld photos of zebras and giraffes; people identified the animals. No birds, but free labels
    for whether two shots in a row show the same subject."""
    data = json.loads((meta / "zebras.json").read_text())
    animals = defaultdict(set)
    for box in data["annotations"]:
        animals[box["image_id"]].add(box["name"])
    by = defaultdict(list)
    for photo in data["images"]:
        who = re.match(
            r"NNP GZC Car '(.*?)', Person '(.*?)', Image (\d+)", photo["photographer"]
        )
        if who and photo["date_captured"] != "NA":
            photo["t"] = dt.datetime.fromisoformat(photo["date_captured"])
            by[who[1], who[2]].append((int(who[3]), photo))
    out = []
    for (car, person), photos in by.items():
        photos.sort(key=lambda p: p[0])

        def linked(a, b):
            return (
                b[0] == a[0] + 1 and 0 <= (b[1]["t"] - a[1]["t"]).total_seconds() <= 600
            )

        for run in runs(photos, linked):
            if len(run) < 3:
                continue
            name = key("zebras", run[0][1]["uuid"])[:12]
            out.append(
                [
                    {
                        "id": f"zebras-{photo['id']}",
                        "source": "zebras",
                        "set": name,
                        "who": key("zebras", car)[:12],
                        "url": f"{ZEBRAS}#{photo['file_name']}",
                        "page": "https://lila.science/datasets/great-zebra-giraffe-id",
                        "licence": "CDLA-permissive-1.0",
                        "taken": photo["t"].isoformat(),
                        "animals": sorted(animals[photo["id"]]),
                    }
                    for _, photo in run[:24]
                ]
            )
    return list(pick(out, 20))


# ── Downloading ──────────────────────────────────────────────


def tiff(data, at, order):
    count = struct.unpack_from(order + "H", data, at)[0]
    fields = (
        struct.unpack_from(order + "HHI4s", data, at + 2 + 12 * i) for i in range(count)
    )
    return {tag: rest for tag, *rest in fields}


def value(data, field, order):
    kind, count, raw = field
    size = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 7: 1}[kind] * count
    if size > 4:
        at = struct.unpack(order + "I", raw)[0]
        raw = data[at : at + size]
    if kind == 2:
        return raw[:size].split(b"\0")[0].decode("latin1").strip()
    if kind == 5:
        numbers = struct.unpack(order + "I" * 2 * count, raw)
        return numbers[0] / numbers[1] if numbers[1] else None
    return struct.unpack(order + {3: "H", 4: "I"}[kind] * count, raw[:size])


def checksum(data):
    """The first 16 digits, which keeps the list small enough for the repository."""
    return hashlib.sha256(data).hexdigest()[:16]


def raw_preview(url):
    """The full-size JPEG inside a NEF, which is what beaker reads of one, and what the camera noted."""
    head = get(url, (0, 1_000_000))
    order = {b"II": "<", b"MM": ">"}[head[:2]]
    main = tiff(head, struct.unpack_from(order + "I", head, 4)[0], order)
    inner = [tiff(head, at, order) for at in value(head, main[330], order)]
    size, at = max(
        (value(head, i[514], order)[0], value(head, i[513], order)[0])
        for i in inner
        if 513 in i
    )
    exif = tiff(head, value(head, main[34665], order)[0], order)
    taken = dt.datetime.strptime(
        value(head, exif[36867], order), "%Y:%m:%d %H:%M:%S"
    ).isoformat()
    part = value(head, exif[37521], order) if 37521 in exif else ""
    return get(url, (at, at + size)), {
        "taken": f"{taken}.{part}" if part else taken,
        "focal_mm": value(head, exif[37386], order) if 37386 in exif else None,
        "camera": value(head, main[272], order),
        "turned": value(head, main[274], order)[0] if 274 in main else 1,
    }


def with_exif(jpeg, photo):
    """The same JPEG with the record's capture time, zoom and orientation in front."""
    exif = Image.Exif()
    exif[274] = photo.get("turned") or 1
    exif[272] = photo.get("camera") or ""
    when, _, part = photo["taken"].partition(".")
    inner = {36867: dt.datetime.fromisoformat(when).strftime("%Y:%m:%d %H:%M:%S")}
    if part:
        inner[37521] = part
    if photo.get("focal_mm"):
        # A fraction, as cameras write it; a plain number would be stored in a way that EXIF does not allow.
        inner[37386] = IFDRational(Fraction(photo["focal_mm"]).limit_denominator(1000))
    exif.get_ifd(0x8769).update(inner)
    block = exif.tobytes()
    if not block.startswith(b"Exif\0\0"):
        block = b"Exif\0\0" + block
    return jpeg[:2] + b"\xff\xe1" + struct.pack(">H", len(block) + 2) + block + jpeg[2:]


def fetch_photo(photo, folder):
    """Gets one photo to `folder`; False if it is gone or not what the list says."""
    path = folder / f"{photo['id']}.jpg"
    try:
        if photo["source"] == "archive":
            data, noted = raw_preview(photo["url"])
            photo |= noted
        else:
            data = get(photo["url"] or "")
        # Wikimedia allows robots two connections and 25 Mbit/s.
        time.sleep(max(0.3, len(data) / 1.5e6 if photo.get("copy_width") else 0))
        sha256 = checksum(data)
        # Commons may make its copies anew.
        if photo.get("sha256") not in (None, sha256) and not photo.get("copy_width"):
            raise ValueError("another checksum than in the list")
        with Image.open(io.BytesIO(data)) as image:
            if image.format != "JPEG":
                raise ValueError(f"is {image.format}")
            photo["width"], photo["height"] = image.size
    except (OSError, ValueError, KeyError, struct.error, ZeroDivisionError) as error:
        print(f"{photo['id']}: {error}", file=sys.stderr)
        return False
    photo |= {"sha256": sha256, "bytes": len(data)}
    folder.mkdir(parents=True, exist_ok=True)
    path.write_bytes(with_exif(data, photo))
    return True


def fetch_all(fetch, photos):
    """What `fetch` gives for each photo that has an address of its own; two at a time from a source."""
    with ThreadPoolExecutor(2) as some, ThreadPoolExecutor(2) as others:
        pools = {"commons": some, "framing": some, "archive": others}
        pools |= {"flickr": others, "pairs": others}
        wanted = [(pools[p["source"]], p) for p in photos if p["source"] in pools]
        for reply in [pool.submit(fetch, p) for pool, p in wanted]:
            yield reply.result()


def commons_urls(photos):
    """Asks Commons where its copies are."""
    by = {int(p["page"].split("=")[1]): p for p in photos}
    ask = {"prop": "imageinfo", "iiprop": "url|sha1", "iilimit": 20}
    for wide in COPIES:
        pages = [str(i) for i, p in by.items() if p["copy_width"] == wide]
        for k in range(0, len(pages), 50):
            more = {}
            while more is not None:
                answer = commons(
                    pageids="|".join(pages[k : k + 50]), iiurlwidth=wide, **ask, **more
                )
                for page in answer["query"]["pages"]:
                    photo = by[page["pageid"]]
                    # A file that was replaced since is still there, under another address.
                    for info in page.get("imageinfo", []):
                        if info.get("sha1", "").startswith(photo["id"].split("-")[1]):
                            photo["url"] = info["thumburl"]
                more = answer.get("continue")


def fetch_zebras(photos, folder_of):
    wanted = {p["url"].split("#")[1]: p for p in photos}
    if not wanted:
        return
    with urllib.request.urlopen(urllib.request.Request(ZEBRAS, headers=AGENT)) as reply:
        archive = tarfile.open(fileobj=reply, mode="r|gz")
        for member in archive:
            if photo := wanted.pop(Path(member.name).name, None):
                data = archive.extractfile(member).read()
                if photo.get("sha256") not in (None, checksum(data)):
                    print(f"{photo['id']}: another checksum than in the list")
                    continue
                photo |= {
                    "sha256": checksum(data),
                    "bytes": len(data),
                }
                with Image.open(io.BytesIO(data)) as image:
                    photo["width"], photo["height"] = image.size
                folder = folder_of(photo)
                folder.mkdir(parents=True, exist_ok=True)
                (folder / f"{photo['id']}.jpg").write_bytes(with_exif(data, photo))
            if not wanted:
                break


def dhash(path):
    """256 bits: whether each of 16 x 16 fields is brighter than the one to its left."""
    with Image.open(path) as image:
        image.draft("L", (136, 128))
        grey = np.asarray(
            image.convert("L").resize((17, 16), Image.BOX), dtype=np.int16
        )
    return np.packbits(grey[:, 1:] > grey[:, :-1]).tobytes()


def closest(hashes, others):
    """For each hash, how many bits the most similar of `others` differs in, and which it is."""
    a = np.frombuffer(b"".join(hashes), dtype=np.uint64).reshape(-1, 4)
    b = np.frombuffer(b"".join(others), dtype=np.uint64).reshape(-1, 4)
    out = []
    for one in a:
        bits = np.bitwise_count(b ^ one).sum(axis=1)
        out.append((int(bits.min()), int(bits.argmin())))
    return out


# ── Splitting ────────────────────────────────────────────────


def still_whole(photos):
    """What is left of a series when some of its photos are gone, or nothing."""
    if photos[0]["source"] in ("flickr", "zebras"):  # a gap ends a stretch
        photos = max(runs(photos, lambda a, b: b["place"] == a["place"] + 1), key=len)
        whole = len(photos) >= 3 and any(p.get("bird_word", True) for p in photos)
    elif photos[0]["source"] == "commons":
        whole = len({p["kept"] for p in photos}) == 2
    elif photos[0]["source"] in ("framing", "pairs"):
        whole = len(photos) == 2
    else:
        whole = len(photos) >= 3
    return photos if whole else []


def split(photos, hashes):
    """Deals photographers to the parts, those with many photos and those with few in turn. Whoever has
    a photo like one of somebody else goes where that one goes. Who is in the list already stays in the
    same part, so that nothing seen in dev gets into a test."""
    earlier = {}
    if LIST.exists():
        for row in pl.read_parquet(LIST).to_dicts():
            earlier[row["set" if row["source"] == "archive" else "who"]] = row["part"]
    leader = {p["who"]: p["who"] for p in photos}

    def find(who):
        while leader[who] != who:
            who = leader[who]
        return who

    for photo in photos:
        if (artist := photo.get("artist")) in leader:
            leader[find(photo["who"])] = find(artist)
        elif artist:
            leader[artist] = find(photo["who"])
    by_who = np.array([p["who"] for p in photos])
    bits = np.frombuffer(b"".join(hashes), dtype=np.uint64).reshape(-1, 4)
    copies = 0
    for photo, one in zip(photos, bits):
        for other in by_who[np.bitwise_count(bits ^ one).sum(axis=1) <= SAME]:
            if find(other) != find(photo["who"]):
                leader[find(other)] = find(photo["who"])
                copies += 1
    print(f"{copies} photographers joined because of like photos")
    groups = defaultdict(list)
    for photo in photos:
        # One photographer of the Archive: never in dev, and the test parts share no day.
        archive = photo["source"] == "archive"
        groups[photo["set"] if archive else find(photo["who"])].append(photo)
    dealt = Counter()
    order = sorted(
        groups.items(), key=lambda g: (-len(g[1]).bit_length(), key("part", g[0]))
    )
    for name, mine in order:
        source = (
            mine[0]["source"].replace("framing", "commons").replace("pairs", "flickr")
        )
        parts = PARTS[1:] if source == "archive" else PARTS
        names = {name} | ({p["who"] for p in mine} if source != "archive" else set())
        stays = {earlier[n] for n in names if n in earlier}
        assert len(stays) <= 1, "photographers of two parts turned out to be linked"
        if stays:
            part = stays.pop()
        else:
            part = parts[dealt[source] % len(parts)]
            dealt[source] += 1
        for photo in mine:
            photo["part"] = part


def choose(root, known):
    new = root / "photos" / "new"
    series = choose_flickr(root / "flickr/meta") + choose_commons(root / "commons/meta")
    series += choose_archive(root / "archive/meta") + choose_zebras(
        root / "zebras/meta"
    )
    print(Counter(s[0]["source"] for s in series), "series wanted")
    for one in series:
        for place, photo in enumerate(one):
            photo["place"] = place
            photo["set"] = photo.get("set") or photo["series"]
    photos = [p for s in series for p in s]

    def folder(photo):
        return new / photo["source"] / photo["set"]

    def note_of(photo):
        return folder(photo) / f"{photo['id']}.json"

    commons_urls([p for p in photos if "copy_width" in p and not note_of(p).exists()])

    def fetch(photo):  # and note what came, so that an interrupted run goes on
        note = note_of(photo)
        if note.exists():
            photo |= json.loads(note.read_text())
        else:
            before = set(photo)
            photo["gone"] = not fetch_photo(photo, folder(photo))
            note.parent.mkdir(parents=True, exist_ok=True)
            note.write_text(json.dumps({k: photo[k] for k in photo.keys() - before}))
        return None if photo["gone"] else photo["id"]

    got = set(fetch_all(fetch, photos))
    zebras = [p for p in photos if p["source"] == "zebras"]
    fetch_zebras(zebras, folder)
    got |= {p["id"] for p in zebras if "sha256" in p}
    series = [
        still_whole(left) for s in series if (left := [p for p in s if p["id"] in got])
    ]

    hashes = {p["id"]: dhash(folder(p) / f"{p['id']}.jpg") for s in series for p in s}
    if known:
        trained = pl.read_parquet(known)["dhash"].to_list()
        near = dict(zip(hashes, closest(list(hashes.values()), trained)))
        seen = {i for i, (bits, _) in near.items() if bits <= SAME}
        print(
            f"{len(seen)} photos are like one that beaker was trained on; their series are out"
        )
        seen |= TRAINED_ON
        series = [s for s in series if not any(p["id"] in seen for p in s)]
    photos = [p for s in series for p in s]
    for photo in photos:
        if photo["source"] == "archive":
            photo["old"] = folder(photo)
            photo["set"] = key("archive", photo["taken"][:10])[:12]
    split(photos, [hashes[p["id"]] for p in photos])
    for photo in photos:
        name = f"{photo['id']}.jpg"
        to = root / "photos" / photo["part"] / photo["source"] / photo["set"] / name
        to.parent.mkdir(parents=True, exist_ok=True)
        (photo.pop("old", None) or new / photo["source"] / photo["set"]).joinpath(
            name
        ).rename(to)
        if "copy_width" in photo:
            photo["url"] = None
    columns = {
        c: pl.String
        for c in "id part source set series who page url licence camera taken".split()
    }
    columns |= {
        "focal_mm": pl.Float64,
        "turned": pl.Int64,
        "width": pl.Int64,
        "height": pl.Int64,
    }
    columns |= {
        "bytes": pl.Int64,
        "sha256": pl.String,
        "copy_width": pl.Int64,
        "bird_word": pl.Boolean,
    }
    columns |= {"kept": pl.Boolean, "marks": pl.String, "animals": pl.List(pl.String)}
    rows = [{c: p.get(c) for c in columns} for p in photos]
    table = pl.DataFrame(rows, schema=columns).sort(
        "part", "source", "set", "taken", "id"
    )
    table.write_parquet(LIST, compression="zstd", compression_level=19)


def photos(root, part, source):
    table = pl.read_parquet(LIST)
    rows = [
        r
        for r in table.to_dicts()
        if part in (None, r["part"]) and source in (None, r["source"])
    ]

    def folder(photo):
        return root / "photos" / photo["part"] / photo["source"] / photo["set"]

    rows = [r for r in rows if not (folder(r) / f"{r['id']}.jpg").exists()]
    commons_urls([r for r in rows if r["copy_width"]])
    missing = list(fetch_all(lambda r: not fetch_photo(r, folder(r)), rows))
    print(f"{sum(missing)} of {len(missing)} photos are gone or changed")
    fetch_zebras([r for r in rows if r["source"] == "zebras"], folder)


def counts():
    table = pl.read_parquet(LIST)
    when = pl.col("taken").str.to_datetime(strict=False, format="%Y-%m-%dT%H:%M:%S%.f")
    pause = when.diff().over("part", "source", "set").dt.total_milliseconds() / 1000
    size = (pl.col("width") * pl.col("height")).median() / 1e6
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=160):
        print(
            table.sort("part", "source", "set", "taken", "id")
            .with_columns(pause=pause)
            .group_by("source", "part")
            .agg(
                photos=pl.len(),
                sets=pl.col("set").n_unique(),
                people=pl.col("who").n_unique(),
                cameras=pl.col("camera").n_unique(),
                megapixels=size.round(1),
                within_1s=(pl.col("pause") <= 1).sum(),
                to_5s=((pl.col("pause") > 1) & (pl.col("pause") <= 5)).sum(),
                to_30s=((pl.col("pause") > 5) & (pl.col("pause") <= 30)).sum(),
                longer=(pl.col("pause") > 30).sum(),
                kept=pl.col("kept").sum(),
                not_kept=(~pl.col("kept")).sum(),
            )
            .sort("source", "part")
        )


def trained(pack, rows, coco):
    """Looks for the photos of the list, and for other photos by the same people, among those that the
    detector learned from. Only Open Images and COCO tell where on Flickr a photo is from. `pack` is
    train.parquet of models/detector/training/pack.py, `rows` train_rows.parquet of the photos from Open Images, `coco`
    instances_train2017.json."""
    learned = set(pl.read_parquet(pack, columns=["id"])["id"])
    where = {}  # number on Flickr → id in the pack
    people = set()
    page = re.compile(r"flickr\.com/photos/([^/]+)/(\d+)")
    for row in pl.read_parquet(rows, columns=["item_id", "attribution"]).to_dicts():
        if row["item_id"] in learned and (found := page.search(row["attribution"])):
            people.add(key("flickr", found[1])[:12])
            where[found[2]] = row["item_id"]
    for image in json.loads(Path(coco).read_text())["images"]:
        if f"coco-{image['id']}" in learned:
            number = image["flickr_url"].rsplit("/", 1)[1].split("_")[0]
            where[number] = f"coco-{image['id']}"
    listed = pl.read_parquet(LIST).filter(pl.col("source").is_in(["flickr", "pairs"]))
    for photo in listed.to_dicts():
        if copy := where.get(photo["id"].removeprefix("flickr-")):
            print(f"{photo['part']}, {photo['set']}: {photo['id']} is {copy}")
    others = listed.filter(pl.col("who").is_in(list(people)))
    print(f"{others['who'].n_unique()} people have other photos there")


def known(root, info, pages):
    """Which uploaders to Wikimedia Commons of this list also took photos of the parts by which the rules
    of ../sharpness and models/detector/evaluation were chosen or tested. `info` is commons-info.jsonl.gz of the one,
    `pages` commons.json of the other."""
    who = {}  # sha1 → uploader
    with open(root / "commons/meta/near.jsonl") as lines:
        for line in lines:
            photo = json.loads(line)
            who[photo["sha1"][:16]] = photo["user"]
    with gzip.open(info, "rt") as lines:
        by_name = {photo["name"]: photo for photo in map(json.loads, lines)}
    by_page = {
        page["pageid"]: page["imageinfo"][0] for page in json.loads(pages.read_text())
    }
    listed = pl.read_parquet(LIST).filter(
        pl.col("source").is_in(["commons", "framing"])
    )
    ours = [row | {"sha1": row["id"].split("-")[1]} for row in listed.to_dicts()]
    lost = sum(row["sha1"] not in who for row in ours)
    print(f"{len(ours)} photos, the uploader of {lost} is not known")
    shared = defaultdict(set)
    for folder, opened in (
        ("evaluation/sharpness", ["dev", "test1"]),
        ("models/detector/evaluation", ["dev", "test1"]),
    ):
        table = pl.read_parquet(LIST.parents[2] / folder / "files.parquet")
        table = table.filter(
            pl.col("source") == "commons", pl.col("split").is_in(opened)
        )
        used = []
        for row in table.to_dicts():
            name = urllib.parse.unquote(row["url"].rsplit("/", 1)[1])
            number = row["id"].split("-")[1]
            found = (
                by_name.get(name.replace("_", " "))
                if folder == "evaluation/sharpness"
                else by_page.get(int(number))
            )
            if found:
                used.append((found["user"], (found.get("sha1") or "")[:16]))
        users, photos = ({one[k] for one in used} for k in (0, 1))
        print(
            f"{folder}: {len(used)} of {len(table)} photos found, by {len(users)} people"
        )
        for part in PARTS:
            for source in ("commons", "framing"):
                some = [r for r in ours if (r["part"], r["source"]) == (part, source)]
                same = [r for r in some if who.get(r["sha1"]) in users]
                for row in same:
                    shared[row["who"]].add(folder)
                print(
                    f"  {part}, {source}: {len({r['who'] for r in same})} of"
                    f" {len({r['who'] for r in some})} people,"
                    f" {sum(r['sha1'] in photos for r in some)} photos"
                )
    with open(LIST.with_name("labels") / "known-people.csv", "w", newline="") as lines:
        out = csv.writer(lines, lineterminator="\n")
        out.writerow(["who", "sharpness", "detector"])
        for one, folders in sorted(shared.items()):
            out.writerow([one, *(int(f in folders) for f in ("sharpness", "detector"))])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    steps = ["photos", "counts", "list", "choose", "trained", "known"]
    parser.add_argument("step", choices=steps)
    parser.add_argument("dir", type=Path, nargs="?", help="where the photos go")
    parser.add_argument("more", type=Path, nargs="*", help="for `trained` and `known`")
    parser.add_argument("--part", choices=PARTS)
    parser.add_argument("--source", choices=SOURCES)
    parser.add_argument(
        "--known", type=Path, help="hashes of the photos beaker was trained on"
    )
    args = parser.parse_args()
    if args.step == "counts":
        return counts()
    if args.dir is None:
        parser.error("name the folder")
    if args.step == "trained":
        return trained(args.dir, *args.more)
    if args.step == "known":
        return known(args.dir, *args.more)
    if args.step == "photos":
        return photos(args.dir, args.part, args.source)
    if args.step == "choose":
        return choose(args.dir, args.known)
    for name, crawl in [
        ("flickr", list_flickr),
        ("commons", list_commons),
        ("archive", list_archive),
        ("zebras", list_zebras),
    ]:
        if args.source in (None, name):
            (args.dir / name / "meta").mkdir(parents=True, exist_ok=True)
            crawl(args.dir / name / "meta")


if __name__ == "__main__":
    main()
