# /// script
# requires-python = ">=3.12"
# dependencies = ["pillow"]
# ///
"""Makes the photos that the website opens with, in beaker-gui/examples. Run it with `just examples`.

All photos come from iNaturalist and are in the public domain (CC0). The script checks that for each one, scales the
photo, and writes the list of the sources, photos.json. `just examples` then lets beaker analyze them.
"""

import argparse
import datetime
import io
import json
import re
import subprocess
import tempfile
import urllib.request
from pathlib import Path

from PIL import ExifTags, Image, ImageOps

# The numbers of observations and of one of their photos on iNaturalist.
SINGLES = {
    195797794: 344553268,
    163977237: 283675835,
    202018988: 356713273,
    152242793: 262790996,
    191765993: 336495148,
    258946297: 464715792,
    252583607: 452184974,
    328491089: 595260035,
    390340787: 715111857,
    194223079: 341343748,
    104194548: 174568487,
    265786794: 477467504,
    181647863: 316563191,
    367927799: 671956215,
    403470022: 740805620,
    255838791: 458573194,
    6133208: 7682348,
    402352372: 738809291,
    54639209: 86951171,
}
# Shots of one Killdeer with its chicks. iNaturalist only knows the minute, so they get times one second apart, in the
# order in which they were uploaded. Shot 197056506 is almost the same as the last one, but in its cutout, a chick lacks
# a part of its back.
SERIES = 116723470
SHOTS = [197056271, 197056456, 197056477, 197056497, 197056501, 197056520]

SIDE = 1400
QUALITY = 72
CUTOUT_SIDE = SMALL_SIDE = 640
AGENT = {"User-Agent": "bird-photo-examples/1.0"}


def get(url):
    request = urllib.request.Request(url, headers=AGENT)
    with urllib.request.urlopen(request, timeout=120) as answer:
        return answer.read()


def degrees(value):
    """As EXIF has it. Rounded to about 10 km, which is enough for the names."""
    value = round(abs(value), 1)
    minutes = round((value - int(value)) * 60)
    return (float(int(value)), float(minutes), 0.0)


def exif(taken, place):
    exif = Image.Exif()
    time = taken.strftime("%Y:%m:%d %H:%M:%S")
    exif.get_ifd(ExifTags.IFD.Exif)[ExifTags.Base.DateTimeOriginal] = time
    if place:
        latitude, longitude = place
        gps = exif.get_ifd(ExifTags.IFD.GPSInfo)
        gps[ExifTags.GPS.GPSLatitudeRef] = "N" if latitude >= 0 else "S"
        gps[ExifTags.GPS.GPSLatitude] = degrees(latitude)
        gps[ExifTags.GPS.GPSLongitudeRef] = "E" if longitude >= 0 else "W"
        gps[ExifTags.GPS.GPSLongitude] = degrees(longitude)
    return exif


def example(folder, observation, number, second=None):
    """Writes one photo to `folder` and returns its entry for the list."""
    [photo] = [photo for photo in observation["photos"] if photo["id"] == number]
    license = photo["license_code"]
    if license != "cc0":
        raise SystemExit(f"photo {number} has the license {license}")
    user, taxon = observation["user"], observation["taxon"]
    title = taxon.get("preferred_common_name") or taxon["name"]
    time = observation["time_observed_at"] or f"{observation['observed_on']}T12:00:00"
    taken = datetime.datetime.fromisoformat(time).replace(tzinfo=None)
    if second is not None:
        taken = taken.replace(second=second)
    place = observation["location"] and [
        float(part) for part in observation["location"].split(",")
    ]
    original = photo["url"].replace("/square.", "/original.")
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(get(original))))
    image = image.convert("RGB")
    image.thumbnail((SIDE, SIDE), Image.Resampling.LANCZOS)
    name = re.sub("[^a-z]+", "-", title.lower()).strip("-")
    file = f"{name}-{number}.webp"
    image.save(
        folder / file, quality=QUALITY, method=6, exif=exif(taken, place).tobytes()
    )
    print(f"{(folder / file).stat().st_size // 1000:5} kB  {file}")
    return {
        "file": file,
        "title": title,
        "author": user["name"] or user["login"],
        "license": "CC0 1.0",
        "source": f"https://www.inaturalist.org/photos/{number}",
    }


def shrink(folder):
    """Writes smaller versions of the photos to small/, for the tiles."""
    target = folder / "small"
    target.mkdir(exist_ok=True)
    for file in folder.glob("*.webp"):
        image = Image.open(file).convert("RGB")
        image.thumbnail((SMALL_SIDE, SMALL_SIDE), Image.Resampling.LANCZOS)
        image.save(target / file.name, quality=QUALITY, method=6)


def with_margin(bounds, size):
    """The part of a photo that its cutout shows. The faint edges of a bird can be outside of its bounds."""
    margin = max(bounds["width"], bounds["height"]) // 20
    left, top = (max(bounds[side] - margin, 0) for side in "xy")
    right = min(bounds["x"] + bounds["width"] + margin, size[0])
    bottom = min(bounds["y"] + bounds["height"] + margin, size[1])
    return {"x": left, "y": top, "width": right - left, "height": bottom - top}


def run(command):
    lines = subprocess.run(command, check=True, stdout=subprocess.PIPE).stdout
    return [json.loads(line) for line in lines.splitlines()]


def cut_out(folder, beaker, photos):
    """Writes each bird without its background to cutouts/, and notes where in the photo it was."""
    target = folder / "cutouts"
    target.mkdir(exist_ok=True)
    paths = [folder / photo["file"] for photo in photos]
    found = run([beaker, "detect", "--json", *paths])
    for photo in photos:
        photo["cutouts"] = []
    known = {photo["file"]: photo for photo in photos}
    for k in range(max(len(record["birds"]) for record in found)):
        # Of several birds in a record, beaker makes only one picture.
        records = [{**one, "birds": one["birds"][k : k + 1]} for one in found]
        lines = [json.dumps(one) for one in records if one["birds"]]
        with tempfile.TemporaryDirectory() as made:
            birds = Path(made) / "birds.jsonl"
            birds.write_text("\n".join(lines))
            for record in run([beaker, "cutout", "--json", "-o", made, birds]):
                photo, cutout = known[Path(record["photo"]).name], record["cutout"]
                image = Image.open(Path(made) / Path(cutout["file"]).name)
                part = with_margin(cutout["bounds"], image.size)
                left, top, width, height = part.values()
                image = image.crop((left, top, left + width, top + height))
                image.thumbnail((CUTOUT_SIDE, CUTOUT_SIDE), Image.Resampling.LANCZOS)
                file = photo["file"] if k == 0 else photo["file"].replace(".webp", f"-{k + 1}.webp")
                image.save(target / file, quality=QUALITY, method=6)
                photo["cutouts"].append(part)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--beaker", help="the program that cuts out the birds")
    arguments = parser.parse_args()
    folder = arguments.folder
    for old in folder.rglob("*.webp"):
        old.unlink()
    numbers = ",".join(map(str, [*SINGLES, SERIES]))
    answer = get(f"https://api.inaturalist.org/v1/observations/{numbers}?per_page=100")
    observations = {one["id"]: one for one in json.loads(answer)["results"]}
    photos = [example(folder, observations[one], SINGLES[one]) for one in SINGLES]
    series = observations[SERIES]
    photos += [example(folder, series, shot, k) for k, shot in enumerate(SHOTS)]
    photos.sort(key=lambda photo: photo["file"])
    shrink(folder)
    if arguments.beaker:
        cut_out(folder, arguments.beaker, photos)
    text = json.dumps(photos, indent=1, ensure_ascii=False)
    (folder / "photos.json").write_text(text + "\n")


if __name__ == "__main__":
    main()
