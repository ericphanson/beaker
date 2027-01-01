#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "httpx>=0.28", "pandas>=2.2", "pyarrow>=17", "numpy>=2", "onnxruntime>=1.20", "imageio-ffmpeg>=0.5", "pillow>=11",
# ]
# ///
"""Cut a clip of 5 to 12 seconds with the voice of each species in trial.csv.

    songs_data/trial.py find|measure|cut|page --folder DIR

`find` asks iNaturalist for recordings under CC0 and CC BY, adds those of Wikimedia Commons from commons.parquet, and
downloads some of each. `measure` runs Perch 2 (Google, Apache 2.0) on them and measures the noise. `cut` chooses the best
part of the best recording, and `page` writes DIR/trial/index.html with players, spectrograms and credits.
"""

import argparse
import html
import json
import re
import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import pandas as pd
from polite import Polite

HERE = Path(__file__).parent
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
RATE = 32_000
WINDOW = 5 * RATE
HOP = RATE * 5 // 4
LOUDNESS, PEAK = -23.0, -1.5
SHORTEST, LONGEST = 5.0, 12.0
# Species that Perch has under another name
ALSO = {"Nannus troglodytes": "Troglodytes troglodytes"}
INAT = "https://api.inaturalist.org/v2/observations"
FIELDS = (
    "(id:!t,uri:!t,sounds:(id:!t,license_code:!t,file_url:!t,attribution:!t),user:(login:!t,name:!t),faves_count:!t,"
    "num_identification_agreements:!t,num_identification_disagreements:!t,observed_on:!t,description:!t,"
    "place_guess:!t,tags:!t)"
)


def decode(file: Path, rate: int = RATE, seconds: float = 90) -> np.ndarray:
    command = [
        FFMPEG,
        "-v",
        "error",
        "-i",
        file,
        "-t",
        str(seconds),
        "-ac",
        "1",
        "-ar",
        str(rate),
        "-f",
        "f32le",
        "-",
    ]
    return np.frombuffer(
        subprocess.run(command, capture_output=True, check=True).stdout, np.float32
    )


def spectrogram(sound: np.ndarray, size: int = 1024, hop: int = 320) -> np.ndarray:
    """Power in dB: one row for each of the 513 frequencies up to 16 kHz, one column for every 10 ms."""
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(sound, size // 2), size)[
        ::hop
    ]
    return 10 * np.log10(np.abs(np.fft.rfft(frames * np.hanning(size))).T ** 2 + 1e-9)


def clarity(db: np.ndarray, first: int, last: int, lowest: int) -> dict[str, float]:
    """How well a voice can be heard in the columns `first` to `last` of a spectrogram, and what disturbs it."""
    # A-weighting, because people hardly hear the rumble of wind and traffic
    f2 = (np.arange(len(db)) * RATE / 1024) ** 2 + 1e-9
    a = (
        12194**2
        * f2**2
        / (
            (f2 + 20.6**2)
            * np.sqrt((f2 + 107.7**2) * (f2 + 737.9**2))
            * (f2 + 12194**2)
        )
    )
    power = 10 ** (db / 10) * (a**2)[:, None]
    bottom, top = max(3, lowest * 1024 // RATE), 12_000 * 1024 // RATE
    part = power[bottom:top, first:last]
    level = 10 * np.log10(part.sum(axis=0))
    quiet = np.percentile(10 * np.log10(power[bottom:top].sum(axis=0)), 10)
    # A voice with pauses is louder than the pauses, and a whistle without pauses is louder than the other frequencies.
    in_time = np.percentile(level, 90) - quiet
    loud = part[:, level >= np.percentile(level, 70)]
    high = np.sort(loud, axis=0)[-len(loud) // 10 :].sum(axis=0)
    in_frequency = float(
        np.median(10 * np.log10(high / (loud.sum(axis=0) - high + 1e-9)))
    )
    # Wind, clicks and a hand on the microphone are louder at all frequencies at once, also at the lowest ones.
    above = db[3:top, first:last] - np.median(db[3:top], axis=1, keepdims=True) > 8
    bursts = ((above.mean(axis=0) > 0.6) & (above[:6].mean(axis=0) > 0.6)).mean()
    # Some phones cut out everything that they take for noise, which leaves nothing at all between the notes.
    return {
        "in_time": float(in_time), "in_frequency": in_frequency, "bursts": float(bursts),
        "gated": float((level < quiet.clip(-50) - 15).mean() + (level < -55).mean()),
    }  # fmt: skip


def find(folder: Path, out: Path, files: int, species: pd.DataFrame):
    web, rows = Polite(folder / "cache"), []
    for s in species.itertuples():
        query = {
            "taxon_id": s.taxon, "quality_grade": "research", "sounds": "true", "sound_license": "cc0,cc-by",
            "per_page": 30, "order_by": "votes", "fields": FIELDS,
        }  # fmt: skip
        found = []
        for o in web.json(INAT, query)["results"]:
            sounds = [
                x
                for x in o["sounds"]
                if x["license_code"] in ("cc0", "cc-by") and x["file_url"]
            ]
            if not sounds or o.get("num_identification_disagreements"):
                continue
            found.append({
                "scientific": s.scientific, "source": "iNaturalist", "license": sounds[0]["license_code"],
                "url": sounds[0]["file_url"], "page": f"https://www.inaturalist.org/observations/{o['id']}",
                "recordist": o["user"].get("name") or o["user"]["login"], "where": o.get("place_guess"),
                "text": " ".join([o.get("description") or "", *o.get("tags", [])])[:300],
                "agree": o.get("num_identification_agreements", 0), "faves": o.get("faves_count", 0),
            })  # fmt: skip
        rows += sorted(found, key=lambda f: -min(f["agree"], 4) - min(f["faves"], 4))[
            :files
        ]
    commons = pd.read_parquet(folder / "commons.parquet")
    commons = commons[commons.license.isin(["cc0", "cc-by"])]
    for s in species.itertuples():
        for c in (
            commons[commons.scientific.str.contains(s.scientific, regex=False)]
            .head(1)
            .itertuples()
        ):
            rows.append({
                "scientific": s.scientific, "source": "Wikimedia Commons", "license": c.license, "url": c.file,
                "page": c.page, "recordist": c.recordist, "text": c.id + " " + c.kind,
            })  # fmt: skip
    kept, refused = [], False
    for f in rows:
        is_commons = f["source"] == "Wikimedia Commons"
        if is_commons and refused:
            continue
        try:
            file = web.get(
                f["url"],
                suffix=Path(f["url"].split("?")[0]).suffix or ".bin",
                tries=1 if is_commons else 6,
            )
            kept.append({**f, "file": str(file)})
        except RuntimeError as error:
            # Wikimedia allows few files at a time. What is missing comes with the next run, from where this one ended.
            refused = refused or is_commons
            print("  skipped:", str(error)[:120])
        print(len(kept), "of", len(rows), f["scientific"], flush=True)
    pd.DataFrame(kept).to_parquet(out / "candidates.parquet")


def measure(folder: Path, out: Path, files: int, species: pd.DataFrame):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    model = ort.InferenceSession(
        folder / "models/perch_v2_fp32.onnx",
        options,
        providers=["CPUExecutionProvider"],
    )
    # The first line is the name of the list.
    labels = [
        line.strip()
        for line in (folder / "models/perch_v2_labels.txt").read_text().splitlines()[1:]
    ]
    index = {name: i for i, name in enumerate(labels)}
    # Classes of FSD50K, such as Speech and Rain, have no space in their names.
    animals = np.array([" " in name for name in labels])
    people = [
        i
        for name, i in index.items()
        if re.search(r"speech|human_voice|conversation|laughter|singing", name.lower())
    ]
    rows = []
    for c in pd.read_parquet(out / "candidates.parquet").itertuples():
        try:
            sound = decode(Path(c.file))
        except subprocess.CalledProcessError:
            continue
        if len(sound) < SHORTEST * RATE or np.abs(sound).max() < 1e-4:
            continue
        db = spectrogram(sound)
        # The level of each frequency while it is quiet, compared with when it is loud, for the loudest tenth of them.
        quiet = np.percentile(db[5:], 20, axis=1)
        target = index.get(ALSO.get(c.scientific, c.scientific))
        for start in range(0, len(sound) - WINDOW + 1, HOP):
            part = sound[start : start + WINDOW]
            scaled = part * (0.25 / max(np.abs(part).max(), 1e-6))
            logits = model.run(["label"], {"inputs": scaled[None].astype(np.float32)})[
                0
            ][0]
            share = np.exp(logits - logits.max())
            share /= share.sum()
            heard, share = share, np.where(animals, share, 0)
            share /= share.sum()
            others = share.copy()
            if target is not None:
                others[target] = 0
            loud = np.percentile(
                db[5:, start // 320 : (start + WINDOW) // 320], 95, axis=1
            )
            rows.append({
                "file": c.file, "start": start / RATE, "species": float(share[target]) if target is not None else None,
                "other": labels[int(others.argmax())], "other_share": float(others.max()), "people": float(heard[people].sum()),
                "contrast": float(np.sort(loud - quiet)[-51:].mean()), "clipped": float((np.abs(part) > 0.985).mean()),
            })  # fmt: skip
        print(c.scientific, c.source, rows[-1]["species"] if rows else None, flush=True)
    pd.DataFrame(rows).to_parquet(out / "windows.parquet")


def quiet_near(level: np.ndarray, time: float, reach: float) -> float:
    """The quietest moment near `time`, so that a clip doesn't begin or end in the middle of a note."""
    first, last = (
        max(0, int((time - reach) * 100)),
        min(len(level), int((time + reach) * 100) + 1),
    )
    return (first + int(level[first:last].argmin())) / 100 if last > first else time


def cut(folder: Path, out: Path, files: int, species: pd.DataFrame):
    windows = pd.read_parquet(out / "windows.parquet")
    candidates = pd.read_parquet(out / "candidates.parquet")
    clips = out / "clips"
    clips.mkdir(exist_ok=True)
    chosen = []
    for s in species.itertuples():
        found = []
        for c in candidates[candidates.scientific == s.scientific].itertuples():
            mine = windows[windows.file == c.file].reset_index(drop=True)
            db = spectrogram(decode(Path(c.file))) if len(mine) else None
            # 10 s are five windows, which start at 0, 1.25, 2.5, 3.75 and 5 s.
            for i in range(0, max(1, len(mine) - 4) if len(mine) else 0):
                block = mine.iloc[i : i + 5]
                clear = clarity(
                    db,
                    int(block.start.iloc[0] * 100),
                    int(block.start.iloc[-1] * 100) + 500,
                    s.lowest,
                )
                # Each of these is 0 if it is as good as can be heard, and 1 at the limit of what we accept.
                faults = {
                    "another species": (1 - block.species.fillna(0.5).mean()) / 0.5,
                    "another voice": block.other_share.max() / 0.2,
                    "people": block.people.max() / 0.1,
                    "clipped": block.clipped.max() / 0.002,
                    "bursts": clear["bursts"] / 0.04,
                    "gated": clear["gated"] / 0.02,
                    "faint": min(
                        (30 - clear["in_time"]) / 15, (20 - clear["in_frequency"]) / 12
                    ),
                }
                sizes = np.clip(list(faults.values()), 0, 3)
                worst = list(faults)[int(sizes.argmax())] if sizes.max() > 1 else ""
                found.append((sizes.max() + sizes.mean(), worst, c, block, clear))
        if not found:
            print("nothing for", s.scientific)
            continue
        score, worst, c, block, clear = min(found, key=lambda f: f[0])
        sound = decode(Path(c.file), 44_100)
        total = len(sound) / 44_100
        db = spectrogram(decode(Path(c.file)))
        level = np.convolve(np.percentile(db[5:], 95, axis=0), np.ones(5) / 5, "same")
        start = quiet_near(level, block.start.iloc[0], 0.6)
        end = quiet_near(level, min(block.start.iloc[-1] + 5, total), 1.0)
        end = min(max(end, start + SHORTEST), start + LONGEST, total)
        part = f"atrim={start}:{end},asetpts=PTS-STARTPTS,highpass=f={s.lowest}"
        report = subprocess.run(
            [FFMPEG, "-hide_banner", "-i", c.file, "-ac", "1", "-af", f"{part},ebur128=peak=true", "-f", "null", "-"],
            capture_output=True, text=True,
        ).stderr.split("Summary:")[-1]  # fmt: skip
        loudness = float(re.search(r"I:\s+(-?[\d.]+|-inf) LUFS", report)[1])
        peak = float(re.search(r"Peak:\s+(-?[\d.]+|-inf) dBFS", report)[1])
        gain = LOUDNESS - loudness
        # A limiter takes care of single peaks, by at most 8 dB. Beyond that, the clip stays quieter than the others.
        gain = min(gain, PEAK - peak + 8)
        ceiling = 10 ** (PEAK / 20)
        fade = f"afade=t=in:d=0.15,afade=t=out:st={end - start - 0.7}:d=0.7"
        effects = f"{part},volume={gain}dB,alimiter=limit={ceiling}:level=false:latency=true,{fade}"
        name = s.scientific.lower().replace(" ", "-")
        wave = clips / f"{name}.wav"
        run = [FFMPEG, "-v", "error", "-y"]
        plain = ["-map_metadata", "-1", "-ac", "1"]
        subprocess.run(
            [*run, "-i", c.file, "-af", effects, *plain, "-ar", "44100", wave],
            check=True,
        )
        forms = {
            "mp3": ["-c:a", "libmp3lame", "-b:a", "64k"], "m4a": ["-c:a", "aac", "-b:a", "64k", "-movflags", "+faststart"],
            "ogg": ["-c:a", "libopus", "-b:a", "32k", "-ar", "48000"],
        }  # fmt: skip
        sizes = {}
        for form, codec in forms.items():
            subprocess.run(
                [*run, "-i", wave, *plain, *codec, clips / f"{name}.{form}"], check=True
            )
            sizes[form] = (clips / f"{name}.{form}").stat().st_size
        after = subprocess.run(
            [
                FFMPEG,
                "-hide_banner",
                "-i",
                wave,
                "-af",
                "ebur128=peak=true",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
        ).stderr.split("Summary:")[-1]
        chosen.append({
            "scientific": s.scientific, "english": s.english, "source": c.source, "license": c.license, "page": c.page,
            "recordist": c.recordist, "text": c.text, "where": c.where, "agree": c.agree, "file": c.file,
            "start": round(start, 2), "end": round(end, 2), "species_share": block.species.mean(),
            "other": block.other.mode()[0], "other_share": block.other_share.max(), "people": block.people.max(),
            "fault": worst, "score": score, **clear, "gain": gain, "sizes": json.dumps(sizes),
            "loudness": float(re.search(r"I:\s+(-?[\d.]+|-inf) LUFS", after)[1]),
            "recordings": int((candidates.scientific == s.scientific).sum()),
        })  # fmt: skip
        picture(wave, clips / f"{name}.png")
    table = pd.DataFrame(chosen)
    table.to_parquet(out / "chosen.parquet")
    show = [
        "scientific",
        "license",
        "start",
        "end",
        "species_share",
        "other",
        "other_share",
        "in_time",
        "in_frequency",
    ]
    show += ["bursts", "gated", "loudness", "recordings", "fault"]
    print(
        (table.fault == "").sum(),
        "of",
        len(species),
        "species have a clip without a fault",
    )
    print(table[show].round(2).to_string())


def picture(file: Path, target: Path):
    """A spectrogram from 0 to 12 kHz, 50 columns a second, dark on white."""
    from PIL import Image

    db = spectrogram(decode(file), hop=640)[: 12_000 * 1024 // RATE]
    top = np.percentile(db, 99.7)
    gray = np.clip((db - (top - 50)) / 50, 0, 1)[::-1]
    Image.fromarray((255 - gray * 235).astype(np.uint8)).resize(
        (db.shape[1], 192), Image.Resampling.BOX
    ).save(target)


def page(folder: Path, out: Path, files: int, species: pd.DataFrame):
    table = pd.read_parquet(out / "chosen.parquet")
    judged = (
        pd.read_csv(out / "judged.csv").set_index("scientific")
        if (out / "judged.csv").exists()
        else None
    )
    links = {
        "cc0": "https://creativecommons.org/publicdomain/zero/1.0/",
        "cc-by": "https://creativecommons.org/licenses/by/4.0/",
    }
    cards = []
    for c in table.itertuples():
        name, sizes = c.scientific.lower().replace(" ", "-"), json.loads(c.sizes)
        words = {
            k: html.escape(str(getattr(c, k) or ""))
            for k in ("english", "scientific", "recordist", "source")
        }
        note = (
            judged.loc[c.scientific]
            if judged is not None and c.scientific in judged.index
            else {"kind": "", "note": ""}
        )
        cards.append(f"""<article><h2>{words["english"]} <i>{words["scientific"]}</i></h2>
<img src="clips/{name}.png" alt="Spectrogram from 0 to 12 kHz">
<audio controls preload="none" src="clips/{name}.mp3"></audio>
<p><b>{html.escape(str(note["kind"]))}</b>. {html.escape(str(note["note"]))}</p>
<p>Recorded by {words["recordist"]}, <a href="{html.escape(c.page)}">{words["source"]}</a>, \
<a href="{links[c.license]}">{"CC0" if c.license == "cc0" else "CC BY"}</a>, shortened, loudness adjusted.</p>
<p class="small">Second {c.start:.1f} to {c.end:.1f} of the recording. Perch: {c.species_share:.0%} this species, next \
{html.escape(c.other.replace("_", " "))} {c.other_share:.0%}. Voice {max(c.in_time, 0):.0f} dB above the pauses, \
{c.loudness:.0f} LUFS. MP3 {sizes["mp3"] // 1000} kB, AAC {sizes["m4a"] // 1000} kB, Opus {sizes["ogg"] // 1000} kB: \
<a href="clips/{name}.m4a">AAC</a>, <a href="clips/{name}.ogg">Opus</a></p></article>""")
    style = """body{font:16px/1.45 system-ui;max-width:1200px;margin:2rem auto;padding:0 1rem;background:#fbfaf6;color:#222}
main{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:1.2rem}
article{background:#fff;border:1px solid #ddd;border-radius:8px;padding:1rem}h2{font-size:1.1rem;margin:0 0 .5rem}
h2 i{font-weight:400;color:#666}img{width:100%;height:130px;border:1px solid #eee}audio{width:100%}p{margin:.4rem 0}
.small{font-size:.8rem;color:#666}"""
    (
        out / "index.html"
    ).write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width"><title>Trial: bird songs</title><style>{style}</style>
<h1>Trial: the voices of {len(cards)} species</h1>
<p>Chosen and cut by a program. Nobody has listened to these clips yet. The type of each voice was judged from its
spectrogram and the notes of the recordist. The spectrograms show 0 to 12 kHz.</p><main>{"".join(cards)}</main></html>""")


def main():
    steps = {"find": find, "measure": measure, "cut": cut, "page": page}
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("steps", nargs="+", choices=steps)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument(
        "--name",
        default="trial",
        help="songs_data/NAME.csv lists the species, and DIR/NAME gets the results",
    )
    parser.add_argument(
        "--files",
        type=int,
        default=8,
        help="Most recordings of a species from iNaturalist",
    )
    args = parser.parse_args()
    out = args.folder / args.name
    out.mkdir(exist_ok=True)
    for step in args.steps:
        steps[step](
            args.folder, out, args.files, pd.read_csv(HERE / f"{args.name}.csv")
        )


if __name__ == "__main__":
    main()
