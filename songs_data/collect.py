#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["httpx>=0.28", "duckdb>=1.1", "pandas>=2.2", "pyarrow>=17"]
# ///
"""List the recordings of birds in open collections, with the license of each recording.

    songs_data/collect.py inaturalist|xeno-canto|gbif|commons|wabad ... --folder DIR

Each source becomes DIR/NAME.parquet. From iNaturalist, only the number of observations for each species, license and
continent is fetched. All answers are kept in DIR/cache. No sound is downloaded.
"""

import argparse
import html
import re
import subprocess
from pathlib import Path

import duckdb
import pandas as pd
from polite import Polite

COLUMNS = [
    "source",
    "id",
    "scientific",
    "license",
    "kind",
    "rating",
    "others",
    "recordist",
    "page",
    "file",
    "country",
]

INAT = "https://api.inaturalist.org/v1/observations/species_counts"
LICENSES = [
    "cc0",
    "cc-by",
    "cc-by-sa",
    "cc-by-nc",
    "cc-by-nc-sa",
    "cc-by-nd",
    "cc-by-nc-nd",
]
CONTINENTS = {
    "Africa": 97392,
    "Asia": 97395,
    "Europe": 97391,
    "North America": 97394,
    "Oceania": 97393,
    "South America": 97389,
}

GBIF = "https://api.gbif.org/v1/occurrence/search"
# The datasets with more than 30 recordings of birds. Xeno-canto and iNaturalist are fetched from other places. Three
# large ones are left out: the Borror Laboratory (43,863), which has a CC0 dataset but "Copyright Borror Lab" on each
# recording; the Humboldt Institute (18,930), where no recording has a license; and Observation.org (126,664), where 7 of
# the first 13,093 recordings are CC0 and nearly all others NC or ND.
DATASETS = {
    "b7ec1bf8-819b-11e2-bad2-00145eb45e9a": "Animal Sound Archive",
    "62ad511d-d298-4fd7-80e7-f5d5bd32299e": "MVZ",
    "e3b959d6-fcbe-4a28-a166-e4a807c340a0": "MVZ",
    "7ebef267-9d72-4c21-a276-cc84281a8590": "NatureMapr",
    "e382d777-53d3-43bd-88f6-54478ec0bd18": "Acoustic monitoring Colombia",
    "4b15eab0-67e6-42c6-bc1a-9bb44354d837": "Estonian Ornithological Society",
    "cb6e66f1-3056-404d-a341-bb856762c57c": "My naturesounds",
}

XENO_CANTO = (
    "https://api.biodiversitydata.nl/v2/specimen/dwca/getDataSet/wildlife-sounds-birds"
)
COMMONS = "https://commons.wikimedia.org/w/api.php"
WABAD = "https://zenodo.org/api/records/17293588/files/Pooled%20annotations.csv/content"


def license_of(text) -> str:
    """`cc0`, `cc-by`, `cc-by-sa`, ... or `other` for everything that isn't one of the usual licenses."""
    text = text.lower().replace("_", "-") if isinstance(text, str) else ""
    if re.search(r"publicdomain|public domain|cc-?0|\bpd\b|zero", text):
        return "cc0"
    found = re.search(r"\bby((?:[- ]nc)?(?:[- ](?:sa|nd))?)\b", text)
    return "cc-by" + found[1].replace(" ", "-") if found else "other"


def kind_of(text) -> str:
    """`song`, `call`, `both`, `other` for drumming and wings, or an empty string."""
    text = text.lower() if isinstance(text, str) else ""
    song = bool(re.search(r"\b(song|sings?|singing|gesang|canto|zang)\b", text))
    call = bool(re.search(r"\b(calls?|calling|rufe?|llamada|roep)\b", text))
    if song or call:
        return "both" if song and call else "song" if song else "call"
    return "other" if re.search(r"drum|wing|mechanical|beak|bill", text) else ""


def inaturalist(web: Polite, folder: Path) -> pd.DataFrame:
    rows = []
    base = {"taxon_id": 3, "quality_grade": "research", "per_page": 500}
    wanted = [
        ("sounds", name, {"sounds": "true", "sound_license": name}) for name in LICENSES
    ]
    wanted += [("sounds", "any", {"sounds": "true"})]
    wanted += [
        ("continent", name, {"place_id": place}) for name, place in CONTINENTS.items()
    ]
    for what, name, extra in wanted:
        page, total = 1, 1
        while (page - 1) * 500 < total:
            answer = web.json(INAT, base | extra | {"page": page})
            total, page = answer["total_results"], page + 1
            rows += [
                (what, name, r["taxon"]["id"], r["taxon"]["name"], r["count"])
                for r in answer["results"]
            ]
        print(what, name, total, flush=True)
    return pd.DataFrame(
        rows, columns=["what", "name", "taxon", "scientific", "observations"]
    )


def xeno_canto(web: Polite, folder: Path) -> pd.DataFrame:
    here = folder / "sources/xc"
    if not (here / "Multimedia.txt").exists():
        here.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["unzip", "-qo", web.get(XENO_CANTO, suffix=".zip"), "-d", here], check=True
        )
    options = (
        "header=true, all_varchar=true, quote='\"', escape='\"', max_line_size=20000000"
    )
    duckdb.sql("set threads=2")
    table = duckdb.sql(f"""
        SELECT 'Xeno-canto' AS source, o.catalogNumber AS id, o.genus || ' ' || o.specificEpithet AS scientific,
            m.license, o.behavior AS kind, try_cast(m.Rating AS FLOAT) AS rating, o."Associated Taxa" AS others,
            m.creator AS recordist, 'https://xeno-canto.org/' || o.catalogNumber[3:] AS page, m.accessURI AS file, o.country
        FROM read_csv('{here}/Multimedia.txt', {options}) m
        JOIN read_csv('{here}/Occurrence.txt', {options}) o ON o.id = m.CoreId
        WHERE m.type = 'Sound' AND o.genus <> 'Mystery'
    """).df()
    table["kind"] = table.kind.map(kind_of)
    return table


def gbif(web: Polite, folder: Path) -> pd.DataFrame:
    rows = []
    for key, source in DATASETS.items():
        query = {"mediaType": "Sound", "classKey": 212, "datasetKey": key, "limit": 300}
        count = web.json(GBIF, query | {"limit": 0})["count"]
        offset, done = 0, False
        while not done:
            answer = web.json(GBIF, query | {"offset": offset})
            offset, done = offset + 300, answer["endOfRecords"]
            for r in answer["results"]:
                for m in r["media"]:
                    if m.get("type") != "Sound" or not r.get("species"):
                        continue
                    text = " ".join(
                        str(x)
                        for x in (
                            r.get("behavior"),
                            r.get("occurrenceRemarks"),
                            m.get("description"),
                        )
                        if x
                    )
                    who = (
                        m.get("creator") or m.get("rightsHolder") or r.get("recordedBy")
                    )
                    page = (
                        r.get("references")
                        or m.get("references")
                        or f"https://www.gbif.org/occurrence/{r['key']}"
                    )
                    rows.append((source, str(r["key"]), r["species"], m.get("license"), kind_of(text), None, None,
                                 who, page, m.get("identifier"), r.get("country")))  # fmt: skip
        print(source, count, len(rows), flush=True)
    return pd.DataFrame(rows, columns=COLUMNS)


def commons(web: Polite, folder: Path) -> pd.DataFrame:
    rows, more = [], {}
    fixed = {
        "format": "json", "formatversion": 2, "action": "query", "generator": "search", "gsrnamespace": 6,
        "gsrsearch": 'filetype:audio deepcategory:"Sounds of birds"', "gsrlimit": 50, "gsrsort": "create_timestamp_asc",
        "prop": "imageinfo|categories", "cllimit": "max", "iiprop": "url|extmetadata|size|mime", "maxlag": 5,
        "iiextmetadatafilter": "LicenseShortName|Artist|ImageDescription",
    }  # fmt: skip
    while True:
        answer = web.json(COMMONS, fixed | more)
        for p in answer.get("query", {}).get("pages", []):
            if "imageinfo" not in p:
                continue
            info = p["imageinfo"][0]
            meta = {
                k: html.unescape(re.sub("<[^>]+>", " ", str(v["value"])))
                for k, v in info["extmetadata"].items()
            }
            names = " | ".join(
                [p["title"]] + [c["title"] for c in p.get("categories", [])]
            )
            rows.append(("Wikimedia Commons", p["title"], names, meta.get("LicenseShortName"),
                         kind_of(p["title"] + " " + meta.get("ImageDescription", "")), None, None,
                         " ".join(meta.get("Artist", "").split())[:120], info["descriptionurl"], info["url"], None))  # fmt: skip
        more = answer.get("continue")
        if not more:
            break
    return pd.DataFrame(rows, columns=COLUMNS).drop_duplicates("id")


def wabad(web: Polite, folder: Path) -> pd.DataFrame:
    return pd.read_csv(
        web.get(WABAD, suffix=".csv"), sep=None, engine="python", encoding="utf-8-sig"
    )


def main():
    sources = {
        "inaturalist": inaturalist,
        "xeno-canto": xeno_canto,
        "gbif": gbif,
        "commons": commons,
        "wabad": wabad,
    }
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("sources", nargs="+", choices=sources)
    parser.add_argument("--folder", type=Path, required=True)
    args = parser.parse_args()
    web = Polite(args.folder / "cache")
    for name in args.sources:
        table = sources[name](web, args.folder)
        if "license" in table:
            table["license_text"] = table.license
            table["license"] = table.license.map(license_of)
        table.to_parquet(args.folder / f"{name}.parquet")
        print(name, len(table), "rows", flush=True)


if __name__ == "__main__":
    main()
