"""List photos of iNaturalist whose description says that the bird is flying: photo, extension, width, height, license,
observer, family and species.

    python described.py --species SPECIES.parquet --out flying.parquet

SPECIES has the columns species (the number of the taxon) and family. Few birds of a random draw are in flight.
"""

import argparse
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

WORDS = [
    "flight",
    "soaring",
    "volando",
    "en vuelo",
    "in volo",
    "voando",
    "en vol",
    "vuelo",
]
FIELDS = (
    "(id:!t,user:(id:!t),taxon:(id:!t,ancestor_ids:!t),"
    "photos:(id:!t,license_code:!t,url:!t,original_dimensions:(width:!t,height:!t)))"
)
LICENSES = {"cc0": "CC0", "cc-by": "CC-BY"}


def search(words: list[str], family: dict, pages: int = 50) -> pd.DataFrame:
    """Photos of birds whose observation has one of the words in its description or tags, from the newest `pages` pages of
    200 observations for each word. `family` has the family of each species."""
    rows = {}
    for word in words:
        for page in range(1, pages + 1):
            query = {
                "taxon_id": 3,
                "q": word,
                "photo_license": "cc0,cc-by",
                "per_page": 200,
                "page": page,
                "fields": FIELDS,
            }
            url = (
                "https://api.inaturalist.org/v2/observations?"
                + urllib.parse.urlencode(query)
            )
            request = urllib.request.Request(
                url, headers={"User-Agent": "beaker-tools/0.1"}
            )
            with urllib.request.urlopen(request, timeout=60) as answer:
                results = json.load(answer)["results"]
            time.sleep(1.1)
            for each in results:
                taxa = (each.get("taxon") or {}).get("ancestor_ids") or []
                species = next((t for t in reversed(taxa) if t in family), None)
                # The description is more often about the first photos.
                for photo in each["photos"][:2]:
                    size = photo.get("original_dimensions") or {}
                    if photo.get("license_code") in LICENSES and size:
                        rows[photo["id"]] = {
                            "photo": photo["id"],
                            "extension": photo["url"].split("?")[0].rsplit(".", 1)[1],
                            "width": size["width"],
                            "height": size["height"],
                            "license": LICENSES[photo["license_code"]],
                            "observer": each["user"]["id"],
                            "family": family.get(species, "unknown"),
                            "species": species or -1,
                        }
            if len(results) < 200:
                break
        print(word, len(rows), flush=True)
    return pd.DataFrame(rows.values())


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--species", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    family = pd.read_parquet(args.species).set_index("species").family.to_dict()
    search(WORDS, family).to_parquet(args.out, index=False)


if __name__ == "__main__":
    main()
