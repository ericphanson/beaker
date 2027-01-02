#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "httpx>=0.28", "pandas>=2.2", "pyarrow>=17", "pypdf>=5", "python-calamine>=0.3",
# ]
# ///
"""Make the table with the size, the way of life and the food of each species that the library contains, and test it.

    models/species/training/traits.py make --sources DIR
    models/species/training/traits.py test --sources DIR
    models/species/training/traits.py show --sources DIR "Cygnus olor" "Troglodytes aedon"
    models/species/training/traits.py count CROPS.parquet...

`make` writes beaker/src/traits.txt, which has the families, genera and species in the order of
beaker/src/families.txt, and lists the species about which the sources say nothing. `test` compares it with other sources
and with what we expected (traits_expected.csv), and `show` prints how a species was found.
All three download the sources into DIR, unless they are there already. `count` writes traits_photos.csv
from the tables of `pack.py`, in how many photos of a species the detector found more than one bird.

models/species/training/README.md describes the sources, their licenses, and the result.
"""

import argparse
import hashlib
import random
import re
import sys
from collections.abc import Iterable
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pypdf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FAMILIES = ROOT / "beaker/src/families.txt"
TABLE = ROOT / "beaker/src/traits.txt"
PHOTOS = HERE / "traits_photos.csv"
MOVES = HERE / "traits_moves.csv"
EXPECTED = HERE / "traits_expected.csv"

PLOS = "https://journals.plos.org/plosbiology/article/file"
SOURCES = {
    # AVONET, CC BY 4.0, https://doi.org/10.6084/m9.figshare.16586228.v7
    "avonet.xlsx": (
        "https://ndownloader.figshare.com/files/34480856",
        "1445afdcfb6df784010c2ca034544bc8",
    ),
    # EltonTraits 1.0, CC0, https://doi.org/10.6084/m9.figshare.3559887.v1
    "eltontraits.txt": (
        "https://ndownloader.figshare.com/files/5631081",
        "d6197b2cd90ca3ece0a7393abbf8b7fc",
    ),
    # Life-history characteristics of European birds, CC0, https://doi.org/10.5061/dryad.n6k3n. Only for `test`
    "europe.txt": (
        "https://zenodo.org/api/records/4935784/files/Life-history%20characteristics%20of%20European%20birds.txt/content",
        "de5e0321f476ff0e2a8dc8b8b8c7d424",
    ),
    # Protocol S1 of Alerstam et al. 2007, CC BY, https://doi.org/10.1371/journal.pbio.0050197. Only for `test`
    "wingspans.pdf": (
        f"{PLOS}?type=supplementary&id=info:doi/10.1371/journal.pbio.0050197.sd001",
        "a2067b481c96ea972ced3c8ea6441aaa",
    ),
}

# The columns of the European dataset that correspond to ours
EUROPE_DIET = {
    "invertebrates": ["Arthropods_Y", "Other invertebrates_Y"],
    "fish": ["Fish_Y"],
    "meat": ["Other vertebrates_Y"],
    "carrion": ["Carrion_Y"],
    "seeds": ["Granivore_Y"],
    "fruit": ["Frugivore_Y"],
    "plants": ["Folivore_Y"],
}
EUROPE_TREES = ["Deciduous forest", "Coniferous forest", "Woodland"]
EUROPE_HABITAT = {
    "Desert": ["Desert"],
    "Rock": ["Rocks"],
    "Grassland": ["Grassland", "Mountain meadows", "Savanna", "Tundra"],
    "Shrubland": ["Shrub"],
    "Woodland": EUROPE_TREES,
    "Forest": EUROPE_TREES,
    "Human Modified": ["Human settlements"],
    "Wetland": ["Reed", "Swamps", "Freshwater"],
    "Riverine": ["Freshwater"],
    "Coastal": ["Marine"],
    "Marine": ["Marine"],
}
EUROPE_MIGRATION = [
    "Sedentary",
    "Facultative migrant",
    "Short distance migrant",
    "Long distance migrant",
]
# The main food of each niche in AVONET, which has no percentages
NICHES = {
    "Frugivore": ["fruit"],
    "Granivore": ["seeds"],
    "Nectarivore": ["nectar"],
    "Herbivore terrestrial": ["plants"],
    "Herbivore aquatic": ["plants"],
    "Invertivore": ["invertebrates"],
    "Vertivore": ["meat"],
    "Aquatic predator": ["fish", "invertebrates"],
    "Scavenger": ["carrion"],
}
# What beaker calls them
RENAMED = {"riverine": "river", "coastal": "coast", "marine": "sea"}

# AVONET has the species under the names of three checklists. This is the order in which they are tried.
CHECKLISTS = {"AVONET2_eBird": 2, "AVONET1_BirdLife": 1, "AVONET3_BirdTree": 3}

# Species that were split from another one after 2021, or whose names changed too much to be matched by rule.
SAME_AS = """
Apteryx maxima = Apteryx haastii
Lagopus scotica = Lagopus lagopus
Centropus burchellii = Centropus superciliosus
Cacomantis virescens = Cacomantis variolosus
Macropygia albicapilla = Macropygia amboinensis
Anarhynchus atrifrons = Charadrius mongolus
Numenius hudsonicus = Numenius phaeopus
Gygis candida = Gygis alba
Larus vegae = Larus argentatus
Larus mongolicus = Larus argentatus
Eudyptes filholi = Eudyptes chrysocome
Sula brewsteri = Sula leucogaster
Butorides atricapilla = Butorides striata
Butorides sundevalli = Butorides striata
Ardea coromanda = Bubulcus ibis
Ocreatus peruanus = Ocreatus underwoodii
Ocreatus addae = Ocreatus underwoodii
Patagona peruviana = Patagona gigas
Ramosomyia violiceps = Leucolia violiceps
Tyto javanica = Tyto alba
Tyto furcata = Tyto alba
Bubo nacurutu = Bubo virginianus
Ketupa philippensis = Bubo philippensis
Tachyspiza fasciata = Accipiter fasciatus
Astur atricapillus = Accipiter gentilis
Astur melanoleucus = Accipiter melanoleucus
Trogon tenellus = Trogon rufus
Trogon cupreicauda = Trogon rufus
Trogon chrysochloros = Trogon rufus
Pogoniulus uropygialis = Pogoniulus pusillus
Chrysocolaptes socialis = Chrysocolaptes guttacristatus
Vini solitaria = Phigys solitarius
Psitteuteles pusillus = Parvipsitta pusilla
Psitteuteles porphyrocephalus = Parvipsitta porphyrocephala
Lepidothrix velutina = Lepidothrix coronata
Pogonotriccus difficilis = Phylloscartes difficilis
Camptostoma flaviventre = Camptostoma obsoletum
Camptostoma pusillum = Camptostoma obsoletum
Camptostoma napaeum = Camptostoma obsoletum
Camptostoma sclateri = Camptostoma obsoletum
Nesotriccus murinus = Phaeomyias murina
Mitrephanes aurantiiventris = Mitrephanes phaeocercus
Sakesphoroides cristatus = Sakesphorus cristatus
Xenops mexicanus = Xenops minutus
Automolus cervinigularis = Automolus ochrolaemus
Sericornis maculatus = Sericornis frontalis
Coracina larutensis = Coracina javensis
Vireo swainsoni = Vireo gilvus
Oriolus consobrinus = Oriolus xanthonotus
Pachycephala calliope = Pachycephala macrorhyncha
Rhipidura semicollaris = Rhipidura rufifrons
Rhipidura versicolor = Rhipidura rufifrons
Dicrurus palawanensis = Dicrurus hottentottus
Diphyllodes magnificus = Cicinnurus magnificus
Corvus philippinus = Corvus macrorhynchos
Corvus celebensis = Corvus enca
Corvus pusillus = Corvus enca
Corypha athi = Mirafra africana
Cecropis melanocrissus = Cecropis daurica
Cecropis rufula = Cecropis daurica
Arizelocichla kikuyuensis = Arizelocichla nigriceps
Paradoxornis aemodius = Conostoma aemodium
Suthora davidiana = Neosuthora davidiana
Suthora atrosuperciliaris = Chleuasicus atrosuperciliaris
Suthora alphonsiana = Sinosuthora alphonsiana
Suthora webbiana = Sinosuthora webbiana
Pomatorhinus bornensis = Pomatorhinus montanus
Erythrogenys imberbis = Erythrogenys erythrogenys
Pellorneum capistratoides = Pellorneum capistratum
Cistothorus paludicola = Cistothorus palustris
Troglodytes musculus = Troglodytes aedon
Gracupica floweri = Gracupica contra
Turdus erythropleurus = Turdus poliocephalus
Turdus javanicus = Turdus poliocephalus
Turdus papuensis = Turdus poliocephalus
Turdus phaeopygus = Turdus albicollis
Copsychus leggei = Copsychus malabaricus
Muscicapa tyrrhenica = Muscicapa striata
Erithacus superbus = Erithacus rubecula
Enicurus sinensis = Enicurus leschenaulti
Enicurus borneensis = Enicurus leschenaulti
Myophonus flavirostris = Myophonus caeruleus
Tarsiger formosanus = Tarsiger indicus
Oenanthe halophila = Oenanthe lugens
Cinnyris ornatus = Cinnyris jugularis
Cinnyris frenatus = Cinnyris jugularis
Cinnyris aurora = Cinnyris jugularis
Anthus australis = Anthus novaeseelandiae
Anthus chii = Anthus lutescens
Anthus japonicus = Anthus rubescens
Fringilla spodiogenys = Fringilla coelebs
Fringilla moreletti = Fringilla coelebs
Fringilla maderensis = Fringilla coelebs
Fringilla canariensis = Fringilla coelebs
Sturnella lilianae = Sturnella magna
Diglossa melanopis = Diglossa cyanea
"""

# Masses that can't be right, such as 82 g for the Band-bellied Owl. We looked at all species whose mass differed by a
# factor of three from what the length of the wing suggests. Most of the others are flightless or have short wings.
WRONG_MASSES = [
    "Anarhynchus thoracicus",
    "Prosopeia personata",
    "Pulsatrix melanota",
    "Yungipicus temminckii",
]

# The columns of EltonTraits with the percentages of each kind of food, and of each layer where a species looks for it.
# Vunk is "vertebrates-general or unknown", so a few of them may be fish.
SHARES = {
    "diet": {
        "invertebrates": ["Diet-Inv"],
        "fish": ["Diet-Vfish"],
        "meat": ["Diet-Vend", "Diet-Vect", "Diet-Vunk"],
        "carrion": ["Diet-Scav"],
        "seeds": ["Diet-Seed"],
        "fruit": ["Diet-Fruit"],
        "nectar": ["Diet-Nect"],
        "plants": ["Diet-PlantO"],
    },
    "foraging": {
        "water": ["ForStrat-watbelowsurf", "ForStrat-wataroundsurf"],
        "ground": ["ForStrat-ground"],
        "understory": ["ForStrat-understory"],
        "midstory": ["ForStrat-midhigh"],
        "canopy": ["ForStrat-canopy"],
        "air": ["ForStrat-aerial"],
    },
}

# The letters in the table. Habitat and migration are columns of AVONET.
LETTERS = {
    "life": {
        "swimmer": "s",
        "diver": "d",
        "wader": "w",
        "ground": "g",
        "percher": "p",
        "flyer": "f",
        "mixed": "m",
    },
    "gait": {"walks": "w", "runs": "r", "hops": "h", "climbs": "c", "barely": "b"},
    "flight": {
        "flaps": "f",
        "bounds": "b",
        "glides": "g",
        "soars": "s",
        "hovers": "h",
        "never": "n",
    },
    "is_nocturnal": {True: "n", False: "d"},
    "habitat": {
        "Desert": "d",
        "Rock": "r",
        "Grassland": "g",
        "Shrubland": "s",
        "Woodland": "w",
        "Forest": "f",
        "Human Modified": "h",
        "Wetland": "m",
        "Riverine": "v",
        "Coastal": "c",
        "Marine": "o",
    },
    "migration": {1: "s", 2: "p", 3: "m"},
}
UNKNOWN = "?"

# Heavier birds don't bound, whatever the table of moves says
MOST_THAT_BOUND = 200  # g


def fetch(folder: Path, name: str) -> Path:
    url, md5 = SOURCES[name]
    path = folder / name
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        answer = httpx.get(url, follow_redirects=True, timeout=300)
        path.write_bytes(answer.raise_for_status().content)
    if hashlib.md5(path.read_bytes()).hexdigest() != md5:
        sys.exit(f"{path} isn't the expected file. Delete it to download it again")
    return path


def read_names() -> pd.DataFrame:
    """The families, genera and species of beaker, in the order in which families.rs counts them."""
    rows, order, family = {}, "", ""
    for line in FAMILIES.read_text().splitlines():
        if "\t" in line:
            family = line.split("\t")[0]
            rows.setdefault(family, (order, family, "", "family"))
        elif " " in line:
            genus, *species = line.split(" ")
            rows.setdefault(genus, (order, family, genus, "genus"))
            for name in species:
                row = (order, family, genus, "species")
                rows.setdefault(f"{genus} {name}", row)
        else:
            order = line
    columns = ["order", "family", "genus", "rank"]
    return pd.DataFrame.from_dict(rows, orient="index", columns=columns)


def stem(name: str) -> str:
    """The second word of a species without its ending, which changes with the gender of the genus."""
    word = name.split(" ")[1]
    ending = r"(us|um|a|is|e|er|ra|rum|os|on|i|ii|ae)$"
    return re.sub(ending, "", word) if len(word) > 4 else word


def read_sources(folder: Path) -> pd.DataFrame:
    """AVONET, with one row for each name of a species in each checklist, and what EltonTraits says about its food."""
    book = fetch(folder, "avonet.xlsx")
    sheets = pd.read_excel(
        book,
        sheet_name=[
            *CHECKLISTS,
            "BirdLife-eBird crosswalk",
            "BirdLife–BirdTree crosswalk",
        ],
        engine="calamine",
    )
    ebird = sheets["BirdLife-eBird crosswalk"].groupby("Species2").Species1
    ebird = ebird.agg(list).to_dict()
    birdtree = sheets["BirdLife–BirdTree crosswalk"].groupby("Species1").Species3
    birdtree = birdtree.agg(list).to_dict()
    parts = []
    for sheet, number in CHECKLISTS.items():
        part = sheets[sheet].rename(
            columns={f"Species{number}": "name", f"Family{number}": "family"}
        )
        part["checklist"] = sheet.split("_")[1]
        parts.append(part)
    birds = pd.concat(parts, ignore_index=True)

    elton = pd.read_csv(
        fetch(folder, "eltontraits.txt"), sep="\t", encoding="latin1"
    ).dropna(subset="Scientific")
    elton = elton.set_index("Scientific")
    names = [name_in(elton.index, name, ebird, birdtree) for name in birds.name]
    places = {"below": "watbelowsurf", "around": "wataroundsurf", "ground": "ground"}
    for ours, theirs in places.items():
        birds[ours] = elton[f"ForStrat-{theirs}"].reindex(names).fillna(0).to_numpy()
    birds["is_nocturnal"] = (elton.Nocturnal.reindex(names) == 1).to_numpy()
    for group, kinds in SHARES.items():
        for kind, columns in kinds.items():
            birds[f"{group} {kind}"] = elton[columns].sum(axis=1).reindex(names).array
    birds["certainty"] = elton["Diet-Certainty"].reindex(names).array

    birds = birds.rename(columns={"Habitat": "habitat", "Migration": "migration"})
    # A few species only have a habitat in one of the checklists.
    usual = birds.groupby("name").habitat.transform("first")
    birds["habitat"] = birds.habitat.fillna(usual)
    return birds


def name_in(elton: pd.Index, name: str, ebird: dict, birdtree: dict) -> str | None:
    """The name in EltonTraits, which has those of BirdTree. AVONET leads from the names of eBird to those of BirdLife,
    and from there to BirdTree. If there are several, the one with the same second word is the same species."""
    if name in elton:
        return name
    lists = ebird.get(name, [name])
    others = [other for one in lists for other in [*birdtree.get(one, []), one]]
    others = [other for other in others if other in elton]
    same = [other for other in others if stem(other) == stem(name)]
    return next(iter(same or others), None)


def match(names: pd.DataFrame, birds: pd.DataFrame) -> pd.DataFrame:
    """The row of `birds` for each species, and how it was found."""
    by_name = {name: row for row, name in reversed(list(birds.name.items()))}
    by_stem = {}
    for row, name, *key in birds[["name", "checklist", "family"]].itertuples():
        by_stem.setdefault((*key, stem(name)), []).append(row)
    same_as = dict(line.split(" = ") for line in SAME_AS.strip().splitlines())
    species = names[names["rank"] == "species"]
    found = []
    for name, family in species.family.items():
        lists = birds.checklist.unique()
        moved = [by_stem.get((key, family, stem(name)), []) for key in lists]
        # If there are two, or if beaker has the other one as well, it is another species.
        moved = [
            rows[0]
            for rows in moved
            if len(rows) == 1 and birds.name[rows[0]] not in names.index
        ]
        ways = [
            ("entered by hand", by_name.get(same_as.get(name))),
            ("same name", by_name.get(name)),
            ("moved to another genus", next(iter(moved), None)),
        ]
        found.append(next((way for way in ways if way[1] is not None), ("none", None)))
    return pd.DataFrame(found, index=species.index, columns=["way", "row"])


def estimated(birds: pd.DataFrame, genus: pd.Series) -> pd.Series:
    """The mass in grams that the length of the wing suggests, compared with other species of the genus."""
    # Mass increases with the power 2.8 of the length of the wing.
    size = birds.wing**2.8
    return size * (birds.mass / size).groupby(genus).transform("median")


def way_of_life(bird: pd.Series, family: str) -> str:
    """From the primary lifestyle in AVONET, and from where the species feeds according to EltonTraits, in percent
    of its food: below or at the surface of water, or on the ground."""
    wet = bird.below + bird.around
    dives = bird.below >= bird.around
    match bird["Primary.Lifestyle"]:
        case "Aquatic":
            # EltonTraits says that loons feed at the surface, and pelicans below it.
            dives = family == "Gaviidae" or (dives and family != "Pelecanidae")
            return "diver" if dives else "swimmer"
        case "Generalist" if wet >= 60 and bird.ground < 40:
            return "diver" if dives else "swimmer"
        case "Generalist":
            return "mixed"
        case "Terrestrial" if wet >= 40:
            return "swimmer" if family == "Anatidae" else "wader"
        case "Terrestrial":
            return "ground"
        case "Insessorial":
            return "percher"
        case "Aerial":
            return "flyer"
        case other:
            sys.exit(f"unknown lifestyle {other}")


def build(folder: Path) -> pd.DataFrame:
    names = read_names()
    birds = read_sources(folder)
    found = match(names, birds)
    print(found.way.value_counts().to_string(), "\n")
    missing = found.index[found.row.isna()]
    if len(missing):
        sys.exit(f"AVONET has no {', '.join(missing)}. Add them to SAME_AS")
    table = birds.loc[found.row].set_index(found.index)
    table = table.rename(columns={"Mass": "mass", "Wing.Length": "wing"})
    table["way"] = found.way
    of = names.loc[table.index]
    is_wrong = table.index.isin(WRONG_MASSES)
    table["mass"] = table.mass.where(~is_wrong, estimated(table, of.genus))
    table["life"] = [
        way_of_life(row, of.family[name]) for name, row in table.iterrows()
    ]

    moves = pd.read_csv(MOVES, index_col="name")
    for column in moves:
        lookup = [table.index, of.genus, of.family, of.order]
        known = moves[column].to_dict()
        table[column] = [
            next(known[key] for key in keys if key in known)
            for keys in zip(*lookup, strict=True)
        ]
    is_heavy = table.mass > MOST_THAT_BOUND
    table.loc[(table.flight == "bounds") & is_heavy, "flight"] = "flaps"

    # A species with few photos gets a value closer to that of its family.
    photos = pd.read_csv(PHOTOS, index_col="name").reindex(table.index).fillna(0)
    shares = photos.groupby(of.family).transform("sum")
    usual = (shares.with_others + 1) / (shares.photos + 10)
    table["company"] = (photos.with_others + 10 * usual) / (photos.photos + 10)

    numbers = ["mass", "wing", "company"]
    classes = list(LETTERS)
    shares = [f"{group} {kind}" for group, kinds in SHARES.items() for kind in kinds]
    for column in [shares[0], "habitat", "migration"]:
        unknown = table.index[table[column].isna()]
        print(f"no {column.split()[0]}: {', '.join(unknown) or 'none'}")
    others = ["way", "name", "certainty", "Trophic.Niche"]
    rows = [table[[*others, *numbers, *classes, *shares]]]
    for rank in ["genus", "family"]:
        groups = table.groupby(of[rank])
        most = groups[classes].agg(lambda values: values.mode().get(0))
        rows.append(
            pd.concat([groups[numbers].median(), most, groups[shares].mean()], axis=1)
        )
    return names[["rank"]].join(pd.concat(rows))


def written(table: pd.DataFrame) -> str:
    """A line for each column, with a character for each row, which compresses to half the size of a normal table. The
    lines with the food have a character for each kind and row. beaker/src/traits.rs reads it."""

    def levels(values: Iterable[float]) -> str:
        return "".join(chr(ord("!") + round(max(value, 0))) for value in values)

    def shares(group: str) -> str:
        # In tenths, like in the source. Unknown ones are all 0
        columns = [f"{group} {kind}" for kind in SHARES[group]]
        return levels(table[columns].fillna(0).to_numpy().ravel() / 10)

    lines = [
        # In steps of 20% and 7%. Both change the size of a drawn bird by at most 4%.
        levels(np.log(table.mass) / np.log(1.2)),
        levels(np.log(table.wing / 20) / np.log(1.07)),
        levels(10 * table.company**0.5),
        *(
            "".join(table[column].map(letters).fillna(UNKNOWN))
            for column, letters in LETTERS.items()
        ),
        *map(shares, SHARES),
    ]
    return "\n".join(lines) + "\n"


def make(args: argparse.Namespace) -> None:
    table = build(args.sources)
    TABLE.write_text(written(table))
    print(f"{len(table)} families, genera and species in {TABLE}")


def show(args: argparse.Namespace) -> None:
    table = build(args.sources)
    print(table.loc[args.names].T.to_string())


def count(args: argparse.Namespace) -> None:
    photos = pd.concat(
        pd.read_parquet(path, columns=["photo", "label", "birds"])
        for path in args.crops
    )
    photos = photos[photos.label >= 0].drop_duplicates("photo")
    listed = pd.read_csv(args.species, sep="\t", header=None, keep_default_na=False)
    birds = photos.groupby("label").birds
    table = pd.DataFrame(
        {"photos": birds.size(), "with_others": birds.agg(lambda n: (n > 1).sum())}
    )
    table.index = pd.Index(listed[0].iloc[table.index], name="name")
    table.to_csv(PHOTOS)
    print(f"{len(photos)} photos of {len(table)} species in {PHOTOS}")


def test(args: argparse.Namespace) -> None:
    table = build(args.sources)

    # Mean wingspans in meters, after the mean mass and before the mean area of the wings
    pages = pypdf.PdfReader(fetch(args.sources, "wingspans.pdf")).pages
    row = r"(?m)^([A-Z][a-z]+ [a-z]+).* \d*\.\d{3} \d+ (\d\.\d+) \d+ \d\.\d+ *$"
    spans = re.findall(row, "\n".join(page.extract_text() for page in pages))
    spans = pd.Series({name: 100 * float(span) for name, span in spans})
    both = table.join(spans.rename("span"), how="inner")
    fit("wingspan in cm", both.span, both[["wing", "mass"]])
    report("wingspan", 0.55 * both.wing**0.793 * both.mass**0.105, both.span)

    europe = pd.read_csv(
        fetch(args.sources, "europe.txt"), sep="\t", encoding="latin1"
    ).set_index("Species")
    compare_ways(table, europe)
    compare_expected(table)
    compare_niches(table)

    both = table.join(europe, how="inner")
    length = pd.to_numeric(both.LengthU_MEAN)
    fit("length in cm", length, both[["mass"]])
    report("length", 5.3 * both.mass**0.34, length)

    social = both["Association outside the breeding season"]
    both = both[social.isin(["GR", "SO"])]
    flocks = (both["Association outside the breeding season"] == "GR").to_numpy()
    company = both.company.to_numpy()
    half = np.array([random.Random(name).random() < 0.5 for name in both.index])
    limits = np.arange(0.02, 0.4, 0.01)
    right = [((company > limit) == flocks)[half].mean() for limit in limits]
    limit = limits[int(np.argmax(right))]
    print(f"\nin flocks if company is over {limit:.2f}")
    for part, chosen in {"chosen on": half, "tested on": ~half}.items():
        says, truth = company[chosen] > limit, flocks[chosen]
        print(
            f"{part} {chosen.sum()} species: {(says == truth).mean():.0%} right, "
            f"{says[truth].mean():.0%} of {truth.sum()} that flock, "
            f"{says[~truth].mean():.0%} of {(~truth).sum()} solitary ones"
        )


def main_kinds(table: pd.DataFrame, group: str) -> pd.Series:
    """The kinds of food, or the layers, with the largest percentage. Several can have the same."""
    shares = table[[f"{group} {kind}" for kind in SHARES[group]]].set_axis(
        list(SHARES[group]), axis=1
    )
    largest = shares.eq(shares.max(axis=1), axis=0)
    return largest.apply(lambda row: " ".join(row.index[row]), axis=1)


def compare_ways(table: pd.DataFrame, europe: pd.DataFrame) -> None:
    """Diet, habitat and migration compared with the yes and no of the European dataset."""
    both = table.join(europe.loc[~europe.index.duplicated()], how="inner")
    print(f"\n{len(both)} species of Europe. At least 10% of the food, according to")
    print(f"{'':15}{'both':>6}{'only us':>9}{'only them':>11}{'neither':>9}")
    for kind, columns in EUROPE_DIET.items():
        ours = both[f"diet {kind}"] >= 10
        theirs = (both[columns] == 1).any(axis=1)
        counts = [ours & theirs, ours & ~theirs, ~ours & theirs, ~ours & ~theirs]
        print("{:15}{:6}{:9}{:11}{:9}".format(kind, *(part.sum() for part in counts)))

    for limit in [10, 30]:
        pairs = [
            (both[f"diet {kind}"] >= limit, (both[columns] == 1).any(axis=1))
            for kind, columns in EUROPE_DIET.items()
        ]
        agree = sum((ours & theirs).sum() for ours, theirs in pairs)
        found = agree / sum(theirs.sum() for _, theirs in pairs)
        right = agree / sum(ours.sum() for ours, _ in pairs)
        print(f"With at least {limit}% in ours: {right:.0%} right, {found:.0%} found")

    print("\nIs our habitat one of those in which they breed?")
    theirs = {
        habitat: (both[columns] == 1).any(axis=1)
        for habitat, columns in EUROPE_HABITAT.items()
    }
    ours = both.habitat.dropna()
    agrees = pd.Series({name: theirs[habitat][name] for name, habitat in ours.items()})
    print(agrees.groupby(ours).agg(["sum", "size"]).to_string())
    print(f"{agrees.mean():.0%} of {len(agrees)}")

    def farthest(bird: pd.Series) -> str:
        ways = [way for way in EUROPE_MIGRATION if bird[way] == 1]
        return "both" if "Sedentary" in ways[:-1] else ways[-1] if ways else "unknown"

    kinds = both.migration.map({1: "sedentary", 2: "partial", 3: "migratory"})
    print("\n" + pd.crosstab(kinds, both.apply(farthest, axis=1)).to_string())


def compare_niches(table: pd.DataFrame) -> None:
    """Species of which AVONET says that at least 60% of their food is of a kind that they never eat according to
    EltonTraits."""
    known = table[table["diet seeds"].notna() & table["Trophic.Niche"].isin(NICHES)]
    shares = pd.Series(
        {
            name: sum(bird[f"diet {kind}"] for kind in NICHES[bird["Trophic.Niche"]])
            for name, bird in known.iterrows()
        }
    )
    print(
        f"\nThe main food in AVONET is at least 40% of the diet for {(shares >= 40).mean():.0%} of {len(shares)}"
    )
    print(f"species, and not in the diet of {', '.join(shares.index[shares == 0])}")


def compare_expected(table: pd.DataFrame) -> None:
    """The differences from what we expected of 100 species before we looked at the table. An expectation can have
    several kinds, and a main one in the table has to be among them."""
    expected = pd.read_csv(EXPECTED, index_col="name")
    ours = table.loc[expected.index]
    migration = {1: "sedentary", 2: "partial", 3: "migratory"}
    found = {
        "diet": main_kinds(ours, "diet"),
        "foraging": main_kinds(ours, "foraging"),
        "habitat": ours.habitat.str.lower().str.replace(" ", "_").replace(RENAMED),
        "migration": ours.migration.map(migration),
    }
    for column, values in found.items():
        is_expected = [
            not set(value.split()).isdisjoint(kinds.split())
            for value, kinds in zip(values, expected[column], strict=True)
        ]
        differs = ~pd.Series(is_expected, index=expected.index)
        for chosen, group in differs.groupby(expected.chosen == "random"):
            where = "drawn at random" if chosen else "common ones"
            print(
                f"\n{column}: as expected for {(~group).sum()} of {len(group)} {where}"
            )
            for name in group.index[group]:
                print(f"  {name}: {values[name]}, and not {expected[column][name]}")


def fit(name: str, values: pd.Series, by: pd.DataFrame) -> None:
    logs = np.column_stack([np.ones(len(by)), np.log(by)])
    first, *powers = np.linalg.lstsq(logs, np.log(values.to_numpy()))[0]
    terms = [f"{of}^{power:.3f}" for of, power in zip(by, powers, strict=True)]
    print(f"\n{name}, best fit: {np.exp(first):.3f} {' '.join(terms)}")


def report(name: str, ours: pd.Series, theirs: pd.Series) -> None:
    error = np.log(ours / theirs)
    print(
        f"{name}, as in traits.rs, {len(error)} species: off by {error.mean():+.1%} on average, with a standard "
        f"deviation of {error.std():.1%}. 95% are within {error.abs().quantile(0.95):.0%}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(required=True)
    for function in [make, test, show]:
        command = commands.add_parser(function.__name__)
        command.add_argument("--sources", type=Path, required=True)
        command.set_defaults(run=function)
        if function is show:
            command.add_argument("names", nargs="+")
    command = commands.add_parser("count")
    command.add_argument("crops", type=Path, nargs="+")
    command.add_argument(
        "--species", type=Path, default=ROOT / "beaker-gui/assets/species.txt"
    )
    command.set_defaults(run=count)
    args = parser.parse_args()
    args.run(args)
