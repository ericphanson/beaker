# /// script
# dependencies = ["fonttools"]
# ///
"""Makes the font files of beaker from the variable fonts of Google Fonts, without anything that beaker never uses.
Usage: uv run make.py FOLDER_WITH_Literata.ttf_Literata-Italic.ttf_AND_SourceSans3.ttf"""

import sys
from pathlib import Path

from fontTools.subset import Options, Subsetter
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

HERE = Path(__file__).parent
PUNCTUATION = [*range(0x2010, 0x2045), 0x2212]
# For names in Latin script.
LETTERS = [*range(0x20, 0x250), *range(0x2B0, 0x300), *range(0x1E00, 0x1F00), *PUNCTUATION]
# For beaker's own texts, the names of birds, and most European languages. The program of the website only has these.
LATIN = [*range(0x20, 0x180), *range(0x218, 0x21C), *PUNCTUATION, *map(ord, "ʻ⁻←→↵√★")]
FEATURES = ["ccmp", "kern", "liga", "locl", "mark", "mkmk"]
# beaker never sets text vertically, and doesn't show the names of its fonts.
UNUSED = ["BASE", "DSIG", "STAT", "VVAR", "vhea", "vmtx"]


def leave_out_letters(font, letters):
    subsetter = Subsetter(Options(layout_features=FEATURES, notdef_outline=True))
    subsetter.populate(unicodes=letters)
    subsetter.subset(font)


def leave_out_unused(font):
    for tag in UNUSED:
        if tag in font:
            del font[tag]
    font["name"].names = []
    # The other subtables have the same letters.
    tables = font["cmap"].tables
    font["cmap"].tables = [table for table in tables if table.format == 12] or tables


# The values are those in beaker-gui/src/style.rs.
for name, letters, values in [
    ("Literata.ttf", LETTERS, {"wght": 500, "opsz": (18, 36)}),
    ("Literata-Italic.ttf", LETTERS, {"wght": 400, "opsz": 18}),
    ("SourceSans3.ttf", None, {"wght": (400, 600)}),
]:
    font = TTFont(Path(sys.argv[1]) / name)
    leave_out_letters(font, letters or font.getBestCmap())
    font = instantiateVariableFont(font, values)
    leave_out_unused(font)
    font.save(HERE / name)
    font = TTFont(HERE / name)
    leave_out_letters(font, LATIN)
    font.save(HERE / "latin" / name)
