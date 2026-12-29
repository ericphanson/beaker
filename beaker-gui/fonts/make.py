# /// script
# dependencies = ["fonttools"]
# ///
"""Makes the two Literata files from the variable fonts of Google Fonts: one weight, and letters for names in
Latin script. Usage: uv run make.py FOLDER_WITH_Literata.ttf_AND_Literata-Italic.ttf"""

import sys
from pathlib import Path

from fontTools.subset import Options, Subsetter
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

LETTERS = [*range(0x20, 0x250), *range(0x2B0, 0x300), *range(0x1E00, 0x1F00), *range(0x2010, 0x2045), 0x2212]

for name, weight in [("Literata.ttf", 500), ("Literata-Italic.ttf", 400)]:
    font = TTFont(Path(sys.argv[1]) / name)
    subsetter = Subsetter(Options(layout_features=["kern", "liga", "mark", "ccmp", "locl"]))
    subsetter.populate(unicodes=LETTERS)
    subsetter.subset(font)
    font = instantiateVariableFont(font, {"wght": weight})
    font.save(Path(__file__).parent / name)
