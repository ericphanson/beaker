# /// script
# dependencies = ["fonttools", "uharfbuzz"]
# ///
"""Makes the fonts of titles from the files of Google Fonts: one weight, the Latin alphabet with its accents, and only the
tables that beaker reads. Usage: uv run make.py FOLDER

Without FOLDER, it only makes the fonts of the page with the credits, from those of the GUI."""

import io
import sys
from pathlib import Path

import uharfbuzz as hb
from fontTools.subset import Options, Subsetter
from fontTools.ttLib import TTFont, newTable
from fontTools.ttLib.tables._k_e_r_n import KernTable_format_0
from fontTools.varLib.instancer import instantiateVariableFont

HERE = Path(__file__).parent
# As in the fonts of the GUI, with the apostrophe of Hawaiian names
LETTERS = [*range(0x20, 0x7F), *range(0xA0, 0x180), *range(0x218, 0x21C), *range(0x2010, 0x2045), 0x2BB, 0x2212]
KERNED = [chr(k) for k in range(0x21, 0x7F)] + list("’‘“”–")
# Nobody sees less, in thousandths of an em.
LEAST = 12
FONTS = {
    "antique": ("IMFellEnglish", {}),
    "clean": ("Jost", {"wght": 500}),
    "tall": ("Oswald", {"wght": 500}),
    "poster": ("AbrilFatface", {}),
    "slab": ("AlfaSlabOne", {}),
    "deco": ("Limelight", {}),
    "hand": ("Caveat", {"wght": 700}),
    "script": ("Pacifico", {}),
    "typewriter": ("SpecialElite", {}),
    "playful": ("Grandstander", {"wght": 800}),
    "sign": ("NationalPark", {"wght": 800}),
}
# Those of the page with the credits
GUI = HERE.parent.parent / "beaker-gui/fonts"
PAGE = {
    "literata": ("Literata", {"opsz": 20}),
    "literata-italic": ("Literata-Italic", {}),
    "source-sans": ("SourceSans3", {"wght": 400}),
}
# The words that beaker fills with birds have always been without.
UNKERNED = ["sign"]


def kerning(font):
    """What beaker adds between two letters. The fonts have it in tables that it doesn't read."""
    file = io.BytesIO()
    font.save(file)
    shaper = hb.Font(hb.Face(file.getvalue()))
    letters, names = font.getBestCmap(), font.getGlyphOrder()

    def width(text, is_kerned):
        buffer = hb.Buffer()
        buffer.add_str(text)
        buffer.guess_segment_properties()
        # Ligatures and other forms of letters are left out everywhere.
        features = dict.fromkeys(["liga", "clig", "calt", "rlig", "ccmp", "locl", "dlig"], False)
        hb.shape(shaper, buffer, {**features, "kern": is_kerned})
        glyphs = [names[info.codepoint] for info in buffer.glyph_infos]
        return sum(place.x_advance for place in buffer.glyph_positions), glyphs

    least = LEAST * font["head"].unitsPerEm / 1000
    there = [letter for letter in KERNED if ord(letter) in letters]
    pairs = {}
    for a in there:
        for b in there:
            (kerned, glyphs), (plain, _) = width(a + b, True), width(a + b, False)
            if abs(kerned - plain) >= least and len(glyphs) == 2:
                pairs[letters[ord(a)], letters[ord(b)]] = kerned - plain
    return pairs


folder = [Path(folder) for folder in sys.argv[1:2]]
of_titles = [(name, folder[0] / f"{source}.ttf", axes) for name, (source, axes) in FONTS.items() if folder]
of_page = [(name, GUI / f"{source}.ttf", axes) for name, (source, axes) in PAGE.items()]
for name, source, axes in of_titles + of_page:
    font = TTFont(source, recalcTimestamp=False)
    if axes:
        font = instantiateVariableFont(font, axes, overlap=False)
    for table in font["cmap"].tables:
        if table.isUnicode() and 0x2018 in table.cmap:
            table.cmap.setdefault(0x2BB, table.cmap[0x2018])
    pairs = {} if name in UNKERNED else kerning(font)
    options = Options(layout_features=[], hinting=False, notdef_outline=True, name_IDs=[0], legacy_kern=False)
    options.drop_tables += ["GPOS", "GSUB", "GDEF", "kern", "STAT", "DSIG", "gasp", "meta", "BASE", "MATH"]
    subsetter = Subsetter(options)
    subsetter.populate(unicodes=LETTERS)
    subsetter.subset(font)
    if pairs:
        table = KernTable_format_0()
        table.coverage, table.tupleIndex, table.apple, table.kernTable = 1, None, False, pairs
        font["kern"] = newTable("kern")
        font["kern"].version, font["kern"].kernTables = 0, [table]
    font.save(HERE / f"{name}.ttf")
    print(f"{name}: {len(font.getBestCmap())} letters, {len(pairs)} pairs, {(HERE / f'{name}.ttf').stat().st_size} bytes")
