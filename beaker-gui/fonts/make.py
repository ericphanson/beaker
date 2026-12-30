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
from fontTools.varLib.models import normalizeValue, piecewiseLinearMap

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


def leave_out_unused(font, low, high):
    """Leaves out how the outlines change beyond these values of the only axis. The rest stays as it is, because
    rounding other numbers would change pixels."""
    [axis] = font["fvar"].axes
    values = axis.minValue, axis.defaultValue, axis.maxValue
    place = lambda value: piecewiseLinearMap(normalizeValue(value, values), font["avar"].segments[axis.axisTag])
    low, high = place(low), place(high)
    is_used = lambda start, peak, end: peak == 0 or start < high and end > low
    for name, changes in font["gvar"].variations.items():
        font["gvar"].variations[name] = [change for change in changes if is_used(*change.axes[axis.axisTag])]
    tables = [font[tag].table for tag in ("HVAR", "MVAR", "GDEF")]
    for store in filter(None, (getattr(table, "VarStore", None) for table in tables)):
        axes = [region.VarRegionAxis[0] for region in store.VarRegionList.Region]
        used = [is_used(axis.StartCoord, axis.PeakCoord, axis.EndCoord) for axis in axes]
        for data in store.VarData:
            columns = [k for k, region in enumerate(data.VarRegionIndex) if used[region]]
            data.VarRegionIndex = [data.VarRegionIndex[k] for k in columns]
            data.VarRegionCount = len(columns)
            data.Item = [[item[k] for k in columns] for item in data.Item]
        store.prune_regions()
        for data in store.VarData:
            data.calculateNumShorts()
    for tag in UNUSED:
        if tag in font:
            del font[tag]
    font["name"].names = []
    # The other subtables have the same letters.
    tables = font["cmap"].tables
    font["cmap"].tables = [table for table in tables if table.format == 12] or tables


# The values are those in beaker-gui/src/style.rs.
for name, weight, low, high in [
    ("Literata.ttf", 500, 18, 36),
    ("Literata-Italic.ttf", 400, 18, 18),
    ("SourceSans3.ttf", None, 400, 600),
]:
    font = TTFont(Path(sys.argv[1]) / name)
    leave_out_letters(font, LETTERS if weight else font.getBestCmap())
    if weight:
        font = instantiateVariableFont(font, {"wght": weight})
    leave_out_unused(font, low, high)
    font.save(HERE / name)
    font = TTFont(HERE / name)
    leave_out_letters(font, LATIN)
    font.save(HERE / "latin" / name)
