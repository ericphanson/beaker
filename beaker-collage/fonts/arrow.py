# /// script
# dependencies = ["fonttools"]
# ///
"""Adds an arrow to the right to Noto Sans, which doesn't have one. The tags of animations need it. Usage: uv run arrow.py"""

from pathlib import Path

from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont

FILE = Path(__file__).parent / "NotoSans-Regular.ttf"
NAME, LETTER = "arrowright", 0x2192
WIDTH, MARGIN = 1000, 70
# As high as the minus, and as thick as its line
MIDDLE, HALF = 357, 37
HEAD = 215

font = TTFont(FILE, recalcTimestamp=False)
tip = WIDTH - MARGIN
# The head is a corner whose two lines are as thick as the shaft.
slant = HALF * 2**0.5
points = [
    (MARGIN, MIDDLE - HALF),
    (MARGIN, MIDDLE + HALF),
    (tip - slant - HALF, MIDDLE + HALF),
    (tip - HEAD - slant / 2, MIDDLE + HEAD - slant / 2),
    (tip - HEAD + slant / 2, MIDDLE + HEAD + slant / 2),
    (tip, MIDDLE),
    (tip - HEAD + slant / 2, MIDDLE - HEAD - slant / 2),
    (tip - HEAD - slant / 2, MIDDLE - HEAD + slant / 2),
    (tip - slant - HALF, MIDDLE - HALF),
]
pen = TTGlyphPen(None)
pen.moveTo(points[0])
for point in points[1:]:
    pen.lineTo(point)
pen.closePath()
if NAME not in font.getGlyphOrder():
    font.setGlyphOrder([*font.getGlyphOrder(), NAME])
font["glyf"][NAME] = pen.glyph(round=round)
font["hmtx"][NAME] = (WIDTH, MARGIN)
for table in font["cmap"].tables:
    if table.isUnicode() and table.format != 14:
        table.cmap[LETTER] = NAME
font.save(FILE)
