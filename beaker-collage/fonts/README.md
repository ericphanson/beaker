# Fonts

All three fonts are available under the Open Font License (see [OFL.txt](OFL.txt), which has the copyright notice of
Noto Sans; those of the others are in the font files).

- `NotoSans-Regular.ttf` is from https://fonts.google.com/noto/specimen/Noto+Sans. Beaker also uses it to label boxes.
- `Alegreya-Medium.ttf`, for captions, is from https://github.com/huertatipografica/Alegreya.
- `NationalPark-ExtraBold.ttf`, for words that are filled with birds, is from https://github.com/benhoepner/National-Park.

Beaker draws single letters, so Noto Sans has all characters but none of its layout tables:
`pyftsubset NotoSans-Regular.ttf --unicodes='*' --layout-features= --output-file=smaller.ttf`.

The last two were reduced to one weight and to the Latin alphabet with fontTools. For other alphabets, beaker uses Noto Sans.
