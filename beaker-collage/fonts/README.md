# Fonts

People can choose these fonts for titles, and some of them for words that are filled with birds. They are made from these
families:

| File | Family | Used for |
| --- | --- | --- |
| `book.ttf` | [Alegreya](https://github.com/huertatipografica/Alegreya) Medium | names, and titles unless a person chooses another font |
| `antique.ttf` | [IM Fell English](https://iginomarini.com/fell) | titles |
| `clean.ttf` | [Jost](https://github.com/indestructible-type/Jost) Medium | titles |
| `tall.ttf` | [Oswald](https://github.com/googlefonts/OswaldFont) Medium | titles and words |
| `poster.ttf` | [Abril Fatface](https://fonts.google.com/specimen/Abril+Fatface) | titles and words |
| `slab.ttf` | [Alfa Slab One](https://fonts.google.com/specimen/Alfa+Slab+One) | titles |
| `sign.ttf` | [National Park](https://github.com/benhoepner/National-Park) ExtraBold | titles, and words unless a person chooses another font |
| `deco.ttf` | [Limelight](https://fonts.google.com/specimen/Limelight) | titles |
| `hand.ttf` | [Caveat](https://github.com/googlefonts/caveat) Bold | titles |
| `script.ttf` | [Pacifico](https://github.com/googlefonts/Pacifico) | titles and words |
| `typewriter.ttf` | [Special Elite](https://fonts.google.com/specimen/Special+Elite) | titles |
| `playful.ttf` | [Grandstander](https://github.com/Etcetera-Type-Co/Grandstander) ExtraBold | titles and words |
| `literata.ttf`, `literata-italic.ttf` | [Literata](https://github.com/googlefonts/literata) | the page with the credits of a collage |
| `source-sans.ttf` | [Source Sans 3](https://github.com/adobe-fonts/source-sans) | small text on this page |
| `NotoSans-Regular.ttf` | [Noto Sans](https://fonts.google.com/noto/specimen/Noto+Sans) | text with letters that the others lack, and the labels of boxes |

Special Elite is available under the Apache License 2.0, as beaker is (see [LICENSE](../../LICENSE)): Copyright (c) 2010 by
Brian J. Bonislawsky DBA Astigmatic (AOETI). The others are available under the Open Font License (see [OFL.txt](OFL.txt)).

They are changed versions with one weight and the Latin alphabet with its accents. `make.py` makes them from the files of
Google Fonts, and those of the page from the variable fonts of the GUI. Only `book.ttf` was reduced separately with fontTools. It puts kerning into the table that
beaker reads. If a title has a letter that its font lacks, all of it is written in Noto Sans.

Beaker draws single letters, so Noto Sans has all characters but none of its layout tables:
`pyftsubset NotoSans-Regular.ttf --unicodes='*' --layout-features= --output-file=smaller.ttf`. `arrow.py` adds an arrow (→),
which Noto Sans doesn't have.
