# Fonts

All fonts are licensed under the Open Font License, see [OFL.txt](./OFL.txt).

- `Literata.ttf` and `Literata-Italic.ttf` are [Literata](https://fonts.google.com/specimen/Literata), reduced to a single weight and Latin letters with [make.py](./make.py).
- `SourceSans3.ttf` is the variable font [Source Sans 3](https://fonts.google.com/specimen/Source+Sans+3) from Google Fonts, with all characters but without small capitals and other variants that beaker doesn't use:

  ```bash
  pyftsubset SourceSans3.ttf --unicodes='*' --layout-features=ccmp,kern,liga,locl,mark,mkmk --output-file=smaller.ttf
  ```

Visitors of the website download the fonts before they see anything, so keep them small.
