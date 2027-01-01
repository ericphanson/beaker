# Fonts

All fonts are licensed under the Open Font License, see [OFL.txt](./OFL.txt).

- `Literata.ttf` and `Literata-Italic.ttf` are [Literata](https://fonts.google.com/specimen/Literata), reduced to Latin letters, a single weight, and the range of optical sizes that beaker uses.
- `SourceSans3.ttf` is the variable font [Source Sans 3](https://fonts.google.com/specimen/Source+Sans+3) in the weights that beaker uses, without small capitals and other variants.
- `latin/` has the same three fonts with only the letters of most European languages in Latin script. They are part of the website's program, which loads the complete ones when a text needs another letter.

[make.py](./make.py) makes all of them from the files of Google Fonts. It removes what beaker doesn't use, and rounds the outlines to a thousandth of the font size, which nobody can see.
