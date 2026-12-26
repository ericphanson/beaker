# Ideas

- `beaker detect --crop` on a raw file writes a JPEG of the embedded preview. It could crop the raw
  data and write a DNG.
- Read a photo from standard input when its name is `-`.
- Several commands in one run, `beaker pipeline --steps cutout,detect`, so that photos are read once.
- One SQLite database instead of a TOML file per photo. It could remember boxes and masks by the hash
  of the photo, redo crops without a model, and answer questions about a collection.
- Read HEIC. The decoder is a C library with its own licence.
