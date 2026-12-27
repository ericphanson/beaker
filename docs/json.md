# JSON output

With `--json`, every command prints its results as [JSON Lines](https://jsonlines.org): one JSON object, or *record*, per photo, each on a line of its own.

```bash
beaker detect --json photos/ > birds.jsonl
```

Every command also accepts these records as input instead of photos, from a file or a pipe. It reuses the results they contain, so you can run detection once and pass the output on to other commands:

```bash
beaker identify birds.jsonl
beaker detect --json photos/ | beaker identify --json | beaker cull
```

Here is a record from `beaker detect`. It is shown on several lines, with rounded numbers and without the eyes and the beak, to make it easier to read:

```json
{"photo":"example.jpg","width":1280,"height":960,"taken":"2025-07-25T15:14:38.999","focal_mm":400.0,
 "birds":[{"bbox":{"x1":358.3,"y1":379.3,"x2":1010.9,"y2":777.7},"confidence":0.95,"angle_degrees":323.7,
           "head":{"bbox":{"x1":811.4,"y1":378.4,"x2":939.2,"y2":459.5},"confidence":0.89,"angle_degrees":12.9},
           "sharpness":{"part":"head","verdict":"soft","blur":43.8,"resolved":40.8,"pixels":50,"detail":83.1}}]}
```

## Fields

The last column shows which command adds the field. Since commands keep the fields of their input, a record that went through several commands contains the results of all of them.

| Field | Description | Added by |
|---|---|---|
| `photo` | Path of the photo, relative to the current directory unless you passed an absolute path. It is `-` if the photo was read from stdin | all |
| `relative` | Path of the photo relative to the directory you passed. Omitted if this is just the file name | all |
| `width`, `height` | Size in pixels, after applying the EXIF orientation. All coordinates refer to the photo in this orientation | all |
| `taken` | Capture time according to the camera's clock, without a time zone | all |
| `focal_mm` | Focal length in millimeters | all |
| `birds` | The detected birds, sorted by confidence. An empty list means that there are none | all but `quality` |
| `birds[].number` | Number of the bird, starting at 1. Only present if there are several | |
| `birds[].bbox` | Bounding box, from the top left corner (`x1`, `y1`) to the bottom right corner (`x2`, `y2`) | |
| `birds[].confidence` | Confidence from 0 to 1. Birds below 0.7 are considered doubtful | |
| `birds[].angle_degrees` | Direction from tail to head. 0 points to the right and 90 down | |
| `birds[].head`, `birds[].eyes[]`, `birds[].beak` | The detected parts, each with a `bbox` and a `confidence`. The head also has `angle_degrees`, the direction from the eye to the beak | |
| `birds[].sharpness.part` | What the sharpness was measured on: the center of the `head`, or the whole `bird` if no head was detected | |
| `birds[].sharpness.verdict` | `sharp`, `soft` or `blurred`. If the bird cannot be judged, `too_small` or `no_head` | |
| `birds[].sharpness.blur` | Blur score from 0 (sharp) to 100. Heads over 200 pixels are scored as if they were scaled down to 200 pixels | |
| `birds[].sharpness.resolved` | Number of edge widths that fit across the measured region. The edge width in pixels, which `cull` uses to rank shots, is `pixels / resolved` | |
| `birds[].sharpness.pixels` | Length of the shorter side of the measured region | |
| `birds[].sharpness.detail` | Size of the head divided by the edge width, where the size is the square root of the area of its bounding box. By default, `cull` rejects photos in which no head reaches 150 | |
| `birds[].species.rank` | `species`, `genus` or `family`, depending on how certain the identification is. `bird` if not even the family is certain | `identify` |
| `birds[].species.scientific`, `birds[].species.english` | The name at that rank. Some genera have no English name | |
| `birds[].species.probability` | Probability of that name, from 0 to 1 | |
| `birds[].species.guesses[]` | The five most likely species, regardless of how certain they are, each with `scientific`, `english` and `probability` | |
| `place` | Which location was used for the identification: the one in the `photo`, the one passed with `--near` (`near`), or none (`unknown`). For privacy, the location itself is not included | `identify` |
| `birds[].crops[]` | Paths of the crops | `crop` |
| `boxes` | Path of the copy with bounding boxes | `boxes` |
| `cull.series` | Number of the series that the photo belongs to | `cull` |
| `cull.rank`, `cull.of` | Rank of the photo in its series, where 1 is the sharpest, and the number of photos in the series | |
| `cull.keep` | Whether `cull` suggests keeping the photo | |
| `cull.lacks_detail` | Whether the photo was rejected because no head has enough detail | |
| `cutout.file` | Path of the cutout | `cutout` |
| `cutout.mask` | Path of the mask | `cutout --mask` |
| `cutout.share` | Fraction of the photo that the birds cover, from 0 to 1 | |
| `cutout.bounds` | Bounding box of the birds in the photo, as `x`, `y`, `width` and `height` | |
| `collage.file` | Path of the collage | `collage` |
| `collage.places[]` | Where the birds from this photo are in the collage, as `x`, `y`, `width` and `height`. Birds that overlap in the photo share one entry | |
| `collage.left_out[]` | Why other birds from this photo are not in the collage | |
| `quality` | Quality score from 0 to 100, where higher is better | `quality` |
| `sharpness` | Sharpness of the whole photo, with `blur`, `resolved` and `pixels` | `quality` |
| `error` | Why the photo could not be processed. Such a record has no other results | all |

A field is omitted if the command did not compute it, or if there is nothing to report. For example, if a record has a `width` but no `taken`, the photo has no capture time.

The output only contains ASCII characters, so `ö` is written as `\u00f6`. JSON can't represent file names that are not valid Unicode. Beaker reports an error for these photos, and writes the invalid bytes as `\xf6`, for example, in the `photo` field.

## Records as input

You can pass one or more files with records, or pipe them to stdin. If you combine piped records with other arguments, use `-` for stdin.

### What is reused

All commands except `detect` reuse the `birds` in a record, and only run the detector on photos whose record has no `birds`. Detection options such as `--small-birds` are therefore not allowed along with records; pass them to `beaker detect` instead. `detect` always runs detection again.

Each command replaces its own results from an earlier run. Everything else is passed through, including fields that beaker doesn't know, either at the top level or in a bird. Unknown fields in nested objects such as `head` are dropped, and integers with 20 or more digits can lose precision.

`taken` and `focal_mm` are also kept, even by `detect`, so you can correct them if the camera's clock was wrong. To read them from the photos again, remove them with `jq -c 'del(.taken, .focal_mm)'`.

If a command has to open a photo, it checks that the size matches the record and that the bounding boxes are inside the photo. If not, the photo was probably edited after detection, and beaker reports an error. `cull` doesn't need to open the photos if the records contain `birds` (except with `--sheet`), so it won't notice such changes.

### Order and streaming

A command prints exactly one record for each record it reads, in the same order. The only exception is `identify --only`, which skips photos without a matching bird. Each record is printed as soon as it is done, so the commands in a pipe run at the same time.

In some cases, a command has to read all its input first:

- `cull` and `collage`, because they compare photos with each other,
- `identify --xmp`,
- commands with a single output file, as in `-o bird.png` or `-o -`,
- if you pass records together with photos or directories.

A photo that appears more than once is then only processed once, using its last record. This makes it easy to process only the photos that you added since the last run: `beaker identify birds.jsonl photos/` only runs the detector on photos that are not in `birds.jsonl`.

You can append the output to the file you are reading from, since beaker only reads up to where the file ended at the start.

### Paths

If the records come from a file, relative paths are relative to the directory of that file. If none of the photos exist there, or if the records are piped, they are relative to the current directory. In that case, run the command in the directory where the records were created.

With `-o DIR`, photos with the same name from different directories don't overwrite each other's results. The second one gets a subdirectory, for example `results/a_crop-bird.jpg` and `results/day2/a_crop-bird.jpg`.

Images created by beaker and RAW files that also exist as JPEG are not skipped if they are listed in a record, except by `cull` and `identify --xmp`.

A photo that was read from stdin (`"photo":"-"`) can't be opened again by the next command. Save it to a file first if you want to use several commands.

### Errors

If a photo fails, its record has an `error`. Later commands pass the record on unchanged and also exit with status 1, except for `detect`, which tries the photo again.

If a line is not valid JSON, beaker ignores the rest of the input. The last record it prints then has an `error` with the line number.

### Creating your own records

The only required fields are `photo` and, for each bird, `bbox`. For example, you can use bounding boxes from another program or drawn by hand:

```json
{"photo":"a.jpg","birds":[{"bbox":{"x1":10,"y1":20,"x2":300,"y2":400}}]}
```

Without `sharpness`, `cull` can't rank the photos or reject them for a lack of detail. To correct the name of a bird, set `rank` and `scientific` in its `species`, and optionally `english`.

## Recipes

These examples use [jq](https://jqlang.org):

```bash
beaker detect --json photos/ > birds.jsonl

# List photos with birds
jq -r 'select(.birds[0]) | .photo' birds.jsonl

# List photos with a sharp bird
jq -r 'select(any(.birds[]?; .sharpness.verdict == "sharp")) | .photo' birds.jsonl

# Leave out doubtful birds (records with errors stay as they are)
jq -c '(.birds | values) |= map(select(.confidence >= 0.7))' birds.jsonl | beaker collage -o confident.png

beaker identify --json birds.jsonl > names.jsonl

# Count the birds of each species
jq -r '.birds[]?.species | select(.rank == "species") | .english' names.jsonl | sort | uniq -c | sort -n

# Only cull photos of owls
jq -c 'select(any(.birds[]?; .species.english // "" | test("Owl")))' names.jsonl | beaker cull

# Try photos that failed again
jq -c 'select(.error) | {photo}' names.jsonl | beaker identify --json
```

To split the work between two computers that have access to the same directory, split the records. Run the last command with `part-ab` on the second computer:

```bash
split -n l/2 birds.jsonl part-      # creates part-aa and part-ab
beaker identify --json part-aa > names-aa.jsonl
```

## From another program

Loading a model takes longer than processing a photo. If your program processes photos one at a time, start beaker once and keep it running. For example, in Python:

```python
import json, subprocess

beaker = subprocess.Popen(["beaker", "identify", "--json"], text=True,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE)

def birds(photo):
    print(json.dumps({"photo": photo}), file=beaker.stdin, flush=True)
    answer = json.loads(beaker.stdout.readline())
    return answer.get("birds"), answer.get("error")

print(birds("example.jpg"))
beaker.stdin.close()  # beaker exits when its input ends
```

Beaker also prints errors to stderr. Pass `stderr=subprocess.DEVNULL` if you don't want to see them. This example waits for each result before it sends the next photo. To let beaker process several photos in parallel, write to its input in one thread and read the results in another.

In Rust, you can use the [library](../beaker/src/lib.rs) directly.
