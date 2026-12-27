# What `--json` prints, and what every command takes

One object per photo, on a line of its own: all that is known about the photo. `identify --only` prints none for
a photo that it leaves out. A command that gets such lines in place of photos uses what they say, finds out what
is missing, and does its own part anew.

```json
{"photo":"example.jpg","width":1280,"height":960,"taken":"2025-07-25T15:14:38.999","focal_mm":400.0,
 "birds":[{"bbox":{"x1":358.3,"y1":379.3,"x2":1010.9,"y2":777.7},"confidence":0.95,"angle_degrees":323.7,
           "head":{"bbox":{"x1":811.4,"y1":378.4,"x2":939.2,"y2":459.5},"confidence":0.89,"angle_degrees":12.9},
           "sharpness":{"part":"head","verdict":"soft","blur":43.8,"resolved":40.8,"pixels":50,"detail":83.1}}]}
```

(Here on several lines, with shorter numbers and without the eye and the beak, so that you can read it.)

A field is missing if beaker has not looked, or found nothing: where there is a `width`, a missing `taken`
means that the photo does not say. `"birds":[]` means that there are none.

| Field | What it says | From |
|---|---|---|
| `photo` | The path, from the folder in which beaker ran. `-` came from standard input | all |
| `relative` | The path below the folder that you named, unless that is just the file's name | all |
| `width`, `height` | Of the upright photo, in pixels. All boxes are in these pixels | all |
| `taken` | When, by the camera's clock | all |
| `focal_mm` | Focal length | all |
| `birds` | The birds, the most certain first | all but `quality` |
| `birds[].number` | From 1, if there are several | |
| `birds[].bbox` | Its box: `x1`, `y1` is the top left corner, `x2`, `y2` the bottom right one | |
| `birds[].confidence` | From 0 to 1. Below 0.7 the bird is doubtful | |
| `birds[].angle_degrees` | From tail to head: 0 is to the right, 90 to the bottom | |
| `birds[].head`, `birds[].eyes[]`, `birds[].beak` | Each with `bbox` and `confidence`; a head also with `angle_degrees`, from the eye to the bill | |
| `birds[].sharpness.part` | What was measured: the middle of the `head`, or the `bird` if no head was found | |
| `birds[].sharpness.verdict` | `sharp`, `soft`, `blurred`, `too_small` to say, or `no_head` | |
| `birds[].sharpness.blur` | From 0, sharp, to 100. For a head of over 200 pixels, as if it had 200 | |
| `birds[].sharpness.resolved` | How much of the detail is left when the photo is shrunk: the number of blur widths across what was measured. `pixels / resolved` is the width of the edges, by which `cull` goes | |
| `birds[].sharpness.pixels` | The shorter side of what was measured | |
| `birds[].sharpness.detail` | Of a head: its size, the root of its box's area, divided by the width of its edges. `cull` throws out a photo in which no head has 150 | |
| `birds[].species.rank` | `species`, `genus` or `family`: how finely it is named. `bird` if not even the family is sure | `identify` |
| `birds[].species.scientific`, `birds[].species.english` | The name. Some genera have no English one | |
| `birds[].species.probability` | From 0 to 1 | |
| `birds[].species.guesses[]` | The five most probable species, sure or not, each with `scientific`, `english` and `probability` | |
| `place` | By which place the birds were named: that in the `photo`, the one you said is `near`, or `unknown`. Never the place itself | `identify` |
| `birds[].crops[]` | The files with crops | `crop` |
| `boxes` | The file with boxes drawn on it | `boxes` |
| `cull.series` | The number of the series | `cull` |
| `cull.rank`, `cull.of` | The photo's place in the series, 1 being the sharpest, and how many there are | |
| `cull.keep` | Whether to keep it: `true` or `false` | |
| `cull.lacks_detail` | Whether it is thrown out for that, whatever its rank | |
| `cutout.file` | The file with the cutout | `cutout` |
| `cutout.mask` | The file with the mask | `cutout --mask` |
| `cutout.share` | The subject's share of the photo, from 0 to 1 | |
| `cutout.bounds` | The subject's place in the photo: `x`, `y`, `width`, `height` | |
| `collage.file` | The collage, once it is saved | `collage` |
| `collage.places[]` | Where the photo's birds are in it: `x`, `y`, `width`, `height`. Birds that overlap share one place | |
| `collage.places[].turned_degrees`, `collage.places[].mirrored` | By how many degrees the bird is turned clockwise, and whether its left and right are swapped, which is done first | |
| `collage.places[].flaw` | Why the bird would have been left out if there were more | |
| `collage.left_out[]` | Why other birds are not in it | |
| `quality` | From 0 to 100, higher is better | `quality` |
| `sharpness` | `blur`, `resolved` and `pixels` of the whole photo | `quality` |
| `error` | Why the photo could not be handled. Then nothing else is said of it | all |

Lines are plain ASCII: `ö` is written `\u00f6`. A photo whose name is not Unicode cannot be named in one,
and fails; the line with the `error` shows such bytes as `\xf6`.

## Lines in place of photos

Name a file of lines, or pipe them in. `-` stands for standard input beside other arguments.

- **One line comes out for each line that goes in, in the same order**, also for a photo that is missing or broken:
  that one has an `error`. Each comes as soon as it is done, whatever is still to come, so commands in a pipe work at
  the same time, and [another program can keep one running](#from-another-program). Only `identify --only` leaves
  lines out.
- `cull` and `collage` compare photos, so they wait for the last line, and so do `identify --xmp` and everything for
  one picture (`-o bird.png`, `-o -`) and for lines beside photos or folders. Then a photo that is named twice counts
  once, as the last line about it says, and a line wins over the photo in a folder:
  `beaker identify birds.jsonl photos/` looks for birds only in the photos that came since. Missing photos are told
  first.
- Lines name exactly what to handle. Pictures that beaker made, and RAW files beside their JPEG, are left out where
  photos are found, as by `detect photos/`, and by `cull` and `identify --xmp`.
- A file counts as it is at the start, so a command can add its answers to the file that it reads.
- Paths count from the folder of the file. If none of the photos is there, or the lines come through a pipe,
  they count from the folder in which beaker runs, so run it where you made the lines.
- The photo `-` cannot be read again, so save it first and give it a name.
- `detect` looks for the birds anew. All others take the birds in a line as they are, and `"birds":[]` as none.
  They look only where a line has no `birds`, and take no options for that, such as `--small-birds`, beside lines.
- `detect` keeps the line's `taken` and `focal_mm`, so that a camera clock you corrected stays right. To read
  them from the photos again, name the photos, or remove both with `jq -c 'del(.taken, .focal_mm)'`.
- A line with an `error` is passed on as it is, and the run exits 1 as if the photo had failed there. `detect`
  tries the photo again.
- Where a line is no valid JSON, nothing from there on counts. The last line that comes out says so.
- With `-o results/`, a photo that has the name of an earlier one from another folder keeps the name of its folder:
  `results/a_crop-bird.jpg` and `results/day2/a_crop-bird.jpg`.
- A command that opens a photo compares it with the line. If its size is another, or a bird's box is not in
  it, the photo fails. `cull` opens no photo whose birds it knows, unless for `--sheet`: after you changed some,
  run `detect` again.
- Of the fields, only `photo` is needed, and of a bird only `bbox`. So you can bring your own boxes:
  `{"photo":"a.jpg","birds":[{"bbox":{"x1":10,"y1":20,"x2":300,"y2":400}}]}`. Without `sharpness`, though,
  `cull` has nothing to judge them by, and without its `detail` it throws no photo out. To correct a name, give `rank` and `scientific`, and `english` if you like.
- Fields that beaker does not know, in the line or in a bird, pass through untouched, except that whole numbers
  of 20 digits or more can lose some. Inside other fields, such as `head`, they are dropped.

## Recipes

With [jq](https://jqlang.org):

```bash
beaker detect --json photos/ > birds.jsonl
jq -r 'select(.birds[0]) | .photo' birds.jsonl                         # photos with birds
jq -r 'select(any(.birds[]?; .sharpness.verdict == "sharp")) | .photo' birds.jsonl

beaker identify --json photos/ > names.jsonl
jq -r '.birds[]?.species | select(.rank == "species") | .english' names.jsonl | sort | uniq -c | sort -n

# The shots of owls alone, compared with each other
jq -c 'select(any(.birds[]?; .species.english // "" | test("Owl")))' names.jsonl | beaker cull

# Without the doubtful birds; the lines of photos that failed stay as they are
jq -c '(.birds | values) |= map(select(.confidence >= 0.7))' birds.jsonl | beaker collage -o sure.png

# Try again what failed, with any command
jq -c 'select(.error) | {photo}' names.jsonl | beaker identify --json

# Share the work between two computers that see the same folder
split -n l/2 birds.jsonl part-                                         # part-aa and part-ab
beaker identify --json part-aa > names-aa.jsonl                        # and part-ab on the other
```

## From another program

Opening a model takes longer than most photos, so keep one `beaker` running and ask it about photo after photo. In
Python:

```python
import json, subprocess

beaker = subprocess.Popen(["beaker", "identify", "--json"], text=True,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE)

def birds(photo):
    print(json.dumps({"photo": photo}), file=beaker.stdin, flush=True)
    answer = json.loads(beaker.stdout.readline())
    return answer.get("birds"), answer.get("error")

print(birds("example.jpg"))
beaker.stdin.close()  # ends it
```

Errors also go to standard error, which `stderr=subprocess.DEVNULL` hides. To have several photos done at once, write
from one thread and read in another. A program in Rust can use [the library](../beaker/src/lib.rs).
