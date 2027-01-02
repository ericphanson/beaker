# JSON output

With `--json`, every command prints its results as [JSON Lines](https://jsonlines.org): one JSON object, or *record*, per photo, each on a line of its own.

```bash
beaker detect --json photos/ > birds.jsonl
```

Every command also accepts these records as input instead of photos, from a file or a pipe. All commands except `detect` then use the birds in the records instead of running the detector again, so you can run detection once and pass the output on to other commands:

```bash
beaker identify birds.jsonl
beaker detect --json photos/ | beaker identify --json | beaker cull
```

Here is a record from `beaker detect`. To make it easier to read, we added line breaks, rounded the numbers, and left out the eyes and the beak:

```json
{"photo":"example.jpg","width":1280,"height":960,"taken":"2025-07-25T15:14:38.999","focal_mm":400.0,
 "birds":[{"bbox":{"x1":359.4,"y1":379.0,"x2":1006.4,"y2":776.2},"confidence":0.99,"angle_degrees":323.6,
           "pose":{"name":"on_ground","confidence":0.99},
           "head":{"bbox":{"x1":802.1,"y1":376.9,"x2":941.7,"y2":465.1},"confidence":0.88,"angle_degrees":8.2},
           "sharpness":{"part":"head","verdict":"uncertain","blur":43.3,"resolved":44.6,"pixels":54,"detail":8.7}}],
 "habitat":{"name":"town_or_garden","confidence":0.84}}
```

## Fields

The last column shows which commands add the field. If a field has no entry there, it is added by the same commands as the one above it. Since commands keep the fields of their input, a record that went through several commands contains the results of all of them.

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
| `birds[].angle_degrees` | Direction from the tail to the head, in degrees clockwise: 0 is right, 90 is down, 180 is left, and 270 is up | |
| `birds[].pose.name` | What the bird is doing or where it is: `flying`, `in_water` (swimming or standing in water), `on_ground`, `in_vegetation` (on a branch, a reed or another plant) or `on_structure` (on a wire, a post, a roof, a feeder or something else made by people). If it is uncertain, the bird has no `pose` | |
| `birds[].pose.confidence` | Confidence from 0 to 1. For flying birds it is at least 0.72, and for the others at least 0.502 | |
| `birds[].head`, `birds[].eyes[]`, `birds[].beak` | The detected parts, each with a `bbox` and a `confidence`. The head also has `angle_degrees`, the direction from the eye to the beak | |
| `birds[].sharpness.part` | What the sharpness was measured on: the center of the `head`, or the whole `bird` if no head was detected | |
| `birds[].sharpness.verdict` | `sharp` if `detail` is at least 20, `blurred` if it is at most 3, and `uncertain` in between, which is the most common case. If the sharpness can't be judged, `too_small` or `no_head`. It is ignored in the input, because beaker derives it from the other fields | |
| `birds[].sharpness.blur` | Blur score from 0 (sharp) to 100. Heads over 200 pixels are scored as if they were scaled down to 200 pixels | |
| `birds[].sharpness.resolved` | Length of the shorter side of the measured region divided by the width of its edges. The width of the edges in pixels is therefore `pixels / resolved`. `cull` ranks shots by the size of the head divided by this width | |
| `birds[].sharpness.pixels` | Length of the shorter side of the measured region | |
| `birds[].sharpness.detail` | How fine the edges of a head are for its size: the square root of the size, divided by the width of the edges in pixels. The size is the square root of the area of the bounding box. `cull --min-detail` rejects photos in which no head reaches the limit | |
| `birds[].species.rank` | `species`, `genus` or `family`, depending on how certain the identification is, or `bird` if even the family is uncertain | `identify` |
| `birds[].species.scientific`, `birds[].species.english` | The name at that rank. Some genera have no English name | |
| `birds[].species.probability` | Probability of that name, from 0 to 1 | |
| `birds[].species.family` | Family of that species or genus, with its `scientific` and `english` name and its `order`, such as `Strigiformes`. Omitted if the `rank` is `bird`. It is ignored in the input, because beaker looks it up by the scientific name | |
| `birds[].species.traits` | What is typical of that species, genus or family: `mass_grams`, `wing_mm` (length of the folded wing), `life` (where it spends most of its time: `swimmer`, `diver`, `wader`, `ground`, `percher`, `flyer` or `mixed`), `gait` (`walks`, `runs`, `hops`, `climbs` or `barely`), `flight` (`flaps`, `bounds`, `glides`, `soars`, `hovers` or `never`), `social` (often seen in groups), `nocturnal`, and `diet`, `foraging`, `habitat` and `migration`, which are explained [below](#food-habitat-and-migration). These values come from a [table](../../models/species/training/README.md#size-and-way-of-life), not from the photo. Omitted if the `rank` is `bird`, and ignored in the input | |
| `birds[].species.guesses[]` | The five most likely species, regardless of how certain they are, each with `scientific`, `english` and `probability` | |
| `birds[].joints` | Where the `bill`, the `neck`, the `tail_base`, the `tail`, the `legs` and the `wings` are, see [Joints](#joints) | `detect --joints`, `animate` |
| `habitat.name` | The surroundings: `open_water` (sea, lake or river), `wetland` (marsh, reedbed or flooded trees), `shore`, `forest`, `open_land` (scrub, grassland, farmland or desert), `rock_or_snow`, or `town_or_garden` (also parks and feeders). If it is uncertain, if the photo only shows the sky, or if no bird was detected, the record has no `habitat` | all but `quality` |
| `habitat.confidence` | Confidence from 0 to 1, at least 0.322 | |
| `location_source` | Source of the location that was used for the identification: `photo` (the EXIF metadata), `option` (the `--location` option), or `unknown` (no location was used). For privacy reasons, the location itself is not included | `identify` |
| `birds[].crops[]` | Paths of the crops | `crop` |
| `boxes` | Path of the copy with bounding boxes | `boxes` |
| `cull.series` | Number of the series that the photo belongs to. With `--by-pose`, each pose in a series has its own number | `cull` |
| `cull.rank`, `cull.of` | Rank of the photo in its series, where 1 is the best shot, and the number of photos in the series | |
| `cull.keep` | Whether `cull` suggests keeping the photo | |
| `cull.lacks_detail` | Whether the photo was rejected because no head reaches `--min-detail` | |
| `cutout.file` | Path of the cutout | `cutout` |
| `cutout.mask` | Path of the mask | `cutout --mask` |
| `cutout.fraction` | Fraction of the photo that the birds cover, from 0 to 1 | |
| `cutout.bounds` | Bounding box of the birds in the photo, as `x`, `y`, `width` and `height`. With `--trim`, the file also shows a margin around it | |
| `collage.file` | Path of the collage | `collage` |
| `collage.background` | The picture behind the birds if it is one of beaker's, such as `river`, also if beaker chose it (`--background picture`) | |
| `collage.decorations[]` | What is around the birds if you used `--decorations`, in the order in which it got its place. It's the same for all photos of a collage | |
| `collage.credits[]` | Where the background, the decorations and the font of the title come from. `role`, `name`, `kind`, `short`, `title`, `author`, `year`, `technique`, `museum`, `license` and `source` as in a line of [`beaker pictures --json`](#pictures), as far as they are known. It's the same for all photos of a collage | |
| `collage.credits_files[]` | Paths of the page that `--credits` makes: one PDF, or one PNG for each page | |
| `collage.main[]` | Which of the birds of `--main` are from this photo, counted from 1, if you used the option | |
| `collage.places[]` | Where the birds from this photo are in the collage, as `x`, `y`, `width` and `height`. Birds that overlap in the photo share one entry. In a pattern (`--layout repeat`), a bird can have several | |
| `collage.places[].turned_degrees` | How far the bird is turned clockwise | |
| `collage.places[].mirrored` | Whether left and right are swapped, which is done before turning | |
| `collage.places[].flaw` | Why the bird would have been left out if there were enough others | |
| `collage.places[].reasons[]` | Why the bird is there, so large and turned like that, the most important reason first. Each one has the fields `known`, `from`, `sure`, `so` and `text`, which are [explained below](#reasons). Omitted if it only was chance | |
| `collage.left_out[]` | For each other bird from this photo, the reason why it is not in the collage, also with `known`, `from`, `sure`, `so` and `text`. Patterns such as `--layout rosette` have no `places`, and most use only one to three birds | |
| `animation.file` | Path of the animation. Omitted if it couldn't be made, for example because no bird has a place in the scene | `animate` |
| `animation.background` | Name of the picture behind the birds, or the path of your own photo. Omitted if the background is one color | |
| `animation.credits[]` | Where the background and the plants in front come from. `role`, `name`, `kind`, `short`, `title`, `author`, `year`, `technique`, `museum`, `license` and `source` as in a line of [`beaker pictures --json`](#pictures), as far as they are known | |
| `animation.credits_files[]` | Paths of the page that `--credits` makes: one PDF, or one PNG for each page | |
| `animation.stage` | Where the `sky`, the `water`, the `ground` and the `horizon` are in your own photo, and how far the water and the ground go `across` it, in the format of [`--stage`](#your-own-photo-as-the-background-of-a-scene) | |
| `animation.birds[]` | The birds from this photo that move. Birds that overlap in the photo share one entry. With `--flock`, each bird has one entry for all of its copies | |
| `animation.birds[].name` | The name that `identify` found, in English if there is one. Omitted if even the family is uncertain | |
| `animation.birds[].verb` | What the bird does in the scene, in one or two words, such as `swims` or `circles`. Omitted with `--layout` | |
| `animation.birds[].way`, `animation.birds[].ways[]` | The same as a value of `--way`, such as `circle`, and all values that are possible for this bird in this scene or collage | |
| `animation.birds[].flaw` | What is wrong with the bird in a scene, such as `Partly hidden`. It is there because there are few others. Omitted if nothing is wrong | |
| `animation.birds[].place` | With `--layout`, where the bird is in the collage: `x`, `y`, `width`, `height`, `turned_degrees`, `mirrored`, `flaw` and `reasons`, as in `collage.places[]` | |
| `animation.birds[].wish` | What you want of this bird: `often` and `much` (how often and how much it moves, where 1 is like the others), and `way` and `side`. Omitted if none of `--often`, `--much`, `--way` and `--side` names this photo | |
| `animation.birds[].seed` | What chance decides about this bird depends on this number (below 2^32) and on `--seed`, and not on the other birds. It comes from the name of the photo and the position of the bird there. In a plan, it can be set | |
| `animation.birds[].reasons[]` | Why the bird moves like this, the most important reason first. Each one has the fields `known`, `from`, `sure`, `so` and `text`, which are [explained below](#reasons) | |
| `animation.birds[].events[]` | When the bird flies away and comes back, and with `--input`, how it reacts: the time in `seconds`, and a `text` such as `Flies away` or `Leaves, because it has eaten enough`. Omitted if none of this happens | |
| `animation.left_out[]` | Why other birds from this photo are not in the animation, also with `known`, `from`, `sure`, `so` and `text` | |
| `animation.reasons[]` | Why the scene has this background, and what else is the same for all birds, also with `known`, `from`, `sure`, `so` and `text` | |
| `quality` | Quality score from 0 to 100, where higher is better | `quality` |
| `sharpness` | Sharpness of the whole photo, with `blur`, `resolved` and `pixels` | `quality` |
| `made_by` | How the results of `detect`, `identify`, `cutout`, `collage`, `animate` and `quality` were computed, for example `{"detect":{"version":"0.8.0","model":"bird-orientation-detector-v3.1.0","small_birds":true}}`. `version` is the version of beaker. With `detect --joints` and `animate`, `joints` has an entry of its own. If you use your own model, `model` is its file name without the extension, followed by its MD5 checksum; for `collage` and `animate`, it is the cutout model. The other fields are the options that change the results, if you used them: `confidence`, `small_birds` and `close_ups` (of how many birds) for `detect`, `accuracy`, `ignore_location` and `only` for `identify`, `any_subject` for `cutout`, and `often`, `much`, `speed`, `wind` and `light` for `animate` (for single birds, see `animation.birds[].wish`) | all |
| `error` | Why the photo could not be processed. Such a record has no other results | all |

### Reasons

`beaker animate` and `beaker collage` write down what each of their decisions is based on. A reason in the output looks like this:

```json
{"known":"In the water","from":"photo","sure":0.97,"so":"Swims with the others","text":"Swims with the others, because it is in the water in your photo (beaker is 97% sure of that), and its legs can't be seen."}
```

| Field of a reason | Meaning |
|:--|:--|
| known | What beaker knows |
| from | How it knows that: `photo` (one of its models has seen it in the photo), `outline` (worked out from the outline of the cutout), `species` (typical of the species), `stage` (the background, or the plant on which birds sit), `person` (chosen by you) or `chance` (the random numbers of `--seed`) |
| sure | Confidence of the model from 0 to 1. Omitted if there is none |
| so | What follows from it |
| text | A sentence for people, which begins with `so`. Omitted if it would tell people little, for example because a random number decided. People read the first three of them |

All of these texts can change in any version. With `--explain`, the most important ones are also written in the picture or the animation.

### Joints

With `beaker detect --json --joints` and `beaker animate --json`, each bird also has `birds[].joints`, unless the detector doesn't find the bird a second time. This has the fields `bill` (its tip), `neck` (its base), `tail_base`, `tail` (its tip), `legs` and `wings`. Each of the two `legs` is a list of three joints: where the leg leaves the feathers, the ankle and the foot. Each of the two `wings` has the shoulder, the wrist and the tip. Which leg or wing is the left one is a guess. [Joints of birds](../../models/detector/training/joints/README.md) describes the joints in detail. Each joint looks like this:

```json
{"at":{"x":131.5,"y":165.3},"seen":7.1,"sure":0.89}
```

| Field of a joint | Meaning |
|:--|:--|
| at | Where it is, in pixels of the photo. If the joint is hidden, this is the best guess |
| seen | Above 0 if the joint can be seen. For the bill, the neck and the tail, this is not reliable |
| sure | How certain the place is, from 0 to 1 |

### Food, habitat and migration

`birds[].species.traits` also has these fields, such as those of the Mallard:

```json
{"diet":{"invertebrates":40,"fish":10,"meat":10,"carrion":0,"seeds":20,"fruit":0,"nectar":0,"plants":20},"foraging":{"water":80,"ground":20,"understory":0,"midstory":0,"canopy":0,"air":0},"habitat":"wetland","migration":"partial"}
```

| Field of the traits | Meaning |
|:--|:--|
| diet | How much of its food is `invertebrates`, `fish`, `meat` (mammals, birds, reptiles and amphibians), `carrion` (also garbage), `seeds` (also nuts), `fruit`, `nectar` and other parts of `plants`, in percent |
| foraging | Where it looks for food, in percent: in or on the `water`, on the `ground`, in the `understory` (up to 2 m high), in the `midstory` above it, in the `canopy` of trees, or in the `air` high above everything else |
| habitat | The habitat where it mainly lives: `desert`, `rock`, `grassland`, `shrubland`, `woodland`, `forest`, `human_modified` (towns, gardens and fields), `wetland` (also lakes), `river`, `coast` or `sea`. The `habitat` of the record is what the photo looks like |
| migration | `sedentary`, `partial` (some birds migrate, or most only move a short distance) or `migratory` |

The percentages are rough estimates from handbooks. Those of 30 and more are reliable, but 10 only means "maybe". For a few rare species, a field is omitted because the [sources](../../models/species/training/README.md#size-and-way-of-life) don't have it.

### Omitted fields

A field is omitted if the command did not compute it, or if there is nothing to report. For example, if a record has a `width` but no `taken`, the photo has no capture time.

The output only contains ASCII characters, so `ö` is written as `\u00f6`. File names that are not valid Unicode can't be represented in JSON, so beaker reports an error for these photos. In the `photo` field of the error record, each invalid byte is written as an escape sequence such as `\xf6`.

## Records as input

You can pass one or more files with records, or pipe them to stdin. If you combine piped records with other arguments, use `-` for stdin.

### What is reused

All commands except `detect` reuse the `birds` and the `habitat` in a record, and only run the detector on photos whose record has no `birds`. Detection options such as `--small-birds` are therefore not allowed along with records; pass them to `beaker detect` instead. `detect` always runs detection again. Records that were created with an older model have no `pose` and no `habitat`, but they still work. To add both, pass the records to `beaker detect --json`.

Each command replaces its own results from an earlier run. Everything else is passed through, including fields that beaker doesn't know, either at the top level or in a bird. Unknown fields in nested objects such as `head` are dropped, and integers with 20 or more digits can lose precision.

Beaker doesn't know who took a photo, but you can add a `credit` to its record. `beaker collage --credits` and `beaker animate --credits` then name the photographer on the page beside the picture. Its fields are `author`, `title`, `license` and `source`, as in the output of [`beaker pictures`](#pictures), and you can leave out those that you don't know:

```bash
beaker detect heron.jpg --json |
  jq -c '.credit = {author: "Ada Example", license: "CC BY 4.0", source: "https://example.org/heron"}' |
  beaker collage --credits credits.pdf
```

`taken` and `focal_mm` are also kept, even by `detect`, so you can correct them if the camera's clock was wrong. To read them from the photos again, remove them with `jq -c 'del(.taken, .focal_mm)'` and pass the records to `beaker detect --json`.

If a command has to open a photo, it checks that the size matches the record and that the bounding boxes are inside the photo. If not, the photo was probably edited after detection, and beaker reports an error. `cull` doesn't need to open the photos if the records contain `birds` (except with `--sheet`), so it won't notice such changes.

### Order and streaming

Most commands print one record for each record they read, in the same order. Each record is printed as soon as it is done, so the commands in a pipe run at the same time. `identify --only` works the same way, but skips photos without a matching bird.

In some cases, a command has to read all its input before it can start:

- `cull`, `collage` and `animate`, because they compare photos with each other,
- `identify --xmp`,
- commands with a single output file, as in `-o bird.png` or `-o -`,
- any command, if you pass records together with photos or directories.

The order and number of records can then be different:

- `cull` sorts its output by series, with the best shot of each series first.
- Records of missing photos are printed before all others.
- A photo that appears more than once is only processed once, using its last record. This makes it easy to process only the photos that you added since the last run: `beaker identify birds.jsonl photos/` only runs the detector on photos that are not in `birds.jsonl`.

If you want to match the output with the input, compare the `photo` fields instead of relying on the order.

It is safe to append the output to the input file, as in `beaker identify --json birds.jsonl >> birds.jsonl`. Beaker only processes the records that were in the file when it started.

### Paths

If the records are in a file, beaker looks for the photos relative to the directory of that file, and if none of them exist there, relative to the current directory. If the records are piped, paths are always relative to the current directory, so run all commands of a pipe in the same directory.

With `-o DIR`, photos with the same name from different directories don't overwrite each other's results. The second one gets a subdirectory, for example `results/a_crop-bird.jpg` and `results/day2/a_crop-bird.jpg`.

Images created by beaker and RAW files that also exist as JPEG are not skipped if they are listed in a record, except by `cull` and `identify --xmp`.

A photo that was read from stdin (`"photo":"-"`) can't be opened again by the next command. Save it to a file first if you want to use several commands.

### Errors

If a photo fails, its record has an `error`. Later commands pass the record on unchanged and also exit with status 1, except for `detect`, which tries the photo again.

If a line is not valid JSON, beaker ignores the rest of the input and prints a record whose `error` contains the line number. This is the last record in the output, or the first one if the command [reads all its input before it starts](#order-and-streaming).

### Creating your own records

The only required fields are `photo` and, for each bird, `bbox`. For example, you can use bounding boxes from another program or drawn by hand:

```json
{"photo":"a.jpg","birds":[{"bbox":{"x1":10,"y1":20,"x2":300,"y2":400}}]}
```

Without `sharpness`, `cull` can't rank the photos or reject them for a lack of detail. To correct the name of a bird, set `rank` and `scientific` in its `species`, and optionally `english`.

## A plan for an animation

A plan is a JSON file that says the same as the options of `beaker animate`, and which birds are in the scene:

```json
{"plot":"rest","background":"grasses","seconds":20,
 "birds":{
  "crow":{"photo":"crow.jpg","side":"left"},
  "geese":{"photo":"geese.jpg","bird":[0.41,0.58],"often":2}}}
```

```bash
beaker animate --plan plan.json -o birds.gif
jq '.birds.crow.side = "right"' plan.json | beaker animate --plan - -o other.gif
```

Every field of a plan is optional. Beaker follows those that are there, and decides the rest. So with the plan `{}`, the animation is the same as without one.

| Field of a plan | Meaning |
|:--|:--|
| size | Width and height in pixels, such as `[840,560]` |
| seconds, seed, plot, often, much, speed, wind, light | Like the options with these names |
| background, stage | Like the options with these names. If one of them is on the command line, neither of these fields has an effect |
| part | The left, top, right and bottom edge of the part of the background that you want to see, in fractions, such as `[0.4,0,0.8,0.9]`. If it doesn't have the same shape as the animation, one sees a little more of the background |
| scale | How many times as large as usual all birds are, from 0.2 to 5. In front of a photo whose scale is known, such as `park`, 1 is the size that a bird would have there. Everywhere else, the usual size depends on how many birds there are: with one more, all others get smaller. To keep the size of a bird, use its `height` |
| birds | The birds in the scene, each under a name of your choice |

An option on the command line has priority over the plan. A name in `birds` is only a label, and messages use it. Each bird has these fields:

| Field of a bird in a plan | Meaning |
|:--|:--|
| photo | Path of the photo that shows it. This is the only required field. Birds with different names can come from the same photo |
| bird | A point on the bird, if the photo shows several: fractions of its width and height from the top left. Birds that overlap in the photo stay together |
| way, side, often, much | Like the options with these names, but for this bird |
| seed | The `seed` of the bird in the [output](#fields), a number below 2^32. With it, the bird does the same under another name or from another file. Without it, its name in the plan counts |
| on | What it is on: `ground`, `water`, or the name of something in the background, such as `ridge` in `farm`. If the name is wrong, the error lists the right ones |
| at | Its place, if you don't want to leave that to beaker. Anywhere in the picture, this is a point as fractions of the width and height of the background, such as `[0.5,0.77]`. With the name of something in `on`, it is a number from 0 at the left end to 1 at the right end. The bird stays there, and beaker never leaves it out |
| faces | `left` or `right`: the side to which it looks |
| scale | Like the field `scale` of the plan, but for this bird |
| height | The height of the bird as a fraction of the height of the picture, from 0.01 to 3. Nothing else changes its size then: not the other birds, not its place, and not `scale` |
| flying | Path of a second photo that shows this bird, or another one of its species, in flight. It has to be the only bird in that photo. With it, the bird flies away and comes back with open wings. Otherwise, it darts away so fast that it is blurred |
| acts | What it does at some moments, such as `[{"time":13,"does":"leave"},{"time":29,"does":"come"}]`, in any order. Around that, beaker lets it do other things, unless `often` is 0. With `acts`, a bird can't have `way` or `side` |

A point `at` can be where beaker would never put a bird, such as in the sky or on a wall. Without `on`, a bird that swims or wades in its photo does so if there is water, and any other bird stands there as in its photo. If the point is very close to something that birds can sit on, such as a branch or a wire, a bird that sits in its photo or would have nothing below its feet sits on that. It only has a shadow on the ground. There, it gets larger and smaller with the distance, and above the horizon, it has its usual size. If you say that it is on the `ground` or the `water`, beaker believes you, also if it has found none in your photo, but not above the horizon.

A bird that flies in its photo does so around the point `at`: it circles there, or does what you choose with `way`. Other birds stay where they are, so `way` has no effect for them if they have a place, and neither has `side`. In such cases, beaker only prints a remark.

| Field of an act | Meaning |
|:--|:--|
| time | The second of the animation at which it begins |
| does | One of the acts below |
| to | For `look`: `up`, `down`, `left` or `right`. For `hop`, a number as in `at`. Without `to`, it hops back to its place |
| for | How many seconds it looks there, preens or picks at the ground, from 0.5 to 30. Without this field, beaker decides. If the next act begins before that, this one ends |

| What a bird can do | |
|:--|:--|
| leave, come | It flies away, or it lands in its place. A bird that flies in its photo can't do this. If the first of these acts is `come`, the bird isn't there at the beginning. An animation is a loop, so if a bird leaves and no `come` follows, beaker decides when it comes back |
| look | It looks where `to` says |
| preen, peck | It preens, or it picks at the ground |
| tail | It flicks its tail |
| hop | It hops along what it sits on and stays there until the next hop. For this, it needs the field `at`. It is back in its place when the loop begins |

Only the birds in the plan are in the scene, unless you ask for more: with `beaker animate --plan plan.json --birds 12 photos/`, beaker adds birds from `photos/` until there are 12. Paths are relative to the directory of the plan, or to the current directory if the plan is piped.

If beaker can't follow the plan, for example because a bird stands on the ground in its photo and should circle, or because there is no water on which it could swim, it says why and doesn't make an animation. With `--permissive`, it only prints a warning if a bird can't be or do what the plan says.

## Food for birds in an animation

With `beaker animate --input FILE`, something happens while the birds move. This list lets a handful of seeds fall after 1.5 seconds:

```json
[[45,{"handful":{"x":0.7,"y":0.9}}]]
```

```bash
beaker animate photos/ --input food.json -o food.gif
beaker animate photos/ --input food.json --layout ring -o ring.gif
```

Each entry has the time in steps of 1/30 second and one input:

| Input | What happens |
|:--|:--|
| `{"food":{"x":0.7,"y":0.9}}` | Some seeds fall there, enough for one bird |
| `{"handful":{"x":0.7,"y":0.9}}` | Seeds fall in up to three places around this point, so that several birds can eat beside each other |
| `"open"` | From now on, birds are [visitors](#visitors-at-a-feeder), which come and leave |
| `{"put":{"food":"fruit","count":5}}` | Food for five visits lies there. The kinds are `seeds`, `fruit`, `nectar`, `insects` and `suet`. Beaker chooses the place, for example on a stump, unless you add one, such as `"at":{"x":0.7,"y":0.9}` |
| `"close"` | The visitors leave one after the other, and nobody else comes |
| `{"tap":1234}` | You tap on a bird: it stops and looks at you. The number is the `seed` of the bird in the [output](#fields) |

`x` and `y` are distances from the left and the upper edge of the picture. Both are fractions of its height, so in a picture that is 3:2, `x` goes from 0 to 1.5.

Most birds look at the food first. Then birds that are near come one after the other, and go back to what they did before. Which birds can come depends on their photos: birds that stand on the ground walk or hop, birds on the water swim, and birds in the air only pass over the food. Birds on a branch or a wire, and birds whose legs can't be seen, only look. In a collage, birds walk over the background if their feet can be seen. If birds are still on their way at the end, beaker prints a warning, because they jump when the GIF begins again.

`--input` doesn't work with `.js` and `.html` files yet.

### Visitors at a feeder

With `"open"`, the scene is empty at first. Birds arrive, eat what they like, and leave when they have had enough. Save this list as `feeder.json`:

```json
[
  [0, "open"],
  [0, {"put": {"food": "seeds", "count": 9}}],
  [0, {"put": {"food": "fruit", "count": 5}}],
  [780, "close"]
]
```

```bash
beaker animate photos/ --input feeder.json --decorations stump --seconds 40 -o feeder.gif
beaker animate photos/ --input feeder.json --layout ring --seconds 40 -o ring.gif
```

Who comes depends on the [diet](#food-habitat-and-migration) of each species. A bird comes for food that is at least 10% of its diet, and prefers what is at least 30%. Many plants among the decorations also have something: birds find fruit on `ardisia`, `winterberry` or `mango`, seeds on `oak`, `alder` and `larch`, nectar on `jessamine`, and insects on a `log`. So with one of them, `[[0, "open"], [780, "close"]]` is enough.

- At most 70% of the birds are there at the same time, and never more than six. In a collage, each bird first goes to its own place, comes to the food from there, and usually goes back.
- A bird doesn't sit beside one of another species that is more than 1.25 times as heavy. It waits until the other one leaves, or looks for another place. A heavier bird may also take its place.
- Small birds land on twigs. Birds that can't hold on to a twig, such as ducks, need a stump or the ground, and large birds walk there if the way is short enough.
- At most one of them comes or leaves at a time. The last bird waits for a while, so that the picture is rarely empty.
- Another `--seed` gives other visits.
- Birds that fly in their photos can't be visitors, and the output says so. Birds whose species is uncertain eat a little of everything.

To see why each bird comes, waits or leaves, print what happens:

```bash
beaker animate photos/ --input feeder.json --json -o feeder.gif |
  jq -r '.animation.birds[] | .name as $name | .events[]? | "\(.seconds) s  \($name): \(.text)"' | sort -n
```

Close early enough, because the birds leave one after the other. This takes 10 to 15 seconds if there are many. The GIF is repeated, so birds that are still there at the end vanish.

## Your own photo as the background of a scene

With `beaker animate --background PHOTO`, birds move through a photo of your own. Beaker finds the water, the ground and the sky in it ([how well this works](../../models/README.md#water-and-ground)), and prints where the water and the ground are:

```console
$ beaker animate photos/ --background lake.jpg
In lake.jpg, beaker found water from 47% to 80% of its height, but no ground. If this is wrong, describe it with --stage
```

If beaker is less than 80% sure of something, it counts as neither water nor ground. So in about one of four photos that have room for birds, beaker finds no place for them on the ground or the water, and birds can only fly or sit on wires. To correct this, save the description from the JSON output, edit it, and pass it with `--stage`:

```bash
beaker animate photos/ --background lake.jpg --json | jq -n 'input.animation.stage' > lake.json
beaker animate photos/ --background lake.jpg --stage lake.json
```

You can also write the description yourself:

```json
{"photo":"lake.jpg","sky":0.42,"water":[0.47,0.8],"ground":[0.86,1.0],"horizon":0.4}
```

Heights are fractions of the height of the photo from the top, and widths are fractions of its width from the left. Beaker refuses a description with other fields than these, because they are probably misspelled:

| Field of a stage | Meaning |
|:--|:--|
| photo | Path of the photo, relative to the directory of the JSON file. `--background PHOTO` has priority |
| sky | Where the sky ends: 0 if there is none, and 1 if there is nothing else. This is the only required field |
| water | The far and the near edge of the water on which birds can swim. Omit it if there is no water |
| ground | The far and the near edge of the ground on which birds can stand. Omit it if there is none |
| across | The left and the right end of the water and the ground, if they don't go from side to side, such as `[0.1,0.7]` |
| horizon | The height of the horizon, or where it would be without the trees or hills in front of it. It can be negative, if the camera looked down. Birds get smaller toward it. Without it, all birds have about the same distance |
| eye | How high the camera was above the water or the ground, in meters, such as `1.6`. With it and the `horizon`, birds are as large as they would be there, or somewhat larger if you could hardly see them |
| tones | Beaker measures lightness from the photo to help birds stand out. To supply it yourself, give a 20 × 20 grid as a single list of `[mean, standard deviation]` pairs from 0 to 255, row by row from the top left |
| light | The light there, such as `{"gain":0.66,"haze":0.08,"air":[200,145,90]}`. `gain` is the brightness of the birds, where 1 is that of their photos, and `haze` is how much of the color `air` is in front of them, from 0 to 1. `--light` sets how much of it they get |
| perches | Where birds can sit, such as on a wall. If it is missing, beaker strings wires, in front of the sky if there is enough of it |
| cover | Something that hides the feet of the birds behind it, such as high grass: `{"ridge":[0.63,0.66,0.64],"across":[0.05,0.97],"feet":0.7}`. `ridge` has the heights of its upper edge at even distances from the left to the right edge of the photo, `across` is where birds can be behind it, and `feet` is the height at which the feet of large birds are |

Each object in `perches` is something on which birds sit:

| Field of a perch | Meaning |
|:--|:--|
| name | What you call it, such as `low bough`. Beaker uses it in its reasons, or the kind if it is missing. Two perches can't have the same name, and none can be called `ground` or `water` |
| kind | `bough`, `fence`, `railing`, `post`, `bench`, `wall`, `bridge` or `roof` (or `wire`). It decides which birds from the ground can also be there, and how the feet stand on it |
| line | The edge on which the feet are, from left to right, such as `[[0.1,0.62],[0.4,0.6]]`. A single point, such as the top of a post, has room for one bird |
| stands | The height in the photo at which it stands on the ground. Birds on it get smaller if that is far away. Omit it if it is near |
| meter | How long one meter is at the left and at the right end of the line, as a part of the width of the photo, such as `[0.12,0.12]`. It is used together with `eye` |
| holds | The mass of the heaviest bird that it holds, in grams. Omit it if it holds all of them |

Beaker finds the birds that are in the photo already. They stay where they are, the others can go behind them, and if beaker knows their species, all birds get the right size compared with them.

## Pictures

`beaker pictures` lists the backgrounds and decorations that come with beaker, for `--background` and `--decorations`. With `--json`, it prints one line for each picture:

```json
{"role":"decoration","name":"reeds","kind":"print","short":"Reeds","title":"Yellow-breasted Rail","author":"Robert Havell after John James Audubon","year":"1836","museum":"National Gallery of Art, Washington","license":"CC0 1.0","source":"https://www.nga.gov/artworks/32470","group":"waterside","habitats":["wetland","open_water"]}
```

| Field | Meaning |
|:--|:--|
| role | `background` or `decoration`. In `collage.credits[]`, it can also be `font` |
| name | Its name in beaker. In `collage.credits[]`, the file name if the background is a photo of your own, of which nothing else is known |
| kind | `painting`, `print`, `drawing` or `photo` |
| short | What one sees in it, for decorations. Their `title` is that of the whole picture, from which they were cut out |
| title, author, year | Of the painting, print or photo. `author` is omitted if nobody knows who made it, and `year` if the museum doesn't say it, and for photos that were taken for beaker |
| technique | How it was made, such as `Lithograph with watercolor`. Omitted if the museum doesn't say that |
| museum | Omitted for photos that are not from a museum |
| license | `CC0 1.0` or `Public Domain Mark 1.0` for pictures. You may use all of them for anything |
| source | The page of the museum or the photographer. Omitted for photos that were taken for beaker |
| group | What it shows: `sky`, `water`, `woods`, `fields`, `mountains` or `town` for backgrounds, and `waterside`, `flowers`, `ground`, `boughs` or `sky` for decorations |
| habitats | Habitats of the birds that it suits. Empty for a sky, which suits all birds |
| stage | For backgrounds of scenes, where birds can move in it, in [the same format](#your-own-photo-as-the-background-of-a-scene) as for your own photo |

## Recipes

These examples use [jq](https://jqlang.org):

```bash
beaker detect --json photos/ > birds.jsonl

# List photos with birds
jq -r 'select(.birds[0]) | .photo' birds.jsonl

# List photos with a bird that is clearly sharp
jq -r 'select(any(.birds[]?; .sharpness.verdict == "sharp")) | .photo' birds.jsonl

# List photos in which the head of a bird shows enough detail, with the same limit as in the examples of `cull --min-detail`
jq -r 'select(any(.birds[]?; .sharpness.detail >= 11.5)) | .photo' birds.jsonl

# List photos with a flying bird
jq -r 'select(any(.birds[]?; .pose.name == "flying")) | .photo' birds.jsonl

# List photos of birds on the shore or on open water, unless the habitat is uncertain
jq -r 'select(.habitat.name == "shore" or .habitat.name == "open_water") | .photo' birds.jsonl

# Count the poses
jq -r '.birds[]? | .pose.name // "uncertain"' birds.jsonl | sort | uniq -c

# Make a collage of flying birds only
jq -c '(.birds | values) |= map(select(.pose.name == "flying"))' birds.jsonl | beaker collage -o flying.png

# Leave out doubtful birds (records with errors stay as they are)
jq -c '(.birds | values) |= map(select(.confidence >= 0.7))' birds.jsonl | beaker collage -o confident.png

beaker identify --json birds.jsonl > names.jsonl

# Print what each bird does in an animation, and why
beaker animate --json names.jsonl | jq -r '.photo as $p | .animation.birds[]? | [$p, .name, .verb, .reasons[0].known] | @tsv'

# List where the background and the decorations of a collage come from
beaker collage photos/ --background picture --decorations --json | head -n 1 | jq -r '.collage.credits[] | "\(.title), \(.author): \(.source)"'

# Count the birds of each species
jq -r '.birds[]?.species | select(.rank == "species") | .english' names.jsonl | sort | uniq -c | sort -n

# Only cull photos of owls
jq -c 'select(any(.birds[]?; .species.family.order == "Strigiformes"))' names.jsonl | beaker cull

# List the species from the smallest to the largest, with their mass in grams
jq -r '.birds[]?.species | select(.rank == "species") | [.traits.mass_grams, .english] | @tsv' names.jsonl | sort -n | uniq

# List the birds that eat seeds
jq -r '.birds[]?.species | select(.traits.diet.seeds >= 30) | .english' names.jsonl | sort -u

# Try photos that failed again
jq -c 'select(.error) | {photo}' names.jsonl | beaker identify --json
```

To split the work between two computers that have access to the same directory, split the records. Run the last command with `part-ab` on the second computer:

```bash
split -n l/2 birds.jsonl part-      # creates part-aa and part-ab
beaker identify --json part-aa > names-aa.jsonl
```

## Using beaker from Python or another language

Loading a model takes longer than processing a photo. If your program processes photos one at a time, it should therefore start beaker once and keep it running. For example, in Python:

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

In Rust, you can use the [library](../../beaker/src/lib.rs) directly.
