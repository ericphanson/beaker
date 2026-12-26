# How sharp are these pictures?

You get a folder of sheets, PNG files with a few numbered pictures each. Most pictures are cut out of
photos of birds; some show other things. Say what you see. There is no list of right answers to look
for, and what you answer for one picture says nothing about the next.

- Open the sheets one by one, in the order of their names, at their own size. Do not shrink them.
- Judge by eye. Do not run a program on the pictures, do not measure them.
- Open nothing but the sheets and this text, and do not ask anybody about the pictures.
- Answer every question about every picture. When in doubt, take the answer that fits best.

## How the pictures are shown

Next to each number stands the scale. `x3` means that each pixel of the photo is drawn as 3 by 3
pixels, so that a small picture can be seen at all. The little steps that this makes along edges are
not blur. A small picture cannot show single feathers: ask whether it is as clear as a picture of so
few pixels can be.

A large picture has two views beside each other under one number: `all`, made smaller, and `part`, a
piece of it at full size. They are one picture and get one answer. Use both: the smaller view hides
slight blur, which the piece at full size shows.

## Sheets named `one-…`: single pictures

| Column | Question | Answers |
|---|---|---|
| `shows` | What is there? | `head`: the head of a bird, with its eye or its bill to be seen · `body`: a bird or a part of one, but its head is hidden, turned away or outside · `none`: no bird that you can make out |
| `sharpness` | How sharp is the bird's head, or the bird if there is no head, or else the main thing? | see below |
| `cause` | What kind of blur is it? | `none` · `focus`: smeared alike in all directions · `motion`: smeared or doubled in one direction · `other`: something else, such as a dirty window, haze or heavy compression, or you cannot tell |
| `grain` | How much noise is there, speckles that do not belong to what is shown? | `none` · `some`: visible in smooth places · `strong`: it covers fine detail |
| `plumage` | What do the visible feathers look like? | `plain`: large areas of one colour · `patterned`: streaks, bars, spots · `unsure`: cannot tell, or no bird |
| `elsewhere` | Is something else in the picture, such as a twig, leaf, water or the background, clearly sharper than the bird? | `yes` · `no` |

`sharpness` is about blur only, not about noise, light, colours, size or beauty:

- `sharp`: crisp. The edges of the eye, the bill and the markings are clean, and fine detail is there as
  far as the size of the picture allows.
- `soft`: the shapes and markings are clear, but edges are a little smeared and the finest detail is
  missing. You would still use the photo.
- `blurred`: edges are broad or doubled, and details such as the eye or the markings run into their
  surroundings. You would reject the photo for it.
- `unsure`: you cannot tell, for example because it is too dark or almost all covered.

## Sheets named `two-…`: pairs

`1A` stands above `1B`; they are a pair.

| Column | Question | Answers |
|---|---|---|
| `sharper` | In which picture is the bird's head sharper? If one of them shows no head, compare the birds; if there are no birds, compare the pictures. | `a` · `b` · `same`: you see no difference in sharpness · `unsure`: they cannot be compared |
| `keep` | You may keep one of the two photos and judge by these pictures. Which one? | `a` · `b` · `same`: it does not matter |

`sharper` is about blur only. `keep` is about whatever matters to you in a photo of a bird.

## What you hand in

Two CSV files in the folder you were given, or several of each if you work in portions. Any name
ending in `.csv` will do. The first line has the names of the columns. One line per number, in small
letters, without extra text:

```csv
sheet,item,shows,sharpness,cause,grain,plumage,elsewhere
one-001,1,head,soft,focus,none,patterned,no
one-001,2,none,unsure,other,strong,unsure,no
```

```csv
sheet,item,sharper,keep
two-001,1,a,a
two-001,2,same,b
```

A sheet has up to six numbers, or up to three pairs. Check at the end that no sheet and no number is
missing.
