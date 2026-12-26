# Birds and outlines

Each sheet is a picture that asks one of four questions about photos. Its top line says which. A sheet holds up
to six items; each has a white number in its top left corner. On a sheet with question 4 there is only item 1.

Coloured lines outline things in the photos. Some were drawn round birds, others are wrong on purpose or by
accident. The small views below or beside a photo show the same place without the coloured lines, some of them
enlarged: look there for what the lines hide.

Open every sheet yourself, one at a time, and look at every item. Judge each by itself, by what you see. Do not
guess from other items, do not expect any share of the answers, and do not look for other files. If two answers
seem possible, look again; if you still cannot tell, answer `unsure`.

**A living bird** is any real bird, wild, tame or caged, also if it is half hidden, blurred or far away. A whole dead
bird counts too.
**A likeness** is a drawing, print, statue, toy, decoy, kite, mask or logo of a bird, a bird on a screen, or a
stuffed one. Feathers, eggs, meat, other animals and everything else are neither.

## Question 1: whose is the part in the white frame?

The white frame marks a small spot. The coloured outlines A, B, C, … were drawn round birds. An outline belongs to
the one bird that it fits best as a whole, not to every bird that it crosses. The spot often lies inside several
outlines, so follow the neck to the body.

Column `a`:

- a letter: the frame is round the head, an eye or the beak of a bird, or most of it, and this is that bird's
  outline.
- several letters, such as `AB`: the same, and these outlines all belong to that one bird.
- `none`: it is a head, an eye or a beak, but of a bird to which none of the outlines belongs.
- `not`: it is something else: another part of a bird, another animal, a leaf, nothing.
- `unsure`

## Question 2: what do the two outlines show?

Below the photo are the same place without lines, then what is in A, then what is in B.

Column `a`:

- `same`: both are round the same bird, and each takes in most of it.
- `piece`: both are on the same bird, but one of them takes in only a piece of it, less than about two thirds of
  what the other shows of it.
- `two`: each belongs to another bird, also if one of them takes in only a part of its bird.
- `group`: one is round two or more birds together, and the other round one of these.
- `nobird`: at least one of them is round no living bird.
- `unsure`

## Question 3: what is outlined, and how many other living birds are there?

The enlarged view shows the outlined place. Some photos have no outline.

Column `a`, the outlined thing: `living`, `likeness`, `neither` or `unsure`; `-` if nothing is outlined.

Column `b`, all other living birds in the photo, however small: `0`, `1`, `2`, `3` for three or more, or `unsure`.
If the outline takes in several birds, one of them is the outlined one and the others count here.

## Question 4: which outlines are wrong, and how many birds have none?

Column `a`, the numbers of the outlines that are round no living bird, with spaces between them: `2 5`; `-` if there
are none.

Column `b`, the numbers of the outlines that are superfluous; `-` if there are none. Superfluous is an outline

- round a bird that another outline fits better,
- round a piece of a bird, if another outline takes in all or more of that bird,
- round several birds together.

The only outline of a bird is not superfluous, even if it is loose or misses a part. No number stands in both
columns.

Column `c`, how many living birds have no outline of their own: `0`, `1`, `2`, … Count a bird if you can recognise it
as one at this size. Estimate if there are more than ten. `unsure` if you cannot say.

## Answers

One CSV file for all sheets, with this first line and one line for each item. Columns that a question does not
use stay empty.

```
sheet,item,a,b,c
001,1,B,,
001,2,none,,
002,1,two,,
003,1,living,0,
004,1,2 5,-,1
```
