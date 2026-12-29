# Birds and outlines

Each sheet is a picture with up to nine photos. Every photo has a number in its top left corner. In some
photos, thin coloured lines (yellow, magenta or cyan) outline one or more things. Below or beside a photo there
can be up to three small magnified views: the first shows a small outlined thing without lines, the others show
it, or a second one, with lines.

At most two things are magnified. Judge the others by the whole photo; if they are too small there, take them
to be like the magnified ones unless something speaks against it.

Judge each photo by itself, by what you see. Open every sheet yourself, one at a time, and look at every photo.
Do not guess from the other photos, and do not look for other files. If two answers seem possible, look
again; if you still cannot tell, answer `unsure`.

## Photos with outlines: three questions

**bird** - Is everything that is outlined a real bird?

- `yes`: every outlined thing is a real bird, or the part of one that can be seen. Alive or dead, wild or tame.
- `no`: at least one outlined thing is something else: a toy, statue, sign, drawing, a bird on a screen or on a
  printed thing, a feather, food, another animal, any object, or nothing in particular.
- `unsure`

**outline** - Do the outlines follow the things that they are meant to outline?

- `right`: they follow the edges. Small faults do not matter: a missing foot, a thin branch
  included, an edge that is slightly off.
- `wrong`: for at least one outlined thing, more than about a tenth of it is outside the line, or the line
  takes in something else of that size. Also if the line is beside the thing, or round nothing.
- `unsure`

What is in front of a bird, such as a twig or the bars of a cage, may be inside or outside the line; both are
right. A part that is hidden, or beyond the edge of the photo, is not missing. If a magnified view is blurred,
the thing is only a few pixels large; then the outline is right if it covers most of the thing and little else.

**every** - Is every real bird in the photo outlined?

- `yes`: no real bird is left without an outline, or only birds less than a third as long as the longest
  outlined one.
- `no`: a real bird at least a third as long as that has no outline. Also if nothing real is outlined and there
  is a real bird. Two birds inside one line are both outlined.
- `unsure`

## Photos without outlines: one question

**bird** - Is there a real bird anywhere in the photo?

- `yes`: at least one, however small. The meaning of a real bird is the same as above.
- `no`
- `unsure`: something could be a bird, but it cannot be told.

Write `-` for **outline** and **every**.

## Answers

One CSV file for all sheets, with this first line and one line for each photo:

```
sheet,item,bird,outline,every
001,1,yes,right,yes
001,2,no,right,yes
001,3,no,-,-
```

`sheet` is the name of the picture file without `.png`, `item` the number in the corner of the photo. The numbers go
on from sheet to sheet. Every number appears once. Use only the words above, and add no other columns.
