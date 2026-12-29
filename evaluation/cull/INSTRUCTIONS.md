# Keep or delete?

A photographer comes home from a day of birds with a long lens and clears out the shots. You do it in their place. You
get a folder of sheets, PNG files with up to three photos each.

- Open the sheets one by one, in the order of their names, at their own size: 1800 by 1800 pixels. Do not shrink them.
- Judge by eye. Do not run a program on the pictures, do not measure them.
- Open nothing but the sheets, the examples and this text, and do not ask anybody about the pictures.
- Answer every question about every photo by itself, whatever you answered before. Some come up again. In doubt,
  look again.

## First the examples

`example-1.png` to `example-4.png` show ten photos with what the photographer said of them. Look at them closely before
you begin: they are the standard. This photographer is strict, and does not make allowance for a small or distant bird:
it is not enough that a photo is as clear as so few pixels can be. The ten were drawn by lot. They show where the line
lies, not how often each answer is right.

## How the photos are shown

Each photo has two views beside each other:

- `the photo`: all of it, made smaller where it has to be. It shows the light, the distance and what the photo is of.
- `the head`, or `the bird` where no head was found: a piece of the photo round it. A small head is enlarged up to
  three times by repeating its pixels. The little steps that this makes along edges are not blur.

If the head is too large for the sheet, there are three views: the photo, the head made smaller, and `a piece` of it at
its own size. Making a picture smaller hides blur, and at its own size a very large picture always looks a little soft.
Use both, as you would when you look at a photo on the screen and then zoom in.

If only `the photo` is shown, no bird was found. There may be one all the same.

The view can be of the wrong place, or of one bird of several. Then judge by the whole photo, and by the bird that is
the sharpest.

## What you answer

| Column | Question | Answers |
|---|---|---|
| `verdict` | Imagine that it is your photo. Judging only how sharp the bird is, would you keep it or delete it? | `keep` · `unsure` · `delete` |
| `sharpness` | How sharp is the bird's head, or the bird if no head is to be seen? | `sharp` · `soft` · `blurred` · `unsure` |
| `shows` | What of the bird is there to be seen, in any view? | `head`: with its eye or its bill · `body`: a bird or a part of one, but its head is hidden, turned away or outside · `none`: no bird that you can make out |

**`verdict`** is about sharpness alone. The pose, the light, the frame, how rare the bird is, whether it is alive, and
noise do not count. `unsure` is an answer like the others: it is for photos that you would look at again before you
decide, not for sheets that you have not looked at closely. If there is no bird to be seen, delete the photo.

**`sharpness`** says what you see, whatever you do with the photo:

- `sharp`: crisp. The edges of the eye, the bill and the markings are clean, and there is fine detail in the feathers.
- `soft`: shapes and markings are clear, but edges are a little smeared or the finest detail is missing.
- `blurred`: edges are broad or doubled, and the eye or the markings run into their surroundings.
- `unsure`: you cannot tell, for example because it is too dark, almost all covered, or not there.

## What you hand in

One CSV file, or several if you work in portions. The first line has the names of the columns. One line for each photo,
in small letters, without extra text. In the lowest right corner of each sheet stand four tiny letters. Write them in
`code` in each line of that sheet: they show that you saw it at its own size. If you cannot read them, say so when you
hand in, and do not guess.

```csv
sheet,item,code,verdict,sharpness,shows
sheet-001,1,abcd,delete,soft,head
sheet-001,2,abcd,keep,sharp,head
sheet-001,3,abcd,unsure,soft,body
```

Check at the end that no sheet and no number is missing.
