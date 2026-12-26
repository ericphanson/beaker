# Which shots would you keep?

You get a folder of sheets, PNG files with a few numbered questions each. Each question shows two or more
shots, in no particular order. Imagine that they are yours, that you are clearing out your photos, and that
you want to keep no more than you need. Say what you see: your own judgement is asked for. Some shots come up
in several questions. Answer each question by itself, whatever you answered before.

- Open the sheets one by one, in the order of their names, at their own size. Do not shrink them.
- Judge by eye. Do not run a program on the pictures, do not measure them.
- Open nothing but the sheets and this text, and do not ask anybody about the pictures.
- Answer every question. Look again when in doubt.

## How the shots are shown

White lines part the questions. `3a`, `3b` … are the shots of question 3. Each shot has two views: all of it,
made smaller, and a piece of it at the photo's own pixels, enlarged where the bird is small and made smaller
where its head would not fit. All pieces of a question are enlarged or made smaller alike. Use the first view
for what the photo shows, the second for sharpness. The piece can miss the bird; then judge by the whole.
Little steps along edges come from the enlargement and are not blur.

Most shots show birds, some show something else. Judge those by their main thing.

A folder may hold both kinds of sheets below, or only the first.

## Sheets named `two-…`: two shots, beside each other

| Column | Question | Answers |
|---|---|---|
| `bird` | Is there a live bird in at least one of the two? No statues, toys, pictures of birds or dead ones. | `yes` · `no` · `unsure` |
| `one` | Would one of the two do for both? | see below |
| `best` | Which one would you keep, if only one? | `a` · `b` · `ab`: it does not matter |
| `reject` | Which would you throw away for a fault, even if it were the only one? | `a` · `b` · `ab` · `-`: neither |

`one`:

- `yes`: both show the same in much the same way. You would keep the better one and not miss the other.
  Differences that nobody would miss, such as a head turned a little or a step to the side, do not matter,
  nor does it matter if one of them is worse.
- `no`: each shows something that you would miss without it: another subject, another behaviour, a clearly
  different pose, or another view, such as close by and from afar.
- `unsure`: you cannot tell, for example because the subject is too small to see.

For `best` everything counts that matters to you in a photo: whether the subject is sharp, its pose, what hides
it, the light, the frame. Look for the difference, also in the second view, before you say `ab`. Answer it even
if you would rather keep both.

A **fault** spoils the photo: the subject is blurred, cut off, hidden, turned away so that nothing of it can
be recognised, or far too dark or bright. A shot that is only less good than another has no fault.

## Sheets named `more-…`: three shots or more

| Column | Question | Answers |
|---|---|---|
| `bird` | Is there a live bird in at least one of the shots? | `yes` · `no` · `unsure` |
| `groups` | Which shots belong together, so that one of them would do for all of the group? | the letters of each group, with a space between groups |
| `best` | Which one would you keep, if only one of all? | its letter; several letters if they are equally good |
| `reject` | Which would you throw away for a fault, even if they were the only ones? | their letters, or `-` for none |

The meaning of `groups` is that of `one` above. `abc` says that one of the three would do for all; `ac b` that
`b` shows something else; `a b c` that you would miss each of them. Every letter appears once.

## What you hand in

Two CSV files in the folder you were given, or several of each if you work in portions. Any name ending in
`.csv` will do. The first line has the names of the columns. One line per question, in small letters, without
extra text:

```csv
sheet,item,bird,one,best,reject
two-001,1,yes,yes,b,-
two-001,2,yes,no,ab,a
```

```csv
sheet,item,bird,groups,best,reject
more-001,1,yes,abc,b,-
more-001,2,yes,acd b,ac,d
```

A sheet has up to six questions of two shots, or up to three of more. Check at the end that no sheet and no
question is missing.
