# Describe birds: view, contact, activity, light

Each sheet shows up to six birds. Each picture has rulers from 0 to 100 at the top (x, from left to right) and at the left (y, from top to bottom), and the name of the bird in its lower left corner. Describe the bird in the middle of the picture, whose longer side takes up about 70 of the 100, and ignore all others.

**Look at the sheets with Read, several in one message, and judge only by looking.** Write no program that looks at the pictures, crop nothing, and read nothing outside of your folder.

After every four sheets, append one line for each bird to the file that you were told, with these five parts:

```text
train-0001 | 0.3 0 | standing 45.5 71 60 72.5 | still | soft - side
train-0002 | 0 -0.8 | air | flying | hard 11 camera
train-0003 | -0.6 0.2 | swimming 18 64 83 61 | sleeping | medium 1 behind
```

## 1. View: two numbers

- **Toward**, from -1 to 1: how far the body points toward the camera. 0 is a bird seen exactly from the side, 0.5 is halfway between the side and the front (45 degrees, breast visible), and 1 comes straight at the camera. Negative numbers are for birds seen from behind: -0.5 halfway, and -1 exactly from behind. Judge by the line from the tail to the breast, **not by the head**, which is often turned.
- **Above**, from -1 to 1: which side of the bird's own body shows. 0 is level with the bird, 0.5 means that we look down on its back at 45 degrees, and 1 that only the back can be seen. Negative numbers mean that we see the belly: -1 for a bird that flies right above us.

Use steps of 0.1. Many birds are seen from the side and level, but don't write 0 out of habit.

## 2. Contact: what carries the bird

**This is the most important question, so take the most care here.** Write one of these words, followed by the two ends of a line, x and y of the left end and then of the right end:

- `standing`: on the ground, a branch, a trunk, a wire or anything else, also if it sits or clings. **The line is where the feet hold on**: along the edge of the ground or branch, from the outer side of one foot to the outer side of the other, with the slope of the ground or branch. On a trunk or stem it can be steep. It is often not the lowest part of the bird, because the tail hangs below the branch.
- `wading`: the legs are in the water, and the body isn't. The line runs from one leg to the other where they enter the water.
- `swimming`: the body is in the water. The line runs along the surface of the water, from the left end of the body to its right end.
- `air`: it touches nothing. No line. Also for a bird that is just about to land and doesn't touch anything yet.

Read the ends off carefully: compare them with the nearest lines of the grid, which are 10 apart. An error of 1 or 2 is fine, and one of 4 is not.

If the feet are hidden behind feathers, grass, leaves or the edge of the branch, mark where they must be, judging by the branch, the ground and the legs: a perch that disappears behind the body on one side and comes out on the other tells you the place. If only one foot can be seen, the line is as wide as that foot. Only if you would have to guess by more than about 5, write the word alone.

## 3. Activity: one word

Take the first one in this list that fits:

| Word | When |
|---|---|
| `landing` | The wings are open, and the bird is just leaving or reaching a perch, the ground or the water: it touches it, or its legs reach for it. Taking off counts, too |
| `carrying` | Something is in its bill or its feet: food, prey, or material for a nest |
| `eating` | Its bill is at or in food, a flower, the ground or the water, to eat, drink or look for food, and nothing can be seen in the bill |
| `preening` | It cares for its feathers: the bill is in them, or it scratches itself, bathes or stretches a wing |
| `sleeping` | The bill is tucked into the feathers of the back, or the eyes are closed in a bird at rest |
| `singing` | The bill is clearly open and empty |
| `flying` | It flies, and none of the above fits |
| `swimming` | It swims, and none of the above fits |
| `walking` | It walks, runs or hops: a foot is lifted, or the legs are apart as in a step |
| `still` | It stands, sits or clings, and none of the above fits |

## 4. Light: three words

- **How hard**: `soft` for an overcast sky or shade, without shadows on the bird. `medium` for one side that is brighter than the other, or shadows with soft edges. `hard` for direct sun or a flash, with clear borders between light and shadow, or glaring white parts.
- **From where in the picture**: the hour on a clock face laid over the picture. 12 is light from the top, 3 from the right, 9 from the left, and 1 from the top and a little from the right. Look at which parts of the bird are the brightest, and where its shadow falls. Write `-` for soft light, and if the light has no direction in the picture because it comes straight from the camera or from behind the bird.
- **From which depth**: `camera` if the side of the bird that we see is lit, as with the sun behind the photographer or a flash. `behind` if we see its shaded side: it is dark against a bright background, or has a bright rim. `side` for everything between.

## If a bird can't be described

If the picture shows no real bird, or only a part of one, write `train-0001 | bad | the reason in a few words`.

When you are done, check that the file has one line for each bird in `list.txt`. Answer only with the number of lines and with anything that was unclear, in a few sentences.
