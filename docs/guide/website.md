# An animation on your website

`beaker animate` can save an animation as a script, which draws it on a canvas in your page. You need no video player, no library and no other files:

```bash
beaker animate photos/ -o birds.js     # for a page of your own
beaker animate photos/ -o birds.html   # a complete page with the same, to look at or for an iframe
```

The [GUI](../../beaker-gui/) makes the same files. On the page Collages, choose how much the birds move, then "Save", and then "Script" or "Web page". They show what was on the page, so they are 36 seconds long.

Upload `birds.js`, and write this where the animation should be:

```html
<script src="birds.js"></script>
```

The animation is as wide as that place, and as smooth and as sharp as the screen allows, because the browser draws the birds while you look at them. A file of two minutes usually has less than 1 MB, of which about half is the background. A GIF of 36 seconds has up to 20 MB. The options `--flock`, `--input` and `--explain` only work for GIFs. The default length is 120 seconds, and another minute only adds about 30 KB. `--size` sets the shape of the picture. It also decides how many pixels the birds have in the file, which is enough for a place up to twice as wide.

## Options

Set them as attributes of the script:

| Attribute | Description |
|---|---|
| `data-canvas="#birds"` | Draw on this canvas instead of a new one. The value is a CSS selector |
| `data-credits="#credits"` | Write the credits of the pictures into this element |

```html
<canvas id="birds" style="width: 100%"></canvas>
<p id="credits"></p>
<script src="birds.js" data-canvas="#birds" data-credits="#credits" defer></script>
```

If your canvas has another shape than the animation, set `object-fit: cover` in its style to cut off what doesn't fit. Several animations can be on one page.

The canvas has an object `beaker` that you can use in your own scripts:

| Property | Description |
|---|---|
| `play()`, `pause()`, `isPaused` | Start and stop the animation |
| `time`, `seconds` | The current moment, which you can change, and the length, in seconds |
| `credits` | The credits as a list of texts |
| `ready` | A promise that resolves when the first picture is there |

For example, this button stops the birds and lets them go on:

```html
<button type="button">Pause</button>
<script>
  document.querySelector("button").onclick = () => {
    const birds = document.querySelector("#birds").beaker;
    if (birds.isPaused) birds.play();
    else birds.pause();
  };
</script>
```

## What it does by itself

- It stops while it isn't visible, for example after scrolling or in another tab, and then goes on from there.
- It stands still if somebody prefers reduced motion in the settings of their system.
- Screen readers read the names of the birds. To write your own description, use a canvas of your own with an `aria-label`.
- If the browser has no WebGL, it shows a still picture.
- It works under a strict content security policy. The page only has to allow the script, for example with `script-src 'self'`. It makes no requests, and uses no inline styles and no `eval`. For `birds.html`, the policy would have to allow inline scripts, so use `birds.js` if your pages have one.

It works in all browsers from 2021 or later.

## Credits and privacy

The comment at the top of the file says where the pictures come from, as far as beaker knows. Beaker's own backgrounds are in the public domain or CC0, so you don't have to name anybody, but the photographers and painters are worth a line. The file contains the cutouts of your birds, and the names of their species. It doesn't contain the rest of your photos, their file names, or their metadata.
