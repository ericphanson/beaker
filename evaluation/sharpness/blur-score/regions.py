# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "opencv-python-headless"]
# ///
"""Python implementation of beaker/src/sharpness.rs, and tests with synthetic blur.

The tests blur photos from CUB-200-2011, measure the heads and the birds, and print the tables of the section
"Evidence" in README.md. They also need the segmentations of the dataset, in segmentations/ next to CUB_200_2011.

usage: uv run regions.py <CUB_200_2011> [--n 100] [--jobs 3]
       uv run regions.py --photo PATH [--box X Y WIDTH HEIGHT]
"""

import argparse
import itertools
import random
from collections import defaultdict
from contextlib import contextmanager
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

# The constants of the method. evaluation/sharpness/score.py changes them to test whether each of them is needed.
DENOISE, REBLUR = 1.0, 2.0  # px
BLOCK, FLATTEST = 8, 0.1
NOISY, EVEN, SMALLEST = 0.03, 0.35, 32
WORST, SHARED = (
    True,
    0.02,
)  # use the blurriest direction, and add this fraction of the total energy to each
BLACK, BLOWN_OUT = 5, 250
DETAIL = (
    20,
    3,
)  # √size / edge width: a head is sharp from the first on, and blurred up to the second
WORDS = ("sharp", "uncertain", "blurred")
USUAL = 200  # px; in a larger head, edges may be (size / USUAL)^WIDER times as wide
WIDER = 0.25
MIDDLE = 0.6  # fraction of the width and height of the head's box that is measured; the corners show the background
TIE = 0  # if the blur of two shots differs by less than this, `cull` keeps both
# The labels of beaker 0.7, which the first two rounds of evaluation/sharpness are about
SHARP, BLURRED = (
    (0, 1.2),
    (0, 1.9),
)  # px; the zeros are factors for limits that grow with √side
VERDICTS = ("sharp", "soft", "blurred")


def half_gauss(sigma):
    x = np.arange(-reach(sigma), reach(sigma) + 1)
    w = np.exp(-0.5 * (x / max(sigma, 1e-9)) ** 2).astype(np.float32)
    return w / w.sum()


def reach(sigma):
    return int(np.ceil(3 * sigma))


def patch(gray, x, y, width, height, factor, margin):
    """Crops a rectangle with a margin from a photo that is downscaled by `factor`, averaging the pixels."""
    rows, cols = gray.shape[0] // factor, gray.shape[1] // factor
    x0, y0 = max(x - margin, 0), max(y - margin, 0)
    x1, y1 = min(x + width + margin, cols), min(y + height + margin, rows)
    part = gray[y0 * factor : y1 * factor, x0 * factor : x1 * factor]
    if factor > 1:
        part = cv2.resize(part, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
    sides = (
        y0 - y + margin,
        y + height + margin - y1,
        x0 - x + margin,
        x + width + margin - x1,
    )
    return cv2.copyMakeBorder(part, *sides, cv2.BORDER_REPLICATE)


def gradients(p, inset):
    left, centre, right = p[:, :-2], p[:, 1:-1], p[:, 2:]
    across, along = right - left, left + 2 * centre + right
    gx = across[:-2] + 2 * across[1:-1] + across[2:]
    gy = along[2:] - along[:-2]
    cut = slice(inset - 1, 1 - inset or None)
    return gx[cut, cut], gy[cut, cut]


def survival(gray, weights, x, y, width, height, factor):
    """Returns the fraction of the edge energy that remains after a second blur, for all directions together and for the
    direction in which it is highest. Also returns how much the second blur reduces the energy of the flattest blocks
    compared to the mean, and whether the region only contains noise."""
    margin = reach(DENOISE) + reach(REBLUR) + 1  # for both blurs and the Sobel filter
    p = patch(gray, x, y, width, height, factor, margin)
    calm, again = half_gauss(DENOISE), half_gauss(REBLUR)
    fine = cv2.sepFilter2D(p, -1, calm, calm)
    coarse = cv2.sepFilter2D(fine, -1, again, again)
    if weights is None:
        w = np.ones((height, width), np.float32)
    else:
        w = patch(weights, x, y, width, height, factor, 0)
    starts = np.arange(0, height, BLOCK), np.arange(0, width, BLOCK)

    def by_block(values):
        return np.add.reduceat(np.add.reduceat(values, starts[0], 0), starts[1], 1)

    tensors, energies = [], []
    for image in (fine, coarse):
        gx, gy = gradients(image, margin)
        sums = [
            float((w * a * b).sum(dtype=np.float64))
            for a, b in ((gx, gx), (gy, gy), (gx, gy))
        ]
        tensors.append(np.array([[sums[0], sums[2]], [sums[2], sums[1]]]))
        energies.append(by_block(w * (gx * gx + gy * gy)))
    before, after = tensors
    if np.trace(before) <= 0:
        return None
    overall = np.trace(after) / np.trace(before)
    means = [np.trace(t) / w.sum(dtype=np.float64) for t in tensors]
    # Adding some of the total energy prevents a direction with hardly any edges from determining the result.
    before, after = (t + SHARED * np.trace(t) * np.eye(2) for t in tensors)
    worst = np.linalg.eigvals(np.linalg.solve(before, after)).real.max()

    area = by_block(w)
    middles = fine[margin + BLOCK // 2 :: BLOCK, margin + BLOCK // 2 :: BLOCK]
    middles = middles[: len(starts[0]), : len(starts[1])]
    # Overexposed and black areas don't show any noise, because the values are clipped.
    usable = (area >= BLOCK * BLOCK / 2) & (middles >= BLACK) & (middles <= BLOWN_OUT)
    blocks = np.stack([e[usable] / area[usable] for e in energies])
    flattest = np.zeros(2)
    if blocks.shape[1] * BLOCK**2 >= SMALLEST**2:
        tenth = max(int(blocks.shape[1] * FLATTEST), 1)
        order = np.argsort(blocks[0])[:tenth]
        flattest = blocks[:, order].mean(1) / means
    only_noise = flattest[0] > EVEN
    return overall, worst, flattest[0] - flattest[1], only_noise


def edge_width(gray, box, mask=None):
    """Returns the width of the edges in the region in pixels, or `None` if there are no edges."""
    x, y, w, h = box
    widest, all_noise, factor = 0.0, True, 1
    while True:
        x0, y0, x1, y1 = (
            -(-x // factor),
            -(-y // factor),
            (x + w) // factor,
            (y + h) // factor,
        )
        if factor > 1 and min(x1 - x0, y1 - y0) < SMALLEST:
            break
        found = survival(gray, mask, x0, y0, x1 - x0, y1 - y0, factor)
        if found is None:
            break
        overall, worst, noise, only_noise = found
        ratio = min(worst if WORST else overall, 0.9999)
        width = REBLUR * ratio / np.sqrt(1 - ratio**2)
        # This is at full resolution and includes the denoising blur of 1 px. The limits for the labels take that into account.
        squared = factor**2 * (width**2 - DENOISE**2) + 1
        widest = max(widest, np.sqrt(max(squared, 0)))
        all_noise &= only_noise
        if noise <= NOISY and not only_noise:
            break
        factor *= 2
    return None if all_noise else widest


def word(width, size):
    """The label of a head of `size`, the square root of the area of its box"""
    detail = size**0.5 / max(width, 1e-6)
    return WORDS[int(detail < DETAIL[0]) + int(detail <= DETAIL[1])]


def verdict(width, pixels):
    """The label of beaker 0.7"""
    sharp, blurred = (max(a * pixels**0.5, least) for a, least in (SHARP, BLURRED))
    return VERDICTS[int(width > sharp) + int(width >= blurred)]


def in_head(width, size):
    """Converts the width of an edge in a head of `size`, the square root of the area of its box, to the equivalent width
    in a head of the usual size. The width is not changed for smaller heads."""
    return width / max(size / USUAL, 1) ** WIDER


def blur_score(ratio):
    return 100 * float(np.clip((ratio - 0.15) / 0.85, 0, 1))


def measure(gray, box, mask=None, head=0):
    """Returns `blur`, `resolved` and the label. If there is a mask of zeros and ones, the box is reduced to the extent of
    the mask. If the box is the middle of a head, `head` is the size of the whole head, which affects `blur`. The label
    is only meant for heads."""
    if mask is not None:
        x, y, w, h = box
        rows, columns = np.nonzero(mask[y : y + h, x : x + w])
        x, y = x + columns.min(), y + rows.min()
        box = x, y, np.ptp(columns) + 1, np.ptp(rows) + 1
    width = edge_width(gray, box, mask)
    if width is None:
        return 100.0, 0.0, "blurred"
    pixels, usual = min(box[2:]), in_head(width, head)
    return (
        blur_score(usual / np.hypot(usual, 2)),
        pixels / max(width, 1e-6),
        word(width, head),
    )


def middle(box):
    """Returns the part of a head's box that is measured. The box is given by two of its corners."""
    x0, y0, x1, y1 = box
    dx, dy = (x1 - x0) * (1 - MIDDLE) / 2, (y1 - y0) * (1 - MIDDLE) / 2
    return x0 + dx, y0 + dy, x1 - dx, y1 - dy


def grey(rgb):
    return rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)


# Test photos -----------------------------------------------------------------------------------------


def head_boxes(cub):
    """Yields the path, the box of the head and the box of the bird. The box of the head is derived from the keypoints, as in
    models/detector/training/pack.py."""

    def table(name):
        return [line.split(" ", 1) for line in (cub / name).read_text().splitlines()]

    parts = dict(table("parts/parts.txt"))
    on_head = {"beak", "crown", "forehead", "left eye", "nape", "right eye", "throat"}
    points = defaultdict(list)
    for photo, rest in table("parts/part_locs.txt"):
        part, x, y, visible = rest.split()
        if visible == "1" and parts[part] in on_head:
            points[photo].append((float(x), float(y)))
    birds = {k: np.array(v.split(), float) for k, v in table("bounding_boxes.txt")}
    for photo, path in table("images.txt"):
        x, y, w, h = birds[photo]
        if len(points[photo]) < 3:
            continue
        p = np.array(points[photo])
        extent = np.linalg.norm(p[:, None] - p[None], axis=-1).max()
        size = np.sqrt(w * h)
        margin = np.clip(0.15 * extent, 0.02 * size, 0.08 * size)
        head = (*(p.min(0) - margin), *(p.max(0) + margin))
        yield cub / "images" / path, head, (x, y, x + w, y + h)


def pixels_of(box, scale, shape):
    x0, y0, x1, y1 = np.array(box) * scale
    x0, y0 = max(int(x0), 0), max(int(y0), 0)
    return (
        x0,
        y0,
        min(int(np.ceil(x1)), shape[1]) - x0,
        min(int(np.ceil(y1)), shape[0]) - y0,
    )


def to_bytes(image):
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


def gauss(image, sigma):
    return cv2.GaussianBlur(image, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)


def motion(image, length, angle):
    size = 2 * int(np.ceil(length / 2)) + 3
    kernel = np.zeros((size, size), np.float32)
    for t in np.linspace(-length / 2, length / 2, int(20 * length)):
        x, y = size // 2 + t * np.cos(angle), size // 2 + t * np.sin(angle)
        kernel += np.outer(
            np.clip(1 - abs(np.arange(size) - y), 0, 1),
            np.clip(1 - abs(np.arange(size) - x), 0, 1),
        )
    return cv2.filter2D(
        image, -1, kernel / kernel.sum(), borderType=cv2.BORDER_REPLICATE
    )


def defocus(image, radius):
    size = 2 * int(np.ceil(radius)) + 1
    grid = (np.arange(size * 8) + 0.5) / 8 - size / 2
    inside = grid[:, None] ** 2 + grid[None] ** 2 <= radius**2
    kernel = inside.reshape(size, 8, size, 8).mean((1, 3)).astype(np.float32)
    return cv2.filter2D(
        image, -1, kernel / kernel.sum(), borderType=cv2.BORDER_REPLICATE
    )


def jpeg(image, quality):
    return cv2.imdecode(
        cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])[1], 1
    )


def camera(image, noise, rng):
    """Simulates a sensor with a color filter array. After demosaicing, the noise is no longer white."""
    h, w = (n // 2 * 2 for n in image.shape[:2])
    raw = np.empty((h, w), np.float32)
    for y, x, channel in ((0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 2)):
        raw[y::2, x::2] = image[y:h:2, x:w:2, channel]
    raw += rng.normal(0, noise, raw.shape).astype(np.float32)
    # OpenCV names a Bayer pattern after its second row and column.
    return jpeg(cv2.cvtColor(to_bytes(raw), cv2.COLOR_BayerBG2RGB_EA), 90)


# The score of beaker 0.5 and 0.6 for a single detection ------------------------------------------------


def core_over_ring(gray, box):
    x, y, w, h = box
    crop = cv2.GaussianBlur(gray[y : y + h, x : x + w], (7, 7), 1)
    gx, gy = gradients(np.pad(crop, 1, mode="edge"), 1)
    energy = gx**2 + gy**2
    cx, cy = round(w * 0.2), round(h * 0.2)
    core = np.zeros_like(energy, bool)
    core[cy : h - cy, cx : w - cx] = True
    return energy[core].mean() / (energy[~core].mean() + 1e-6)


# Tests -----------------------------------------------------------------------------------------------

BACKGROUNDS = {
    "white": 300,
    "black": -50,
}  # outside the range of a photo, so they are clipped


@contextmanager
def every_block_counts():
    global BLACK, BLOWN_OUT
    before = BLACK, BLOWN_OUT
    BLACK, BLOWN_OUT = -1, 256
    try:
        yield
    finally:
        BLACK, BLOWN_OUT = before


def blurs(image, angle, k=1):
    yield "none", image
    for sigma in (1, 2, 4, 8):
        yield f"Gaussian {sigma} px", gauss(image, sigma * k)
    for radius in (2, 4):
        yield f"defocus {radius} px", defocus(image, radius * k)
    for length in (6, 12):
        yield f"motion {length} px", motion(image, length * k, angle)


def test_photo(job):
    seed, (path, head, bird) = job
    rng = np.random.default_rng(seed)
    angle = rng.uniform(0, np.pi)
    photo = cv2.imread(str(path)).astype(np.float32)
    rows = []

    for name, image in blurs(photo, angle):
        gray = grey(to_bytes(image)[..., ::-1])
        whole = pixels_of(head, 1, gray.shape)
        rows.append(("measures", name, "core/ring", -core_over_ring(gray, whole)))
        box = pixels_of(middle(head), 1, gray.shape)
        overall = survival(gray, None, *box, 1)[0]
        rows.append(("measures", name, "all directions", blur_score(overall)))
        rows.append(("measures", name, "sharpness.rs", measure(gray, box)[0]))

    # The same scene, photographed by a camera with 4 times as many pixels.
    x, y, w, h = pixels_of(bird, 1, photo.shape)
    x0, y0, x1, y1 = max(x - 30, 0), max(y - 30, 0), x + w + 30, y + h + 30
    scene = cv2.resize(
        photo[y0:y1, x0:x1], None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC
    )
    moved = [np.array(b) - (x0, y0, x0, y0) for b in (middle(head), bird)]
    for name, image in blurs(scene, angle, 4):
        if name in ("defocus 2 px", "defocus 4 px", "motion 6 px"):
            continue
        image = gauss(image, 0.7)
        for noise in (0, 4, 10):
            full = camera(image, noise, rng)
            for scale in (4, 2, 1):
                size = tuple(n * scale // 4 for n in full.shape[1::-1])
                seen = full
                if scale < 4:
                    seen = jpeg(
                        cv2.resize(full, size, interpolation=cv2.INTER_AREA), 90
                    )
                gray = grey(seen[..., ::-1])
                box = pixels_of(moved[0], scale, gray.shape)
                size = scale * float(np.sqrt(np.prod(np.subtract(head[2:], head[:2]))))
                said = measure(gray, box, head=size)[2]
                blur = measure(gray, box)[0]
                rows.append(("head", name, (scale, noise), (blur, said)))
                if scale == 4:
                    plain = blur_score(survival(gray, None, *box, 1)[1])
                    rows.append(("full size only", name, noise, plain))

    # The same bird in front of an overexposed sky or a black background, which don't show any noise.
    masks = path.parents[3] / "segmentations"
    mask = cv2.imread(str(masks / path.parent.name / f"{path.stem}.png"), 0)
    share = np.float32(mask)[y0:y1, x0:x1, None] / 255
    for name, level in BACKGROUNDS.items():
        scene = photo[y0:y1, x0:x1] * share + level * (1 - share)
        scene = cv2.resize(scene, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
        for sigma, noise in itertools.product((0, 2, 4, 8), (0, 10)):
            image = gauss(scene, float(np.hypot(4 * sigma, 0.7)))
            gray = grey(camera(image, noise, rng)[..., ::-1])
            for region, corners in zip(("head", "bird"), moved, strict=True):
                box = pixels_of(corners, 4, gray.shape)
                rows.append((name, sigma, (region, noise, True), measure(gray, box)[0]))
                with every_block_counts():
                    blur = measure(gray, box)[0]
                rows.append((name, sigma, (region, noise, False), blur))
    return rows


def auc(sharp, blurred):
    """Returns the probability that a blurred photo gets a higher blur score than a sharp one."""
    s, b = np.array(sharp)[:, None], np.array(blurred)[None]
    return ((b > s) + 0.5 * (b == s)).mean()


def table(head, rows):
    print("\n| " + " | ".join(head) + " |\n" + "|---" * len(head) + "|")
    for row in rows:
        print("| " + " | ".join(row) + " |")


def report(rows):
    found = defaultdict(list)
    for *key, value in rows:
        found[tuple(key)].append(value)
    names = list(dict.fromkeys(name for kind, name, _, _ in rows if kind == "measures"))
    seen_by_camera = [name for name in names if ("head", name, (4, 0)) in found]

    print("\nHeads at the size of CUB: AUC (median for sharpness.rs)")
    kinds = ("core/ring", "all directions", "sharpness.rs")

    def against_sharp(name, kind):
        return auc(found["measures", "none", kind], found["measures", name, kind])

    table(
        ("Blur", *kinds, "median"),
        [
            (name, *(f"{against_sharp(name, k):.2f}" for k in kinds))
            + (f"{np.median(found['measures', name, 'sharpness.rs']):.0f}",)
            for name in names
        ],
    )

    print(
        "\nHeads at 4 times the size of CUB: median blur by sensor noise (0..255 scale)"
    )
    noises = (0, 4, 10)
    table(
        (
            "Blur",
            *(f"full size only, {n}" for n in noises),
            *(f"sharpness.rs, {n}" for n in noises),
        ),
        [
            (
                name,
                *(f"{np.median(found['full size only', name, n]):.0f}" for n in noises),
            )
            + tuple(
                f"{np.median([b for b, _ in found['head', name, (4, n)]]):.0f}"
                for n in noises
            )
            for name in seen_by_camera
        ],
    )

    def shares(seen):
        return " / ".join(f"{100 * seen.count(v) / len(seen):.0f}" for v in WORDS)

    print("\nLabels of the heads, % sharp / neither / blurred, all noise levels")
    table(
        ("Blur at CUB size", "4x", "2x", "1x"),
        [
            (name,)
            + tuple(
                shares([v for n in noises for _, v in found["head", name, (scale, n)]])
                for scale in (4, 2, 1)
            )
            for name in seen_by_camera
        ],
    )

    print("\nBefore a plain background, at 4x: median blur by sensor noise, and in")
    print("brackets if black and blown-out blocks count too")
    columns = [(region, n) for region in ("head", "bird") for n in (0, 10)]
    table(
        (
            "Background",
            "Blur at CUB size",
            *(f"{region}, {n}" for region, n in columns),
        ),
        [
            (name, f"{sigma} px")
            + tuple(
                "{:.0f} ({:.0f})".format(
                    *(
                        np.median(found[name, sigma, (*c, rule)])
                        for rule in (True, False)
                    )
                )
                for c in columns
            )
            for name in BACKGROUNDS
            for sigma in (0, 2, 4, 8)
        ],
    )


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    p.add_argument(
        "cub",
        type=Path,
        nargs="?",
        help="directory with the extracted CUB_200_2011 dataset",
    )
    p.add_argument("--n", type=int, default=100, help="number of photos (default: 100)")
    p.add_argument(
        "--jobs", type=int, default=3, help="number of processes (default: 3)"
    )
    p.add_argument("--photo", type=Path)
    p.add_argument("--box", type=int, nargs=4)
    args = p.parse_args()
    cv2.setNumThreads(1)

    if args.photo:
        gray = grey(cv2.imread(str(args.photo))[..., ::-1])
        box = args.box or (0, 0, gray.shape[1], gray.shape[0])
        print("blur {:.2f}, resolved {:.1f}".format(*measure(gray, box)[:2]))
        return
    photos = list(head_boxes(args.cub))
    random.Random(0).shuffle(photos)
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = pool.map(test_photo, enumerate(photos[: args.n]))
        report([row for photo in rows for row in photo])


if __name__ == "__main__":
    main()
