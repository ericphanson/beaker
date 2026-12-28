"""The view of a bird that the model gets, and how masks return to the photo. Mirrors beaker/src/cutout.rs."""

import numpy as np
from PIL import Image

MARGIN = 0.25  # of the longer side of the box
AT_EDGE = 0.01


def whole(box, width: int, height: int) -> tuple[int, int, int, int] | None:
    """The pixels that a box covers, as x0, y0, x1, y1."""
    x0, y0 = (max(int(np.floor(v)), 0) for v in box[:2])
    x1, y1 = min(int(np.ceil(box[2])), width), min(int(np.ceil(box[3])), height)
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


def view_of(region, width: int, height: int, margin: float = MARGIN):
    room = max(region[2] - region[0], region[3] - region[1]) * margin
    x0, y0, x1, y1 = region
    return whole((x0 - room, y0 - room, x1 + room, y1 + room), width, height)


def inside(box, view) -> np.ndarray:
    """The box in units of the view."""
    x0, y0, x1, y1 = view
    size = np.array([x1 - x0, y1 - y0] * 2, np.float32)
    return (np.asarray(box, np.float32) - np.array([x0, y0] * 2, np.float32)) / size


def seen(photo: Image.Image, view, size: int) -> np.ndarray:
    """The view, squeezed into a square."""
    return np.asarray(
        photo.resize((size, size), Image.Resampling.BILINEAR, box=view), np.uint8
    )


def allowed(region, width: int, height: int, spare: float = 0.0):
    """Where the bird may be: in its box, extended by `spare` of its longer side, and up to the edge of
    the photo where the box almost reaches it."""
    longer = max(region[2] - region[0], region[3] - region[1])
    room, more = int(AT_EDGE * longer), spare * longer
    x0, y0, x1, y1 = region
    return (
        0 if x0 <= room else x0 - more,
        0 if y0 <= room else y0 - more,
        width if x1 + room >= width else x1 + more,
        height if y1 + room >= height else y1 + more,
    )


def join(mask: np.ndarray, view, opacity: np.ndarray, area=None):
    """Clears what lies outside `area`, enlarges the opacity to the view, and merges it by maximum."""
    x0, y0, x1, y1 = view
    if area is not None:
        rows, columns = opacity.shape
        x = x0 + (np.arange(columns) + 0.5) / columns * (x1 - x0)
        y = y0 + (np.arange(rows) + 0.5) / rows * (y1 - y0)
        opacity = opacity * ((x >= area[0]) & (x <= area[2]))
        opacity *= ((y >= area[1]) & (y <= area[3]))[:, None]
    picture = Image.fromarray(opacity.astype(np.float32), mode="F")
    large = np.asarray(picture.resize((x1 - x0, y1 - y0), Image.Resampling.BICUBIC))
    alpha = np.round(large.clip(0, 1) * 255).astype(np.uint8)
    np.maximum(mask[y0:y1, x0:x1], alpha, out=mask[y0:y1, x0:x1])
