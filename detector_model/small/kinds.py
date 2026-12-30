"""What the small detector finds. The kinds after CLASSES only teach it what is not a bird; the ONNX file leaves them out."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import CLASSES

KINDS = (*CLASSES, "person", "animal", "thing")
PERSON, ANIMAL, THING = range(len(CLASSES), len(KINDS))
# The classes of COCO, in D-FINE's order, whose weights each kind starts from.
COCO = {
    **dict.fromkeys(CLASSES, [14]),
    "person": [0],
    "animal": [*range(15, 24)],
    "thing": [*range(1, 14), *range(24, 80)],
}
