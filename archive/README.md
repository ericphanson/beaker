# Archive

This directory contains code that beaker no longer needs. We keep it because the present models learned from the earlier ones and are compared with them. Nobody maintains it, and the checks skip it.

| Directory | Contents | Replaced by |
|---|---|---|
| [`detect_rfdetr/`](detect_rfdetr/) | The fork of RF-DETR that adds orientations, and the training of version 1 of the detector | |
| [`detector_v2/`](detector_v2/) | The training of version 2 of the detector, which beaker 0.7 used. It needs the fork, and shares a few files with version 3 | [`models/detector/training/`](../models/detector/training/) |
| [`paq2piq/`](paq2piq/) | The export of PaQ-2-PiQ, the quality model until beaker 0.7 | [`models/quality/training/`](../models/quality/training/) |
| [`export_birefnet.py`](export_birefnet.py) | The export of BiRefNet_lite, the cutout model before ours | [`models/cutout/training/`](../models/cutout/training/) |
| [`pose_model/`](pose_model/) | An experiment from August 2025 with VHR-BirdPose, which finds the keypoints of birds | |
