"""Person detection for player analytics (RF-DETR, Apache-2.0).

RF-DETR medium at 1152px inference resolution: the resolution is what
matters — at the default input size a vertical 1080x1920 frame squashes the
far-court player to ~10px and no detector finds them. Measured on the
vertical tennis clip: FasterRCNN-MobileNetV3 0/3 far-player frames, RF-DETR
@1152 2/3 (the miss is mid-air against the tree line), ~60ms/frame on the
3080 Ti. COCO class 1 = person. Feet = bottom-center of the box.

Weights auto-download to ~/.roboflow/models/ on first use. The compiled
model is fixed to batch size 1, so frames are processed sequentially.
Edge path (P6): rfdetr has ONNX export; or swap to YOLOX-nano per plan.
"""

import logging

import numpy as np

logging.getLogger("rf-detr").setLevel(logging.ERROR)

RESOLUTION = 1152  # must be divisible by 32; drives small-player recall
SCORE_THRESHOLD = 0.4  # far players sit near 0.5; court gating culls junk
PERSON_CLASS = 1


class PersonDetector:
    def __init__(self, device: str | None = None):
        from rfdetr import RFDETRMedium

        self.model = RFDETRMedium(resolution=RESOLUTION)
        self.model.optimize_for_inference()

    def detect(self, frames_bgr: list[np.ndarray]) -> list[list[dict]]:
        """Batch of BGR frames -> per-frame [{box: [x1,y1,x2,y2], conf,
        feet: [u, v]}] for persons."""
        results = []
        for f in frames_bgr:
            det = self.model.predict(np.ascontiguousarray(f[:, :, ::-1]),
                                     threshold=SCORE_THRESHOLD)
            persons = []
            for box, cls, score in zip(det.xyxy, det.class_id,
                                       det.confidence):
                if cls == PERSON_CLASS:
                    x1, y1, x2, y2 = (float(v) for v in box)
                    persons.append(
                        {
                            "box": [round(x1, 1), round(y1, 1),
                                    round(x2, 1), round(y2, 1)],
                            "conf": round(float(score), 3),
                            "feet": [round((x1 + x2) / 2, 1), round(y2, 1)],
                        }
                    )
            results.append(persons)
        return results
