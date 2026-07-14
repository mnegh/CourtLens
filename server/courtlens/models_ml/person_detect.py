"""Person detection for player analytics (RF-DETR, Apache-2.0).

RF-DETR medium at 1152px inference resolution: the resolution is what
matters — at the default input size a vertical 1080x1920 frame squashes the
far-court player to ~10px and no detector finds them. Measured on the
vertical tennis clip: FasterRCNN-MobileNetV3 0/3 far-player frames, RF-DETR
@1152 2/3 (the miss is mid-air against the tree line), ~60ms/frame on the
3080 Ti. COCO class 1 = person. Feet = bottom-center of the box.

Weights auto-download to ~/.roboflow/models/ on first use. Compiled at
BATCH x fp16: 25 ms/frame on the 3080 Ti vs 77 ms for the original
sequential fp32 path, with 99.8% identical detections (624/625 boxes,
478/479 small far-player boxes, on the multi-court + vertical-tennis
bench — see PROGRESS 2026-07-15). RFDETRSmall/Nano at the same
resolution are barely faster (input-bound) and drop 3%/11% of far
players, so medium stays.
Edge path (P6): rfdetr has ONNX export; or swap to YOLOX-nano per plan.
"""

import logging

import numpy as np

logging.getLogger("rf-detr").setLevel(logging.ERROR)

RESOLUTION = 1152  # must be divisible by 32; drives small-player recall
SCORE_THRESHOLD = 0.4  # far players sit near 0.5; court gating culls junk
PERSON_CLASS = 1
BATCH = 8  # compiled batch size; detect() pads the tail chunk


class PersonDetector:
    def __init__(self, device: str | None = None):
        import torch
        from rfdetr import RFDETRMedium

        self.model = RFDETRMedium(resolution=RESOLUTION)
        self.model.optimize_for_inference(
            batch_size=BATCH, dtype=torch.float16
        )

    def detect(self, frames_bgr: list[np.ndarray]) -> list[list[dict]]:
        """Batch of BGR frames -> per-frame [{box: [x1,y1,x2,y2], conf,
        feet: [u, v]}] for persons. Any input length; the compiled batch
        is fixed, so the tail chunk is padded with its last frame."""
        results = []
        for i in range(0, len(frames_bgr), BATCH):
            chunk = [
                np.ascontiguousarray(f[:, :, ::-1])
                for f in frames_bgr[i:i + BATCH]
            ]
            pad = BATCH - len(chunk)
            dets = self.model.predict(
                chunk + [chunk[-1]] * pad, threshold=SCORE_THRESHOLD
            )
            for det in dets[: len(dets) - pad or None]:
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
                                "feet": [round((x1 + x2) / 2, 1),
                                         round(y2, 1)],
                            }
                        )
                results.append(persons)
        return results
