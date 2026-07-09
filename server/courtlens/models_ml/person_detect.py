"""Person detection for player analytics (torchvision FasterRCNN, BSD-3).

FasterRCNN-MobileNetV3-FPN: COCO-pretrained, handles the small far-court
players that SSDLite320 misses entirely (it downscales to 320px). Class 1 =
person. Feet position = bottom-center of the box, which is what maps
meaningfully to court coordinates.
"""

import numpy as np
import torch

SCORE_THRESHOLD = 0.5
PERSON_CLASS = 1


class PersonDetector:
    def __init__(self, device: str | None = None):
        from torchvision.models.detection import (
            FasterRCNN_MobileNet_V3_Large_FPN_Weights,
            fasterrcnn_mobilenet_v3_large_fpn,
        )

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        weights = FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
        self.model = fasterrcnn_mobilenet_v3_large_fpn(weights=weights)
        self.model.eval().to(self.device)

    @torch.no_grad()
    def detect(self, frames_bgr: list[np.ndarray]) -> list[list[dict]]:
        """Batch of BGR frames -> per-frame [{box: [x1,y1,x2,y2], conf,
        feet: [u, v]}] for persons."""
        batch = [
            torch.from_numpy(f[:, :, ::-1].copy()).permute(2, 0, 1).float().div(255)
            for f in frames_bgr
        ]
        batch = [t.to(self.device) for t in batch]
        outputs = self.model(batch)
        results = []
        for out in outputs:
            persons = []
            for box, label, score in zip(
                out["boxes"].cpu().numpy(),
                out["labels"].cpu().numpy(),
                out["scores"].cpu().numpy(),
            ):
                if label == PERSON_CLASS and score >= SCORE_THRESHOLD:
                    x1, y1, x2, y2 = box.tolist()
                    persons.append(
                        {
                            "box": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                            "conf": round(float(score), 3),
                            "feet": [round((x1 + x2) / 2, 1), round(y2, 1)],
                        }
                    )
            results.append(persons)
        return results
