"""Player pose estimation (torchvision KeypointRCNN, BSD-3, COCO 17 kpts)."""

import numpy as np
import torch

COCO_KEYPOINTS = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]


class PoseEstimator:
    def __init__(self, device: str | None = None):
        from torchvision.models.detection import (
            KeypointRCNN_ResNet50_FPN_Weights,
            keypointrcnn_resnet50_fpn,
        )

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        weights = KeypointRCNN_ResNet50_FPN_Weights.DEFAULT
        self.model = keypointrcnn_resnet50_fpn(weights=weights)
        self.model.eval().to(self.device)

    CHUNK = 4  # the transform upscales each crop to min-side 800; larger
    # batches of player crops OOM a 12GB GPU

    @torch.no_grad()
    def estimate(self, frames_bgr: list[np.ndarray]) -> list[np.ndarray | None]:
        """Per frame: 17x3 (x, y, score) of the highest-scoring person, or None."""
        results = []
        for i in range(0, len(frames_bgr), self.CHUNK):
            batch = [
                torch.from_numpy(f[:, :, ::-1].copy()).permute(2, 0, 1).float().div(255).to(self.device)
                for f in frames_bgr[i:i + self.CHUNK]
            ]
            outs = self.model(batch)
            for out in outs:
                if len(out["scores"]) == 0 or float(out["scores"][0]) < 0.5:
                    results.append(None)
                    continue
                kps = out["keypoints"][0].cpu().numpy()  # 17 x 3 (x, y, vis)
                scores = out["keypoints_scores"][0].cpu().numpy()
                kps[:, 2] = scores
                results.append(kps)
        return results
