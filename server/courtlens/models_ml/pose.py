"""Player pose estimation (ViTPose+ small via transformers, Apache-2.0,
COCO 17 kpts).

Replaced torchvision KeypointRCNN 2026-07-11: on the Roboflow tennis-pose
valid split ViTPose+ small scores PCK@0.2 = 0.975 at 45px box height with a
full-crop box prompt (KeypointRCNN: 0.901 with exact boxes, and it upscales
every crop to min-side 800 — ~5x slower, OOM-prone). Small far-player crops
are exactly where stroke classification was failing; see
scripts/eval_pose_small.py for the benchmark.

Keypoint scores are calibrated 0-1 (KeypointRCNN emitted unbounded logits) —
consumers threshold at MIN_KP_SCORE/MIN_SCORE = 0.3.
"""

import cv2
import numpy as np
import torch

MODEL_ID = "usyd-community/vitpose-plus-small"

COCO_KEYPOINTS = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]


class PoseEstimator:
    BATCH = 32  # 256x192 inputs — tiny next to KeypointRCNN's min-side 800

    def __init__(self, device: str | None = None):
        from transformers import AutoProcessor, VitPoseForPoseEstimation

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # Cache-first: once the model is downloaded, never ping the HF Hub
        # again (no anonymous etag checks, works fully offline). Only a
        # cache miss — first run on a machine — goes to the network.
        try:
            self.processor = AutoProcessor.from_pretrained(
                MODEL_ID, local_files_only=True
            )
            model = VitPoseForPoseEstimation.from_pretrained(
                MODEL_ID, local_files_only=True
            )
        except OSError:
            self.processor = AutoProcessor.from_pretrained(MODEL_ID)
            model = VitPoseForPoseEstimation.from_pretrained(MODEL_ID)
        self.model = model.eval().to(self.device)

    @torch.no_grad()
    def estimate(self, frames_bgr: list[np.ndarray]) -> list[np.ndarray | None]:
        """Per crop: 17x3 (x, y, score in [0, 1]) in crop pixels, or None.

        Each crop is assumed to frame one player (detector box + margin); the
        whole crop is the box prompt — costs ~1 PCK point vs an exact box.
        """
        results: list[np.ndarray | None] = []
        for i in range(0, len(frames_bgr), self.BATCH):
            chunk = frames_bgr[i:i + self.BATCH]
            images = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in chunk]
            boxes = [[[0.0, 0.0, f.shape[1], f.shape[0]]] for f in chunk]
            inputs = self.processor(
                images, boxes=boxes, return_tensors="pt"
            ).to(self.device)
            # ViTPose+ is a mixture-of-experts model; index 0 = the COCO expert
            inputs["dataset_index"] = torch.zeros(
                len(images), dtype=torch.long, device=self.device
            )
            out = self.model(**inputs)
            for r in self.processor.post_process_pose_estimation(out, boxes=boxes):
                kp = r[0]["keypoints"].cpu().numpy().astype(np.float64)
                sc = r[0]["scores"].cpu().numpy().astype(np.float64)
                results.append(np.column_stack([kp, sc]))
        return results
