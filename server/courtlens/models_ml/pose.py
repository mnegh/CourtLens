"""Player pose estimation (ViTPose+ small via transformers, Apache-2.0,
COCO 17 kpts).

Replaced torchvision KeypointRCNN 2026-07-11: on the Roboflow tennis-pose
valid split ViTPose+ small scores PCK@0.2 = 0.975 at 45px box height with a
full-crop box prompt (KeypointRCNN: 0.901 with exact boxes, and it upscales
every crop to min-side 800 — ~5x slower, OOM-prone). Small far-player crops
are exactly where stroke classification was failing; see
scripts/eval_pose_small.py for the benchmark.

Keypoint scores are raw heatmap peaks, not calibrated probabilities; strong
peaks can exceed 1. Consumers threshold at MIN_KP_SCORE/MIN_SCORE = 0.3.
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

    def _preprocess(self, chunk: list[np.ndarray]) -> torch.Tensor:
        """cv2 replacement for the HF processor's per-crop affine.

        The processor warps each crop with an order-3 scipy spline — 3.2 ms
        per crop, 60% of the whole pose stage. Building the SAME warp matrix
        (get_warp_matrix, mmpose center/scale convention) and letting
        cv2.warpAffine do it bilinearly is ~50x faster and moves keypoints
        by <0.2 px (post-processing still maps outputs back through the
        identical center/scale, so coordinates stay consistent).
        """
        from transformers.models.vitpose.image_processing_vitpose import (
            box_to_center_and_scale, get_warp_matrix,
        )

        h_in, w_in = self.processor.size["height"], self.processor.size["width"]
        mean = np.array(self.processor.image_mean, dtype=np.float32)
        std = np.array(self.processor.image_std, dtype=np.float32)
        tensors = []
        for f in chunk:
            h, w = f.shape[:2]
            center, scale = box_to_center_and_scale(
                (0.0, 0.0, float(w), float(h)), w_in, h_in
            )
            m = get_warp_matrix(
                0.0, center * 2.0,
                np.array((w_in, h_in), dtype=np.float64) - 1.0,
                scale * 200.0,
            )
            warped = cv2.warpAffine(
                cv2.cvtColor(f, cv2.COLOR_BGR2RGB), m, (w_in, h_in),
                flags=cv2.INTER_LINEAR,
            )
            arr = (warped.astype(np.float32) / 255.0 - mean) / std
            tensors.append(np.rollaxis(arr, 2, 0))
        return torch.from_numpy(np.stack(tensors))

    @torch.no_grad()
    def estimate(self, frames_bgr: list[np.ndarray]) -> list[np.ndarray | None]:
        """Per crop: 17x3 (x, y, raw heatmap peak) in crop pixels, or None.

        Each crop is assumed to frame one player (detector box + margin); the
        whole crop is the box prompt — costs ~1 PCK point vs an exact box.
        """
        results: list[np.ndarray | None] = []
        for i in range(0, len(frames_bgr), self.BATCH):
            chunk = frames_bgr[i:i + self.BATCH]
            boxes = [[[0.0, 0.0, f.shape[1], f.shape[0]]] for f in chunk]
            pixel_values = self._preprocess(chunk).to(self.device)
            out = self.model(
                pixel_values=pixel_values,
                # ViTPose+ is a mixture-of-experts model; 0 = the COCO expert
                dataset_index=torch.zeros(
                    len(chunk), dtype=torch.long, device=self.device
                ),
            )
            for r in self.processor.post_process_pose_estimation(out, boxes=boxes):
                kp = r[0]["keypoints"].cpu().numpy().astype(np.float64)
                sc = r[0]["scores"].cpu().numpy().astype(np.float64)
                results.append(np.column_stack([kp, sc]))
        return results
