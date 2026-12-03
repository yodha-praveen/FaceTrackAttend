"""Face detection, alignment, and ArcFace embedding engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Literal

import cv2
import numpy as np

DetectorType = Literal["insightface", "mediapipe"]


@dataclass
class DetectedFace:
    """Represents a detected face with bounding box, confidence, landmarks, and ArcFace embedding."""

    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    det_score: float
    embedding: np.ndarray | None = None  # L2-normalized 512-D ArcFace vector
    kps: np.ndarray | None = None  # Optional 5-point facial landmarks for alignment


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """Return L2-normalized vector."""
    norm = np.linalg.norm(vec)
    if norm == 0:
        return vec
    return vec / norm


def _align_face_by_eyes(
    frame_bgr: np.ndarray,
    bbox: tuple[int, int, int, int],
    right_eye: tuple[float, float] | None,
    left_eye: tuple[float, float] | None,
    output_size: tuple[int, int] = (112, 112),
) -> np.ndarray:
    """Align and crop a face region to ArcFace 112x112 eye coordinates."""
    if right_eye is not None and left_eye is not None:
        # Standard ArcFace 112x112 reference eye coordinates
        ref_right_eye = np.array([38.2946, 51.6963], dtype=np.float32)
        ref_left_eye = np.array([73.5318, 51.5014], dtype=np.float32)

        src_pts = np.array([right_eye, left_eye], dtype=np.float32)
        dst_pts = np.array([ref_right_eye, ref_left_eye], dtype=np.float32)

        if output_size != (112, 112):
            dst_pts[:, 0] *= output_size[0] / 112.0
            dst_pts[:, 1] *= output_size[1] / 112.0

        mat, _ = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.LMEDS)
        if mat is not None:
            return cv2.warpAffine(
                frame_bgr,
                mat,
                output_size,
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )

    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    cx1, cy1 = max(0, x1), max(0, y1)
    cx2, cy2 = min(w, x2), min(h, y2)
    crop = frame_bgr[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return np.zeros((output_size[1], output_size[0], 3), dtype=np.uint8)
    return cv2.resize(crop, output_size, interpolation=cv2.INTER_LINEAR)


class FaceEngine:
    """Unified wrapper supporting InsightFace (SCRFD + ArcFace) and MediaPipe + ArcFace."""

    def __init__(
        self,
        detector: DetectorType = "insightface",
        model_name: str = "buffalo_l",
        det_size: tuple[int, int] = (640, 640),
        min_det_confidence: float = 0.5,
    ) -> None:
        self.detector_type = detector
        self.min_det_confidence = min_det_confidence

        from insightface.app import FaceAnalysis

        self.app = FaceAnalysis(
            name=model_name,
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        self.app.prepare(ctx_id=0, det_size=det_size, det_thresh=min_det_confidence)
        self.rec_model = self.app.models.get("recognition")

        self.mp_detector = None
        if detector == "mediapipe":
            import mediapipe as mp

            # model_selection=1 supports full-range detection (up to ~5m for classrooms)
            self.mp_detector = mp.solutions.face_detection.FaceDetection(
                model_selection=1,
                min_detection_confidence=min_det_confidence,
            )

    def detect_boxes(self, frame_bgr: np.ndarray) -> list[DetectedFace]:
        """Detect face bounding boxes without computing embeddings (fast path for tracking)."""
        if self.detector_type == "insightface":
            bboxes, kpss = self.app.det_model.detect(frame_bgr, max_num=0, metric="default")
            results: list[DetectedFace] = []
            if bboxes is None or len(bboxes) == 0:
                return results
            for idx in range(bboxes.shape[0]):
                x1, y1, x2, y2, score = bboxes[idx]
                kps = kpss[idx] if kpss is not None else None
                results.append(
                    DetectedFace(
                        bbox=(int(x1), int(y1), int(x2), int(y2)),
                        det_score=float(score),
                        kps=kps,
                    )
                )
            return results

        return self._detect_mediapipe_only(frame_bgr)

    def detect_and_embed(self, frame_bgr: np.ndarray) -> list[DetectedFace]:
        """Detect all faces in a BGR frame and compute L2-normalized ArcFace embeddings."""
        if self.detector_type == "insightface":
            faces = self.app.get(frame_bgr)
            results: list[DetectedFace] = []
            for face in faces:
                x1, y1, x2, y2 = [int(v) for v in face.bbox]
                emb = l2_normalize(np.asarray(face.normed_embedding, dtype=np.float32))
                results.append(
                    DetectedFace(
                        bbox=(x1, y1, x2, y2),
                        det_score=float(face.det_score),
                        embedding=emb,
                    )
                )
            return results

        # MediaPipe detection + eye alignment + ArcFace recognition
        detections = self._detect_mediapipe_only(frame_bgr, return_eyes=True)
        results = []
        for det, eyes in detections:
            aligned = _align_face_by_eyes(frame_bgr, det.bbox, eyes[0], eyes[1])
            emb = self._embed_aligned_crop(aligned)
            results.append(
                DetectedFace(
                    bbox=det.bbox,
                    det_score=det.det_score,
                    embedding=emb,
                )
            )
        return results

    def embed_face(self, frame_bgr: np.ndarray, face: DetectedFace) -> np.ndarray | None:
        """Compute ArcFace embedding for a detected face using landmarks when available."""
        if face.kps is not None:
            from insightface.utils import face_align

            aligned = face_align.norm_crop(frame_bgr, landmark=face.kps)
            return self._embed_aligned_crop(aligned)
        return self.embed_crop(frame_bgr, face.bbox)

    def embed_crop(self, frame_bgr: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray | None:
        """Compute ArcFace embedding for a single face bounding box."""
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = bbox
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            return None

        crop = cv2.resize(frame_bgr[y1:y2, x1:x2], (112, 112), interpolation=cv2.INTER_LINEAR)
        return self._embed_aligned_crop(crop)

    def _embed_aligned_crop(self, aligned_bgr_112: np.ndarray) -> np.ndarray | None:
        if self.rec_model is None:
            return None
        feat = self.rec_model.get_feat(aligned_bgr_112)
        return l2_normalize(np.asarray(feat[0], dtype=np.float32))

    def _detect_mediapipe_only(
        self, frame_bgr: np.ndarray, return_eyes: bool = False
    ) -> list:
        assert self.mp_detector is not None
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        output = self.mp_detector.process(rgb)

        results = []
        if not output.detections:
            return results

        for det in output.detections:
            rbox = det.location_data.relative_bounding_box
            x1 = max(0, int(rbox.xmin * w))
            y1 = max(0, int(rbox.ymin * h))
            x2 = min(w, int((rbox.xmin + rbox.width) * w))
            y2 = min(h, int((rbox.ymin + rbox.height) * h))
            if x2 <= x1 or y2 <= y1:
                continue

            score = float(det.score[0]) if det.score else 0.0
            face = DetectedFace(bbox=(x1, y1, x2, y2), det_score=score)

            if return_eyes:
                kps = det.location_data.relative_keypoints
                right_eye = (kps[0].x * w, kps[0].y * h) if len(kps) > 0 else None
                left_eye = (kps[1].x * w, kps[1].y * h) if len(kps) > 1 else None
                results.append((face, (right_eye, left_eye)))
            else:
                results.append(face)

        return results

    def close(self) -> None:
        """Release detector resources."""
        if self.mp_detector is not None:
            self.mp_detector.close()
