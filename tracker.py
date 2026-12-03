"""Lightweight IoU-based multi-face tracker with temporal identity smoothing."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np


def compute_iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    """Compute Intersection-over-Union between two (x1, y1, x2, y2) bounding boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area == 0:
        return 0.0

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0 else 0.0


@dataclass
class TrackedFace:
    """State for a single tracked face across video frames."""

    track_id: int
    bbox: tuple[int, int, int, int]
    lost_frames: int = 0
    frames_seen: int = 1
    history: deque[tuple[str, float]] = field(default_factory=lambda: deque(maxlen=10))
    label: str = "Unknown"
    confidence: float = 0.0
    consecutive_hits: int = 0

    def update_identity(self, name: str, score: float) -> None:
        """Record a recognition result and smooth identity via majority vote."""
        self.history.append((name, score))
        votes = Counter(n for n, _ in self.history)
        top_name, _ = votes.most_common(1)[0]

        matching_scores = [s for n, s in self.history if n == top_name]
        self.label = top_name
        self.confidence = float(np.mean(matching_scores)) if matching_scores else 0.0

        if name != "Unknown" and name == top_name:
            self.consecutive_hits += 1
        elif name == "Unknown":
            self.consecutive_hits = max(0, self.consecutive_hits - 1)
        else:
            self.consecutive_hits = 0


class FaceTracker:
    """Assigns persistent IDs to detected faces across frames using greedy IoU matching."""

    def __init__(self, iou_threshold: float = 0.30, max_lost: int = 20) -> None:
        self.iou_threshold = iou_threshold
        self.max_lost = max_lost
        self._next_id = 1
        self.tracks: dict[int, TrackedFace] = {}

    def update(self, bboxes: list[tuple[int, int, int, int]]) -> list[TrackedFace]:
        """Match current frame bounding boxes to existing tracks and return active tracks."""
        if not self.tracks:
            for bbox in bboxes:
                self._create_track(bbox)
            return list(self.tracks.values())

        track_ids = list(self.tracks.keys())
        matched_tracks: set[int] = set()
        matched_boxes: set[int] = set()

        # Build candidate pairs sorted by highest IoU
        pairs: list[tuple[float, int, int]] = []
        for tid in track_ids:
            t_bbox = self.tracks[tid].bbox
            for b_idx, bbox in enumerate(bboxes):
                iou = compute_iou(t_bbox, bbox)
                if iou >= self.iou_threshold:
                    pairs.append((iou, tid, b_idx))

        pairs.sort(reverse=True, key=lambda item: item[0])

        for _, tid, b_idx in pairs:
            if tid in matched_tracks or b_idx in matched_boxes:
                continue
            track = self.tracks[tid]
            track.bbox = bboxes[b_idx]
            track.lost_frames = 0
            track.frames_seen += 1
            matched_tracks.add(tid)
            matched_boxes.add(b_idx)

        # Age unmatched tracks and prune expired ones
        for tid in track_ids:
            if tid not in matched_tracks:
                self.tracks[tid].lost_frames += 1
                if self.tracks[tid].lost_frames > self.max_lost:
                    del self.tracks[tid]

        # Create new tracks for unmatched detections
        for b_idx, bbox in enumerate(bboxes):
            if b_idx not in matched_boxes:
                self._create_track(bbox)

        return [t for t in self.tracks.values() if t.lost_frames == 0]

    def _create_track(self, bbox: tuple[int, int, int, int]) -> TrackedFace:
        track = TrackedFace(track_id=self._next_id, bbox=bbox)
        self.tracks[self._next_id] = track
        self._next_id += 1
        return track
