"""Run face detection, multi-face tracking, and ArcFace attendance on classroom video."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pandas as pd

import config
from enroll import load_database
from face_engine import DetectorType, FaceEngine
from tracker import FaceTracker, TrackedFace


def _format_timestamp(seconds: float) -> str:
    mins, secs = divmod(int(seconds), 60)
    hours, mins = divmod(mins, 60)
    if hours > 0:
        return f"{hours:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def match_embedding(
    query_emb: np.ndarray,
    database: dict[str, list[np.ndarray]],
    threshold: float,
) -> tuple[str, float]:
    """Find the closest enrolled student by cosine similarity (dot product of L2 vectors)."""
    best_name = "Unknown"
    best_score = -1.0

    for name, emb_list in database.items():
        for ref_emb in emb_list:
            score = float(np.dot(query_emb, ref_emb))
            if score > best_score:
                best_score = score
                best_name = name

    if best_score < threshold:
        return "Unknown", best_score
    return best_name, best_score


def _draw_annotations(
    frame: np.ndarray,
    tracks: list[TrackedFace],
    present_students: set[str],
) -> np.ndarray:
    """Draw bounding boxes, track IDs, student names, and live present count."""
    annotated = frame.copy()

    for track in tracks:
        x1, y1, x2, y2 = track.bbox
        is_known = track.label != "Unknown"
        color = (40, 200, 80) if is_known else (50, 70, 230)

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        tag = f"#{track.track_id} {track.label}"
        if is_known:
            tag += f" ({track.confidence:.2f})"

        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        y_text_top = max(0, y1 - th - 10)
        cv2.rectangle(annotated, (x1, y_text_top), (x1 + tw + 8, y1), color, -1)
        cv2.putText(
            annotated,
            tag,
            (x1 + 4, max(th + 2, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    banner = f"Present: {len(present_students)} | Active Faces: {len(tracks)}"
    cv2.rectangle(annotated, (10, 10), (360, 44), (20, 20, 20), -1)
    cv2.putText(
        annotated,
        banner,
        (20, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return annotated


def _create_video_writer(
    output_path: Path, fps: float, width: int, height: int
) -> cv2.VideoWriter:
    """Open a VideoWriter, preferring browser-friendly H.264 codecs before mp4v."""
    for codec in ("avc1", "H264", "mp4v"):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        if writer.isOpened():
            return writer
        writer.release()
    raise RuntimeError(f"Could not initialize VideoWriter for {output_path}")


def process_video(
    video_path: Path = config.DEFAULT_VIDEO_PATH,
    embeddings_path: Path = config.EMBEDDINGS_PATH,
    output_video_path: Path = config.DEFAULT_OUTPUT_VIDEO,
    output_csv_path: Path = config.DEFAULT_ATTENDANCE_CSV,
    detector: DetectorType = config.DEFAULT_DETECTOR,
    threshold: float = config.SIMILARITY_THRESHOLD,
    frame_stride: int = config.PROCESS_EVERY_N_FRAMES,
    recognition_interval: int = config.RECOGNITION_INTERVAL,
    min_hits: int = config.MIN_CONSECUTIVE_HITS,
    show_window: bool = False,
    progress_callback: Callable[[int, int], None] | None = None,
    engine: FaceEngine | None = None,
) -> pd.DataFrame:
    """Process a classroom video, generate annotated output video, and return attendance DataFrame."""
    config.ensure_directories()
    database = load_database(embeddings_path)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    output_video_path.parent.mkdir(parents=True, exist_ok=True)
    writer = _create_video_writer(output_video_path, fps, width, height)

    owns_engine = engine is None
    if engine is None:
        engine = FaceEngine(detector=detector)
    tracker = FaceTracker(
        iou_threshold=config.IOU_MATCH_THRESHOLD,
        max_lost=config.MAX_TRACK_LOST_FRAMES,
    )

    attendance_records: dict[str, dict] = {
        name: {
            "Student": name,
            "Status": "Absent",
            "First_Seen": "-",
            "Last_Seen": "-",
            "Confidence": 0.0,
            "Matched_Frames": 0,
        }
        for name in sorted(database.keys())
    }
    present_students: set[str] = set()

    frame_idx = 0
    processed_steps = 0
    active_tracks: list[TrackedFace] = []
    stride = max(1, frame_stride)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1
            timestamp_str = _format_timestamp(frame_idx / fps)

            if frame_idx == 1 or frame_idx % stride == 0:
                processed_steps += 1
                detections = engine.detect_boxes(frame)
                det_by_bbox = {d.bbox: d for d in detections}
                active_tracks = tracker.update([d.bbox for d in detections])

                for track in active_tracks:
                    should_recognize = (
                        track.label == "Unknown"
                        or track.consecutive_hits < min_hits
                        or processed_steps % recognition_interval == 0
                    )
                    if not should_recognize:
                        continue

                    det = det_by_bbox.get(track.bbox)
                    emb = (
                        engine.embed_face(frame, det)
                        if det is not None
                        else engine.embed_crop(frame, track.bbox)
                    )
                    if emb is None:
                        continue

                    name, score = match_embedding(emb, database, threshold)
                    track.update_identity(name, score)

                    if (
                        track.label != "Unknown"
                        and track.consecutive_hits >= min_hits
                        and track.label in attendance_records
                    ):
                        rec = attendance_records[track.label]
                        if rec["Status"] == "Absent":
                            rec["Status"] = "Present"
                            rec["First_Seen"] = timestamp_str
                        rec["Last_Seen"] = timestamp_str
                        rec["Confidence"] = round(max(rec["Confidence"], track.confidence), 3)
                        rec["Matched_Frames"] += 1
                        present_students.add(track.label)

            annotated = _draw_annotations(frame, active_tracks, present_students)
            writer.write(annotated)

            if show_window:
                try:
                    cv2.imshow("FaceTrackAttend", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                except cv2.error as exc:
                    raise RuntimeError(
                        "OpenCV GUI is not available (opencv-python-headless is installed). "
                        "Install 'opencv-python' or omit --show."
                    ) from exc

            if progress_callback is not None and total_frames > 0:
                progress_callback(frame_idx, total_frames)
    finally:
        cap.release()
        writer.release()
        if owns_engine:
            engine.close()
        if show_window:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass

    df = pd.DataFrame(list(attendance_records.values()))
    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv_path, index=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FaceTrackAttend on a classroom video.")
    parser.add_argument("--video", type=Path, default=config.DEFAULT_VIDEO_PATH)
    parser.add_argument("--embeddings", type=Path, default=config.EMBEDDINGS_PATH)
    parser.add_argument("--output-video", type=Path, default=config.DEFAULT_OUTPUT_VIDEO)
    parser.add_argument("--output-csv", type=Path, default=config.DEFAULT_ATTENDANCE_CSV)
    parser.add_argument(
        "--detector",
        choices=["insightface", "mediapipe"],
        default=config.DEFAULT_DETECTOR,
    )
    parser.add_argument("--threshold", type=float, default=config.SIMILARITY_THRESHOLD)
    parser.add_argument(
        "--stride",
        type=int,
        default=config.PROCESS_EVERY_N_FRAMES,
        help="Process every Nth frame (higher = faster).",
    )
    parser.add_argument("--show", action="store_true", help="Display live OpenCV window.")
    args = parser.parse_args()

    print(
        f"Processing video: {args.video} "
        f"(detector={args.detector}, threshold={args.threshold}, stride={args.stride})"
    )
    df = process_video(
        video_path=args.video,
        embeddings_path=args.embeddings,
        output_video_path=args.output_video,
        output_csv_path=args.output_csv,
        detector=args.detector,
        threshold=args.threshold,
        frame_stride=args.stride,
        show_window=args.show,
    )

    print("\nAttendance Report:")
    print(df.to_string(index=False))
    print(f"\nSaved CSV to: {args.output_csv}")
    print(f"Saved annotated video to: {args.output_video}")


if __name__ == "__main__":
    main()
