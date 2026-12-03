"""Enroll students from data/enrolled/<student_name>/*.jpg into ArcFace embeddings."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import cv2
import numpy as np

import config
from face_engine import DetectorType, FaceEngine


def enroll_students(
    enrolled_dir: Path = config.ENROLLED_DIR,
    output_path: Path = config.EMBEDDINGS_PATH,
    detector: DetectorType = config.DEFAULT_DETECTOR,
    engine: FaceEngine | None = None,
) -> dict[str, dict]:
    """Scan student folders, extract ArcFace embeddings, and save to pickle.

    Returns a summary dict per student: {"total_images": int, "enrolled_faces": int}.
    """
    config.ensure_directories()

    if not enrolled_dir.exists():
        raise FileNotFoundError(f"Enrolled directory not found: {enrolled_dir}")

    student_dirs = sorted([d for d in enrolled_dir.iterdir() if d.is_dir()])
    if not student_dirs:
        raise ValueError(
            f"No student folders found in {enrolled_dir}. "
            "Create one folder per student (e.g., data/enrolled/Rahul/) with 5 photos inside."
        )

    owns_engine = engine is None
    if engine is None:
        engine = FaceEngine(detector=detector)
    database: dict[str, list[np.ndarray]] = {}
    summary: dict[str, dict] = {}

    try:
        for student_dir in student_dirs:
            student_name = student_dir.name
            image_paths = sorted(
                p
                for p in student_dir.iterdir()
                if p.is_file() and p.suffix.lower() in config.IMAGE_EXTENSIONS
            )

            embeddings: list[np.ndarray] = []
            for img_path in image_paths:
                img = cv2.imread(str(img_path))
                if img is None:
                    continue

                faces = engine.detect_and_embed(img)
                if not faces:
                    continue

                # Pick the largest face in the enrollment photo
                largest = max(
                    faces,
                    key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
                )
                if largest.embedding is not None:
                    embeddings.append(largest.embedding)

            if embeddings:
                database[student_name] = embeddings

            summary[student_name] = {
                "total_images": len(image_paths),
                "enrolled_faces": len(embeddings),
            }
    finally:
        if owns_engine:
            engine.close()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        pickle.dump(database, f)

    return summary


def load_database(embeddings_path: Path = config.EMBEDDINGS_PATH) -> dict[str, list[np.ndarray]]:
    """Load saved student embeddings from disk."""
    if not embeddings_path.exists():
        raise FileNotFoundError(
            f"Embeddings database not found at {embeddings_path}. Run enroll.py first."
        )
    with open(embeddings_path, "rb") as f:
        return pickle.load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Enroll student photos into ArcFace database.")
    parser.add_argument(
        "--enrolled-dir",
        type=Path,
        default=config.ENROLLED_DIR,
        help="Directory containing one subfolder per student.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=config.EMBEDDINGS_PATH,
        help="Path to save embeddings pickle.",
    )
    parser.add_argument(
        "--detector",
        choices=["insightface", "mediapipe"],
        default=config.DEFAULT_DETECTOR,
        help="Face detector backend to use during enrollment.",
    )
    args = parser.parse_args()

    print(f"Enrolling students from: {args.enrolled_dir} (detector={args.detector})")
    summary = enroll_students(args.enrolled_dir, args.output, args.detector)

    print("\nEnrollment Summary:")
    print("-" * 45)
    for name, stats in summary.items():
        print(f"  {name:<20} {stats['enrolled_faces']}/{stats['total_images']} photos enrolled")
    print("-" * 45)
    print(f"Saved database to: {args.output}")


if __name__ == "__main__":
    main()
