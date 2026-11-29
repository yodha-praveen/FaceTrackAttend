"""Central configuration for FaceTrackAttend."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
ENROLLED_DIR = DATA_DIR / "enrolled"
VIDEOS_DIR = DATA_DIR / "videos"
DATABASE_DIR = BASE_DIR / "database"
OUTPUT_DIR = BASE_DIR / "output"

EMBEDDINGS_PATH = DATABASE_DIR / "embeddings.pkl"
DEFAULT_VIDEO_PATH = VIDEOS_DIR / "classroom.mp4"
DEFAULT_OUTPUT_VIDEO = OUTPUT_DIR / "annotated_video.mp4"
DEFAULT_ATTENDANCE_CSV = OUTPUT_DIR / "attendance.csv"

# Recognition & detection settings
DEFAULT_DETECTOR = "insightface"  # "insightface" (best for classroom) or "mediapipe"
INSIGHTFACE_MODEL = "buffalo_l"
SIMILARITY_THRESHOLD = 0.42  # Cosine similarity threshold for ArcFace (0.35 - 0.55)

# Tracking & attendance settings
PROCESS_EVERY_N_FRAMES = 3  # Run detection every Nth frame (3x faster on CPU)
RECOGNITION_INTERVAL = 5  # Run ArcFace every N frames per tracked face
MIN_CONSECUTIVE_HITS = 3  # Stable matches needed before marking Present
MAX_TRACK_LOST_FRAMES = 20
IOU_MATCH_THRESHOLD = 0.30

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def ensure_directories() -> None:
    """Create required project directories if they do not exist."""
    for directory in (ENROLLED_DIR, VIDEOS_DIR, DATABASE_DIR, OUTPUT_DIR):
        directory.mkdir(parents=True, exist_ok=True)
