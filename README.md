# FaceTrackAttend

Automated classroom attendance using **MediaPipe / InsightFace (SCRFD) + ArcFace + Multi-Face IoU Tracking**.

### Team Members
1. **B. Praveen Kumar** — `U23NA0013`
2. **B. Yodha Praveen** — `U23NA0010`
3. **B. Eshwar** — `U23NA0011`
4. **S. Anish** — `U23NA0005`

---

## Key Features
- **Dual Face Detection Backends:** Supports **InsightFace (SCRFD + ArcFace)** for distant classroom faces and **MediaPipe (`model_selection=1`) + ArcFace** for lightweight comparison.
- **Multi-Face Tracking & Temporal Voting:** IoU-based face tracker (`tracker.py`) with majority voting across frames to eliminate flickering labels.
- **Fast CPU Processing:** Detection-only fast path on intermediate frames plus configurable **Frame Stride** (`PROCESS_EVERY_N_FRAMES = 3`).
- **Multi-Day & Weekly Reporting:** Processes `day_01.mp4` – `day_10.mp4` (individually or in batch) and generates **Per-Day**, **Week 1 (Day 1–5)**, **Week 2 (Day 6–10)**, and **Combined 2-Week** CSV reports.
- **< 75% Low-Attendance Alerts:** Automatically flags and highlights students below `75%` attendance in Week 1, Week 2, and Combined reports.
- **Built-in Annotated Video Player:** Preview processed videos frame-by-frame with bounding boxes and student names directly in Tab 3 (with Play, Stop, Scrub, and Speed controls).
- **Evaluation Metrics & Report Charts:** Leave-One-Out cross-validation on enrolled photos generating Confusion Matrix, Precision/Recall/F1, FAR/FRR curves, and 2-Week Attendance charts in Tab 4.

---

## Project Structure

```text
FaceTrackAttend/
├── data/
│   ├── enrolled/               # 1 subfolder per student (5 photos each)
│   └── videos/                 # Classroom videos (day_01.mp4 .. day_10.mp4)
├── database/                   # Generated embeddings.pkl
├── output/
│   ├── charts/                 # Generated PNG charts (Confusion Matrix, FAR/FRR, etc.)
│   ├── day_XX_annotated.mp4    # Per-day annotated classroom videos
│   ├── day_XX_attendance.csv   # Per-day attendance sheets
│   ├── week_1_attendance.csv   # Week 1 summary (Day 1–5)
│   ├── week_2_attendance.csv   # Week 2 summary (Day 6–10)
│   ├── combined_2weeks_attendance.csv
│   └── recognition_metrics.csv
├── config.py                   # Paths, thresholds, frame stride, tracking settings
├── face_engine.py              # InsightFace (SCRFD + ArcFace) & MediaPipe + ArcFace
├── tracker.py                  # Multi-face IoU tracker + temporal voting
├── enroll.py                   # Step 1: Extract & save student embeddings
├── track_attend.py             # Step 2: Process classroom video & export attendance
├── reports.py                  # Week 1, Week 2, Combined reports & <75% alerts
├── evaluate_metrics.py         # Recognition metrics & PNG chart generator
├── app.py                      # 4-tab Streamlit web dashboard
└── requirements.txt
```

---

## Setup in VS Code

1. Open this folder (`FaceTrackAttend`) in VS Code (**File → Open Folder**).
2. Open the VS Code terminal (`Ctrl + ~`) and create/activate a Python 3.10 environment:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
   *(Or use Conda: `conda create -n facetrack python=3.10 -y && conda activate facetrack && pip install -r requirements.txt`.)*
3. In VS Code, press `Ctrl + Shift + P` → **Python: Select Interpreter** → choose `.venv` (or `facetrack`).

---

## How to Run

### Option A: Streamlit Dashboard (Recommended)
```bash
python -m streamlit run app.py
```
- **Tab 1 — Enroll Students:** Extract ArcFace embeddings from `data/enrolled/` (saved permanently to `database/embeddings.pkl`).
- **Tab 2 — Process Classroom Video:** Process a single video or click **Batch Process All Unprocessed Videos** for `day_01.mp4`–`day_10.mp4`.
- **Tab 3 — Attendance Results:** View/play per-day annotated videos (Play/Stop/Scrub), inspect Week 1, Week 2, and Combined 2-Week reports with **< 75% alerts**, and download CSVs.
- **Tab 4 — Metrics & Charts:** View Accuracy, Precision, Recall, F1-Score, and download PNG charts for your project report.

### Option B: CLI Scripts
1. **Enroll students:**
   ```bash
   python enroll.py
   ```
2. **Process a video:**
   ```bash
   python track_attend.py --video data/videos/day_01.mp4 --stride 3 --show
   ```
   To test **MediaPipe + ArcFace**:
   ```bash
   python track_attend.py --video data/videos/day_01.mp4 --detector mediapipe --stride 3
   ```
3. **Generate evaluation metrics & charts:**
   ```bash
   python evaluate_metrics.py
   ```
