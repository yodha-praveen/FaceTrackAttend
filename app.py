"""Streamlit dashboard for FaceTrackAttend."""

from __future__ import annotations

from pathlib import Path
import time

import cv2
import pandas as pd
import streamlit as st

import config
from enroll import enroll_students, load_database
from evaluate_metrics import generate_metric_charts
from face_engine import FaceEngine
from reports import (
    MIN_ATTENDANCE_PCT,
    day_csv_path,
    day_video_path,
    generate_all_reports,
    get_low_attendance_alerts,
)
from track_attend import process_video

config.ensure_directories()

AGGREGATE_REPORT_NAMES = {
    "week_1_attendance.csv",
    "week_2_attendance.csv",
    "combined_2weeks_attendance.csv",
}


@st.cache_resource(show_spinner="Loading ArcFace / detector models...")
def _get_engine(detector_name: str) -> FaceEngine:
    """Cache FaceEngine across Streamlit reruns to avoid reloading ONNX models."""
    return FaceEngine(detector=detector_name)  # type: ignore[arg-type]


@st.cache_data(show_spinner="Computing metrics and generating charts...")
def _cached_metric_charts(
    threshold_val: float,
    embeddings_mtime: float,
    report_mtimes: tuple[tuple[str, float], ...],
) -> tuple[dict, dict[str, Path]]:
    """Cache evaluation metrics & charts until embeddings, threshold, or reports change."""
    _ = (embeddings_mtime, report_mtimes)
    return generate_metric_charts(threshold=threshold_val)

st.set_page_config(
    page_title="FaceTrackAttend",
    page_icon="🎓",
    layout="wide",
)

st.title("FaceTrackAttend — Automated Classroom Attendance")
st.caption("Powered by MediaPipe / InsightFace (SCRFD) + ArcFace + Multi-Face IoU Tracking")

with st.sidebar:
    st.header("Settings")
    detector = st.selectbox(
        "Face Detector",
        options=["insightface", "mediapipe"],
        index=0,
        help="InsightFace (SCRFD) is best for distant classroom faces; MediaPipe is lightweight.",
    )
    threshold = st.slider(
        "Cosine Similarity Threshold",
        min_value=0.25,
        max_value=0.70,
        value=config.SIMILARITY_THRESHOLD,
        step=0.01,
        help="Higher = stricter matching (fewer false positives).",
    )
    frame_stride = st.slider(
        "Frame Stride (Process every Nth frame)",
        min_value=1,
        max_value=10,
        value=config.PROCESS_EVERY_N_FRAMES,
        help="Higher = much faster on CPU (3 is ideal for classroom videos).",
    )
    recognition_interval = st.slider(
        "Recognition Interval (processed frames)",
        min_value=1,
        max_value=15,
        value=config.RECOGNITION_INTERVAL,
        help="Run ArcFace every N processed frames per tracked face.",
    )
    min_hits = st.slider(
        "Min Consecutive Matches",
        min_value=1,
        max_value=10,
        value=config.MIN_CONSECUTIVE_HITS,
        help="Stable matches required before marking Present.",
    )

tab_enroll, tab_video, tab_results, tab_metrics = st.tabs(
    [
        "1. Enroll Students",
        "2. Process Classroom Video",
        "3. Attendance Results",
        "4. Metrics & Charts",
    ]
)

with tab_enroll:
    st.subheader("Student Enrollment (5 Photos per Student)")
    st.info(
        f"Place one folder per student inside `{config.ENROLLED_DIR}` "
        "(e.g., `data/enrolled/Rahul/1.jpg ... 5.jpg`), or upload below."
    )

    col1, col2 = st.columns([1, 1])
    with col1:
        student_name = st.text_input("Add Student via Upload (Name / Roll No)")
        uploaded_photos = st.file_uploader(
            "Upload 5 photos for this student",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
        )
        if st.button("Save Uploaded Photos"):
            clean_name = Path(student_name.strip()).name
            if not clean_name or clean_name in {".", ".."}:
                st.error("Please enter a valid student name or roll number.")
            elif not uploaded_photos:
                st.error("Please select at least one photo.")
            else:
                target_dir = config.ENROLLED_DIR / clean_name
                target_dir.mkdir(parents=True, exist_ok=True)
                existing_nums = [
                    int(p.stem)
                    for p in target_dir.iterdir()
                    if p.is_file() and p.stem.isdigit()
                ]
                next_idx = max(existing_nums, default=0) + 1
                for idx, file in enumerate(uploaded_photos, start=next_idx):
                    ext = Path(file.name).suffix or ".jpg"
                    (target_dir / f"{idx}{ext}").write_bytes(file.read())
                st.success(f"Saved {len(uploaded_photos)} photos to {target_dir}")

    with col2:
        existing_folders = sorted([d.name for d in config.ENROLLED_DIR.iterdir() if d.is_dir()])
        st.write(f"**Detected Student Folders ({len(existing_folders)}):**")
        if existing_folders:
            st.write(", ".join(existing_folders))
        else:
            st.warning("No student folders found yet.")

    if st.button("Run Enrollment (Extract ArcFace Embeddings)", type="primary"):
        with st.spinner("Extracting ArcFace embeddings..."):
            try:
                summary = enroll_students(detector=detector, engine=_get_engine(detector))
                st.success("Enrollment complete!")
                st.dataframe(
                    pd.DataFrame.from_dict(summary, orient="index").reset_index().rename(
                        columns={"index": "Student"}
                    ),
                    use_container_width=True,
                )
            except Exception as exc:
                st.error(f"Enrollment failed: {exc}")

with tab_video:
    st.subheader("Process Classroom Video")

    video_files = sorted(
        [p for p in config.VIDEOS_DIR.iterdir() if p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}]
    )

    uploaded_video = st.file_uploader("Upload Classroom Video (optional)", type=["mp4", "avi", "mov", "mkv"])
    if uploaded_video is not None:
        saved_video_path = config.VIDEOS_DIR / uploaded_video.name
        saved_video_path.write_bytes(uploaded_video.read())
        st.success(f"Saved video to {saved_video_path}")
        video_files = sorted(
            [p for p in config.VIDEOS_DIR.iterdir() if p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}]
        )

    if not video_files:
        st.warning(f"No videos found in `{config.VIDEOS_DIR}`. Upload one above or copy `classroom.mp4` there.")
    else:
        selected_video = st.selectbox(
            "Select Classroom Video",
            options=video_files,
            format_func=lambda p: (
                f"{p.name} (Done)" if day_csv_path(p.stem).exists() else p.name
            ),
        )

        col_single, col_batch = st.columns(2)
        run_single = col_single.button("Process Selected Video", type="primary")
        run_batch = col_batch.button("Batch Process All Unprocessed Videos")

        if run_single or run_batch:
            try:
                load_database()
            except FileNotFoundError:
                st.error("Please run Enrollment first (Tab 1).")
                st.stop()

            targets = (
                [selected_video]
                if run_single
                else [v for v in video_files if not day_csv_path(v.stem).exists()]
            )

            if not targets:
                st.info("All videos in data/videos/ are already processed!")
            else:
                for idx, vid in enumerate(targets, start=1):
                    progress_bar = st.progress(
                        0.0, text=f"[{idx}/{len(targets)}] Starting {vid.name}..."
                    )

                    def on_progress(
                        current: int, total: int, bar=progress_bar, name=vid.name, i=idx, n=len(targets)
                    ) -> None:
                        pct = min(1.0, current / max(1, total))
                        bar.progress(pct, text=f"[{i}/{n}] {name}: frame {current}/{total}")

                    df = process_video(
                        video_path=vid,
                        output_video_path=day_video_path(vid.stem),
                        output_csv_path=day_csv_path(vid.stem),
                        detector=detector,
                        threshold=threshold,
                        frame_stride=frame_stride,
                        recognition_interval=recognition_interval,
                        min_hits=min_hits,
                        progress_callback=on_progress,
                        engine=_get_engine(detector),
                    )
                    progress_bar.progress(1.0, text=f"[{idx}/{len(targets)}] {vid.name} complete!")
                    st.write(f"**Attendance — {vid.name}**")
                    st.dataframe(df, use_container_width=True)

                generate_all_reports()
                st.success(f"Processed {len(targets)} video(s) and updated Week 1, Week 2 & Combined reports!")

def _render_period_report(df: pd.DataFrame, csv_path: Path, period_label: str) -> None:
    """Display a weekly/combined report with <75% attendance alerts and row highlighting."""
    low_df = get_low_attendance_alerts(df, MIN_ATTENDANCE_PCT)
    if not low_df.empty:
        flagged = ", ".join(
            f"**{r['Student']}** ({r['Attendance_%']}% — {int(r['Present_Days'])}/{int(r['Processed_Days'])} days)"
            for _, r in low_df.iterrows()
        )
        st.error(
            f"Low Attendance Alert (< {int(MIN_ATTENDANCE_PCT)}%) for **{period_label}**: {flagged}",
            icon="⚠️",
        )
    else:
        st.success(
            f"All students have ≥ {int(MIN_ATTENDANCE_PCT)}% attendance in **{period_label}**.",
            icon="✅",
        )

    def _highlight_low(row: pd.Series) -> list[str]:
        if row.get("Attendance_%", 100.0) < MIN_ATTENDANCE_PCT:
            return ["background-color: #ffe5e5; color: #8b0000"] * len(row)
        return [""] * len(row)

    st.dataframe(df.style.apply(_highlight_low, axis=1), use_container_width=True)
    st.download_button(
        f"Download {period_label} Report (CSV)",
        data=csv_path.read_bytes(),
        file_name=csv_path.name,
        mime="text/csv",
    )


with tab_results:
    st.subheader("Attendance Reports (Per-Day, Week 1, Week 2 & Combined)")

    week1_df, week2_df, combined_df = generate_all_reports()

    # Quick overview banner of <75% alerts across Week 1, Week 2, and Combined
    alert_cols = st.columns(3)
    for col, label, period_df in (
        (alert_cols[0], "Week 1 (<75%)", week1_df),
        (alert_cols[1], "Week 2 (<75%)", week2_df),
        (alert_cols[2], "Combined (<75%)", combined_df),
    ):
        low_count = len(get_low_attendance_alerts(period_df)) if not period_df.empty else 0
        col.metric(label, f"{low_count} student(s)")

    sub_day, sub_w1, sub_w2, sub_comb = st.tabs(
        ["Per-Day Results", "Week 1 (Day 1–5)", "Week 2 (Day 6–10)", "Combined 2-Week Report"]
    )

    with sub_day:
        processed_csvs = sorted(
            p
            for p in config.OUTPUT_DIR.glob("*_attendance.csv")
            if p.name not in AGGREGATE_REPORT_NAMES
        )
        if not processed_csvs:
            st.info("No videos processed yet. Run Tab 2 first.")
        else:
            day_stems = [p.stem.removesuffix("_attendance") for p in processed_csvs]
            chosen_day = st.selectbox("Select Processed Video", options=day_stems)
            csv_file = day_csv_path(chosen_day)
            vid_file = day_video_path(chosen_day)

            day_df = pd.read_csv(csv_file)
            present_count = int((day_df["Status"] == "Present").sum())
            st.metric(f"{chosen_day} — Students Present", f"{present_count} / {len(day_df)}")
            st.dataframe(day_df, use_container_width=True)
            st.download_button(
                f"Download {chosen_day} CSV",
                data=csv_file.read_bytes(),
                file_name=csv_file.name,
                mime="text/csv",
            )
            if vid_file.exists():
                st.divider()
                st.subheader(f"Annotated Video Preview — {chosen_day}")

                cap = cv2.VideoCapture(str(vid_file))
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
                fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
                fourcc_str = "".join(chr((fourcc_int >> 8 * i) & 0xFF) for i in range(4)).strip()
                is_browser_h264 = fourcc_str.lower() in {"avc1", "h264", "x264"}

                use_frame_player = st.checkbox(
                    "Use OpenCV Frame Player (enable if browser video doesn't play)",
                    value=not is_browser_h264,
                    key=f"frame_player_{chosen_day}",
                )

                if not use_frame_player:
                    cap.release()
                    st.video(vid_file.read_bytes(), format="video/mp4")
                elif total_frames > 0:
                    if not is_browser_h264:
                        st.caption(
                            f"Detected codec `{fourcc_str or 'mp4v'}` (not browser-native H.264) — "
                            "using OpenCV frame player."
                        )
                    play_key = f"is_playing_{chosen_day}"
                    if play_key not in st.session_state:
                        st.session_state[play_key] = False

                    ctrl_col1, ctrl_col2, ctrl_col3, ctrl_col4 = st.columns([2, 1, 1, 1])
                    selected_frame = ctrl_col1.slider(
                        "Scrub Frame",
                        min_value=0,
                        max_value=total_frames - 1,
                        value=0,
                        key=f"scrub_{chosen_day}",
                    )
                    play_speed = ctrl_col2.selectbox(
                        "Playback Speed",
                        options=[1, 2, 4],
                        index=1,
                        format_func=lambda s: f"{s}x",
                        key=f"speed_{chosen_day}",
                    )
                    if ctrl_col3.button(
                        "▶ Play Video",
                        key=f"play_{chosen_day}",
                        use_container_width=True,
                    ):
                        st.session_state[play_key] = True
                    if ctrl_col4.button(
                        "⏹ Stop Video",
                        key=f"stop_{chosen_day}",
                        use_container_width=True,
                    ):
                        st.session_state[play_key] = False

                    frame_placeholder = st.empty()

                    if st.session_state[play_key]:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, selected_frame)
                        delay = 1.0 / (fps * play_speed)
                        frame_num = selected_frame
                        while frame_num < total_frames and st.session_state[play_key]:
                            ok, frame_bgr = cap.read()
                            if not ok:
                                break
                            if (frame_num - selected_frame) % play_speed == 0:
                                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                                frame_placeholder.image(
                                    frame_rgb,
                                    caption=f"{chosen_day} — Frame {frame_num}/{total_frames - 1}",
                                    use_container_width=True,
                                )
                                time.sleep(min(delay, 0.05))
                            frame_num += 1
                        st.session_state[play_key] = False
                    else:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, selected_frame)
                        ok, frame_bgr = cap.read()
                        if ok:
                            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                            frame_placeholder.image(
                                frame_rgb,
                                caption=f"{chosen_day} — Frame {selected_frame}/{total_frames - 1}",
                                use_container_width=True,
                            )
                    cap.release()
                else:
                    cap.release()
                    st.warning("Could not read frames from this video file.")

                st.download_button(
                    f"Download {chosen_day} Annotated Video (.mp4)",
                    data=vid_file.read_bytes(),
                    file_name=vid_file.name,
                    mime="video/mp4",
                )

    with sub_w1:
        if week1_df.empty:
            st.info("Process at least one Week 1 video (day_01 to day_05) to view this report.")
        else:
            _render_period_report(
                week1_df,
                config.OUTPUT_DIR / "week_1_attendance.csv",
                "Week 1 (Day 1–5)",
            )

    with sub_w2:
        if week2_df.empty:
            st.info("Process at least one Week 2 video (day_06 to day_10) to view this report.")
        else:
            _render_period_report(
                week2_df,
                config.OUTPUT_DIR / "week_2_attendance.csv",
                "Week 2 (Day 6–10)",
            )

    with sub_comb:
        if combined_df.empty:
            st.info("Process videos in Tab 2 to generate the combined 2-week report.")
        else:
            _render_period_report(
                combined_df,
                config.OUTPUT_DIR / "combined_2weeks_attendance.csv",
                "Combined 2-Week",
            )

with tab_metrics:
    st.subheader("Face Recognition Metrics & Dataset Charts")
    st.caption(
        "Evaluates ArcFace embeddings via Leave-One-Out cross-validation on your 35 enrolled photos "
        "and visualizes 2-week classroom attendance."
    )

    if not config.EMBEDDINGS_PATH.exists():
        st.info("Please run Enrollment in Tab 1 first so embeddings.pkl exists.")
    else:
        emb_mtime = config.EMBEDDINGS_PATH.stat().st_mtime
        rep_mtimes = tuple(
            (p.name, p.stat().st_mtime)
            for p in sorted(config.OUTPUT_DIR.glob("*_attendance.csv"))
        )
        eval_res, chart_paths = _cached_metric_charts(threshold, emb_mtime, rep_mtimes)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{eval_res['accuracy']*100:.1f}%")
        m2.metric("Macro Precision", f"{eval_res['macro_precision']*100:.1f}%")
        m3.metric("Macro Recall", f"{eval_res['macro_recall']*100:.1f}%")
        m4.metric("Macro F1-Score", f"{eval_res['macro_f1']*100:.1f}%")

        st.dataframe(eval_res["metrics_df"], use_container_width=True)
        if "metrics_csv" in chart_paths:
            st.download_button(
                "Download Metrics Table (.csv)",
                data=chart_paths["metrics_csv"].read_bytes(),
                file_name="recognition_metrics.csv",
                mime="text/csv",
            )

        c1, c2 = st.columns(2)
        if "confusion_matrix" in chart_paths:
            c1.image(str(chart_paths["confusion_matrix"]), use_container_width=True)
            c1.download_button(
                "Download Confusion Matrix (.png)",
                data=chart_paths["confusion_matrix"].read_bytes(),
                file_name="confusion_matrix.png",
                mime="image/png",
            )
        if "precision_recall_f1" in chart_paths:
            c2.image(str(chart_paths["precision_recall_f1"]), use_container_width=True)
            c2.download_button(
                "Download Precision/Recall/F1 (.png)",
                data=chart_paths["precision_recall_f1"].read_bytes(),
                file_name="precision_recall_f1.png",
                mime="image/png",
            )

        c3, c4 = st.columns(2)
        if "far_frr_curve" in chart_paths:
            c3.image(str(chart_paths["far_frr_curve"]), use_container_width=True)
            c3.download_button(
                "Download FAR/FRR Curve (.png)",
                data=chart_paths["far_frr_curve"].read_bytes(),
                file_name="far_frr_curve.png",
                mime="image/png",
            )
        if "classroom_attendance" in chart_paths:
            c4.image(str(chart_paths["classroom_attendance"]), use_container_width=True)
            c4.download_button(
                "Download Attendance Chart (.png)",
                data=chart_paths["classroom_attendance"].read_bytes(),
                file_name="classroom_attendance_chart.png",
                mime="image/png",
            )
