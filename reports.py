"""Generate Week 1, Week 2, and Combined 2-Week attendance reports from per-day CSVs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

import config

WEEK1_DAYS = [f"day_{i:02d}" for i in range(1, 6)]   # day_01 .. day_05
WEEK2_DAYS = [f"day_{i:02d}" for i in range(6, 11)]  # day_06 .. day_10
ALL_DAYS = WEEK1_DAYS + WEEK2_DAYS
MIN_ATTENDANCE_PCT = 75.0


def day_csv_path(day_stem: str, output_dir: Path = config.OUTPUT_DIR) -> Path:
    """Return the per-day attendance CSV path for a video stem (e.g. 'day_01')."""
    return output_dir / f"{day_stem}_attendance.csv"


def day_video_path(day_stem: str, output_dir: Path = config.OUTPUT_DIR) -> Path:
    """Return the per-day annotated video path for a video stem (e.g. 'day_01')."""
    return output_dir / f"{day_stem}_annotated.mp4"


def _load_day_statuses(day_stem: str, output_dir: Path) -> dict[str, str]:
    csv_file = day_csv_path(day_stem, output_dir)
    if not csv_file.exists():
        return {}
    df = pd.read_csv(csv_file)
    return dict(zip(df["Student"], df["Status"]))


def build_period_report(
    day_stems: list[str],
    output_dir: Path = config.OUTPUT_DIR,
) -> pd.DataFrame:
    """Build a summary DataFrame across the given list of day stems."""
    day_maps: dict[str, dict[str, str]] = {}
    students: set[str] = set()

    for day in day_stems:
        status_map = _load_day_statuses(day, output_dir)
        day_maps[day] = status_map
        students.update(status_map.keys())

    if not students:
        return pd.DataFrame()

    processed_days = [d for d in day_stems if day_maps[d]]
    rows: list[dict] = []

    for student in sorted(students):
        row: dict = {"Student": student}
        present_count = 0
        for day in day_stems:
            status = day_maps[day].get(student, "Not Run")
            row[day] = status
            if status == "Present":
                present_count += 1

        total_run = len(processed_days)
        pct = round((present_count / total_run) * 100, 1) if total_run > 0 else 0.0
        row["Present_Days"] = present_count
        row["Processed_Days"] = total_run
        row["Attendance_%"] = pct
        row["Alert"] = f"LOW (<{int(MIN_ATTENDANCE_PCT)}%)" if pct < MIN_ATTENDANCE_PCT else "OK"
        rows.append(row)

    return pd.DataFrame(rows)


def get_low_attendance_alerts(
    df: pd.DataFrame, min_pct: float = MIN_ATTENDANCE_PCT
) -> pd.DataFrame:
    """Return students whose Attendance_% is strictly below min_pct, sorted lowest first."""
    if df.empty or "Attendance_%" not in df.columns:
        return pd.DataFrame()
    low = df[df["Attendance_%"] < min_pct].sort_values("Attendance_%")
    return low.reset_index(drop=True)


def generate_all_reports(
    output_dir: Path = config.OUTPUT_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate and save Week 1, Week 2, and Combined 2-Week CSV reports."""
    output_dir.mkdir(parents=True, exist_ok=True)

    week1_df = build_period_report(WEEK1_DAYS, output_dir)
    week2_df = build_period_report(WEEK2_DAYS, output_dir)

    # Combined report with Week 1 & Week 2 sub-totals
    combined_df = build_period_report(ALL_DAYS, output_dir)
    if not combined_df.empty:
        w1_present = combined_df[WEEK1_DAYS].apply(lambda r: sum(v == "Present" for v in r), axis=1)
        w2_present = combined_df[WEEK2_DAYS].apply(lambda r: sum(v == "Present" for v in r), axis=1)
        combined_df.insert(combined_df.columns.get_loc("Present_Days"), "Week1_Present", w1_present)
        combined_df.insert(combined_df.columns.get_loc("Present_Days"), "Week2_Present", w2_present)

    if not week1_df.empty:
        week1_df.to_csv(output_dir / "week_1_attendance.csv", index=False)
    if not week2_df.empty:
        week2_df.to_csv(output_dir / "week_2_attendance.csv", index=False)
    if not combined_df.empty:
        combined_df.to_csv(output_dir / "combined_2weeks_attendance.csv", index=False)

    return week1_df, week2_df, combined_df
