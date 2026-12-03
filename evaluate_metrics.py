"""Compute face recognition metrics and generate report-ready charts from the dataset."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from enroll import load_database
from reports import generate_all_reports


def evaluate_leave_one_out(
    database: dict[str, list[np.ndarray]],
    threshold: float = config.SIMILARITY_THRESHOLD,
) -> dict:
    """Run Leave-One-Out cross-validation on enrolled embeddings (5 photos per student)."""
    students = sorted(database.keys())
    labels_all = students + ["Unknown"]
    label_to_idx = {name: i for i, name in enumerate(labels_all)}

    cm = np.zeros((len(students), len(labels_all)), dtype=int)
    y_true: list[str] = []
    y_pred: list[str] = []
    genuine_scores: list[float] = []
    impostor_scores: list[float] = []

    for s_idx, student in enumerate(students):
        embs = database[student]
        if len(embs) < 2:
            # Leave-One-Out requires at least 2 photos for a genuine comparison
            continue
        for q_idx, query in enumerate(embs):
            # Genuine: max similarity to remaining photos of the same student
            other_same = [embs[k] for k in range(len(embs)) if k != q_idx]
            gen_score = max(float(np.dot(query, e)) for e in other_same)
            genuine_scores.append(gen_score)

            best_name = student
            best_score = gen_score

            # Impostor: max similarity to each other student
            for other_student in students:
                if other_student == student:
                    continue
                imp_score = max(float(np.dot(query, e)) for e in database[other_student])
                impostor_scores.append(imp_score)
                if imp_score > best_score:
                    best_score = imp_score
                    best_name = other_student

            pred = best_name if best_score >= threshold else "Unknown"
            y_true.append(student)
            y_pred.append(pred)
            cm[s_idx, label_to_idx[pred]] += 1

    # Per-student Precision, Recall, F1
    per_student_rows: list[dict] = []
    for i, student in enumerate(students):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        per_student_rows.append(
            {
                "Student": student,
                "Support": int(cm[i, :].sum()),
                "Precision": round(precision, 4),
                "Recall": round(recall, 4),
                "F1_Score": round(f1, 4),
            }
        )

    metrics_df = pd.DataFrame(per_student_rows)
    total_correct = sum(t == p for t, p in zip(y_true, y_pred))
    accuracy = total_correct / len(y_true) if y_true else 0.0

    # FAR / FRR across thresholds
    thresholds = np.linspace(0.15, 0.75, 25)
    gen_arr = np.array(genuine_scores)
    imp_arr = np.array(impostor_scores)
    frr_curve = [float(np.mean(gen_arr < t)) * 100.0 if gen_arr.size else 0.0 for t in thresholds]
    far_curve = [float(np.mean(imp_arr >= t)) * 100.0 if imp_arr.size else 0.0 for t in thresholds]

    return {
        "students": students,
        "labels_all": labels_all,
        "cm": cm,
        "metrics_df": metrics_df,
        "accuracy": round(accuracy, 4),
        "macro_precision": round(float(metrics_df["Precision"].mean()), 4),
        "macro_recall": round(float(metrics_df["Recall"].mean()), 4),
        "macro_f1": round(float(metrics_df["F1_Score"].mean()), 4),
        "thresholds": thresholds,
        "far_curve": far_curve,
        "frr_curve": frr_curve,
        "genuine_scores": genuine_scores,
        "impostor_scores": impostor_scores,
        "threshold": threshold,
    }


def generate_metric_charts(
    embeddings_path: Path = config.EMBEDDINGS_PATH,
    output_dir: Path = config.OUTPUT_DIR,
    threshold: float = config.SIMILARITY_THRESHOLD,
) -> tuple[dict, dict[str, Path]]:
    """Compute recognition & attendance metrics and save PNG charts to output/charts/."""
    database = load_database(embeddings_path)
    eval_res = evaluate_leave_one_out(database, threshold=threshold)

    charts_dir = output_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)
    chart_paths: dict[str, Path] = {}

    # Save metrics table CSV (per-student + Overall/Macro summary row)
    summary_row = pd.DataFrame(
        [
            {
                "Student": "Overall / Macro Avg",
                "Support": int(eval_res["metrics_df"]["Support"].sum()),
                "Precision": eval_res["macro_precision"],
                "Recall": eval_res["macro_recall"],
                "F1_Score": eval_res["macro_f1"],
            }
        ]
    )
    metrics_export_df = pd.concat([eval_res["metrics_df"], summary_row], ignore_index=True)
    metrics_export_df["Accuracy_%"] = eval_res["accuracy"] * 100.0
    metrics_csv_path = output_dir / "recognition_metrics.csv"
    metrics_export_df.to_csv(metrics_csv_path, index=False)
    chart_paths["metrics_csv"] = metrics_csv_path

    # 1. Confusion Matrix
    fig, ax = plt.subplots(figsize=(8.5, 6))
    cm = eval_res["cm"]
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(eval_res["labels_all"])))
    ax.set_yticks(range(len(eval_res["students"])))
    ax.set_xticklabels(eval_res["labels_all"], rotation=35, ha="right", fontsize=9)
    ax.set_yticklabels(eval_res["students"], fontsize=9)
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Student", fontsize=11)
    ax.set_title(
        f"ArcFace Recognition Confusion Matrix (Accuracy: {eval_res['accuracy']*100:.1f}%)",
        fontsize=12,
        pad=12,
    )
    for r in range(cm.shape[0]):
        for c in range(cm.shape[1]):
            val = cm[r, c]
            color = "white" if val > cm.max() * 0.5 else "black"
            ax.text(c, r, str(val), ha="center", va="center", color=color, fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    cm_path = charts_dir / "confusion_matrix.png"
    fig.savefig(cm_path, dpi=200)
    plt.close(fig)
    chart_paths["confusion_matrix"] = cm_path

    # 2. Per-Student Precision, Recall, F1-Score
    mdf = eval_res["metrics_df"]
    x = np.arange(len(mdf))
    width = 0.26
    fig, ax = plt.subplots(figsize=(9.5, 5))
    ax.bar(x - width, mdf["Precision"] * 100, width, label="Precision (%)", color="#2563eb")
    ax.bar(x, mdf["Recall"] * 100, width, label="Recall (%)", color="#16a34a")
    ax.bar(x + width, mdf["F1_Score"] * 100, width, label="F1-Score (%)", color="#f59e0b")
    ax.set_xticks(x)
    ax.set_xticklabels(mdf["Student"], rotation=25, ha="right", fontsize=9)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Score (%)", fontsize=11)
    ax.set_title("Per-Student Face Recognition Metrics (Precision, Recall, F1-Score)", fontsize=12)
    ax.legend(loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    prf_path = charts_dir / "precision_recall_f1.png"
    fig.savefig(prf_path, dpi=200)
    plt.close(fig)
    chart_paths["precision_recall_f1"] = prf_path

    # 3. FAR / FRR vs Threshold + Score Distribution
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    ax1.hist(eval_res["impostor_scores"], bins=18, alpha=0.65, label="Impostor Pairs", color="#ef4444")
    ax1.hist(eval_res["genuine_scores"], bins=15, alpha=0.65, label="Genuine Pairs", color="#22c55e")
    ax1.axvline(threshold, color="black", linestyle="--", linewidth=1.5, label=f"Threshold ({threshold:.2f})")
    ax1.set_title("Cosine Similarity Distribution", fontsize=11)
    ax1.set_xlabel("Cosine Similarity")
    ax1.set_ylabel("Pair Count")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3)

    ax2.plot(eval_res["thresholds"], eval_res["far_curve"], marker="o", markersize=3, label="FAR (%)", color="#ef4444")
    ax2.plot(eval_res["thresholds"], eval_res["frr_curve"], marker="s", markersize=3, label="FRR (%)", color="#2563eb")
    ax2.axvline(threshold, color="black", linestyle="--", linewidth=1.5, label=f"Selected ({threshold:.2f})")
    ax2.set_title("FAR vs. FRR Across Thresholds", fontsize=11)
    ax2.set_xlabel("Cosine Similarity Threshold")
    ax2.set_ylabel("Error Rate (%)")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    far_path = charts_dir / "far_frr_curve.png"
    fig.savefig(far_path, dpi=200)
    plt.close(fig)
    chart_paths["far_frr_curve"] = far_path

    # 4. Classroom Attendance % (Week 1 vs Week 2 vs Combined) + 75% Threshold
    w1_df, w2_df, comb_df = generate_all_reports(output_dir)
    if not comb_df.empty:
        students_c = comb_df["Student"].tolist()
        w1_pct = w1_df.set_index("Student")["Attendance_%"].reindex(students_c).fillna(0).tolist() if not w1_df.empty else [0] * len(students_c)
        w2_pct = w2_df.set_index("Student")["Attendance_%"].reindex(students_c).fillna(0).tolist() if not w2_df.empty else [0] * len(students_c)
        comb_pct = comb_df["Attendance_%"].tolist()

        x = np.arange(len(students_c))
        w = 0.26
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(x - w, w1_pct, w, label="Week 1 (%)", color="#3b82f6")
        ax.bar(x, w2_pct, w, label="Week 2 (%)", color="#8b5cf6")
        ax.bar(x + w, comb_pct, w, label="Combined 2-Week (%)", color="#10b981")
        ax.axhline(75.0, color="#dc2626", linestyle="--", linewidth=1.8, label="75% Alert Threshold")
        ax.set_xticks(x)
        ax.set_xticklabels(students_c, rotation=25, ha="right", fontsize=9)
        ax.set_ylim(0, 112)
        ax.set_ylabel("Attendance (%)", fontsize=11)
        ax.set_title("Classroom Attendance Summary (Week 1 vs. Week 2 vs. Combined)", fontsize=12)
        ax.legend(loc="lower right")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        fig.tight_layout()
        att_path = charts_dir / "classroom_attendance_chart.png"
        fig.savefig(att_path, dpi=200)
        plt.close(fig)
        chart_paths["classroom_attendance"] = att_path

    return eval_res, chart_paths


if __name__ == "__main__":
    res, paths = generate_metric_charts()
    print(
        f"Accuracy: {res['accuracy']*100:.2f}% | "
        f"Macro Precision: {res['macro_precision']*100:.2f}% | "
        f"Macro Recall: {res['macro_recall']*100:.2f}% | "
        f"Macro F1: {res['macro_f1']*100:.2f}%"
    )
    print("\nPer-Student Metrics:")
    print(res["metrics_df"].to_string(index=False))
    print("\nGenerated Charts:")
    for key, p in paths.items():
        print(f"  {key}: {p}")
