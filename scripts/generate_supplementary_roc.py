"""Generate read-only supplementary ROC curves and FP operating-point tables.

Reads the frozen MI-20 test predictions from:
    thesis_checkpoints/final-evaluation-mi20-v1/test_prediction_manifest.json

Verifies exact parity against tables/test_twenty_conditions.csv without
modifying any checkpoint, manifest, or notebook file, and writes outputs to:
    figures/roc_supplementary/
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    roc_curve,
)

ROOT = Path(__file__).resolve().parent.parent
FINAL_DIR = ROOT / "thesis_checkpoints" / "final-evaluation-mi20-v1"
OUT_DIR = ROOT / "figures" / "roc_supplementary"

CONDITION_COLOURS = {
    "original": "#0072B2",
    "weight": "#E69F00",
    "rus": "#009E73",
    "smotenc": "#CC79A7",
    "gsmotenc": "#D55E00",
}
SHORT_LABEL = {
    "original": "Original",
    "weight": "Weight search",
    "rus": "RUS",
    "smotenc": "SMOTENC",
    "gsmotenc": "G-SMOTENC",
}
FAMILY_LABEL = {
    "lr": "Logistic Regression",
    "xgb": "XGBoost",
    "cat": "CatBoost",
    "tabm": "TabM",
}
BASELINE_COLOURS = {
    ("cat", "weight"): "#E69F00",
    ("cat", "original"): "#0072B2",
    ("xgb", "original"): "#009E73",
    ("tabm", "original"): "#CC79A7",
    ("lr", "original"): "#666666",
}
PLOT_RC = {
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.labelsize": 10.5,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


def load_verified_test_predictions() -> tuple[dict[tuple[str, str], dict], pd.DataFrame]:
    manifest = json.loads((FINAL_DIR / "test_prediction_manifest.json").read_text(encoding="utf-8"))["value"]
    test_csv = pd.read_csv(FINAL_DIR / "tables" / "test_twenty_conditions.csv")

    records: dict[tuple[str, str], dict] = {}
    for item in manifest["results"]:
        ref = item["predictions"]
        path = ROOT / str(ref["path"]).replace("\\", "/")
        with path.open("rb") as handle:
            rec = pickle.loads(pickle.load(handle)["payload"])
        records[(rec["family"], rec["condition"])] = rec

    if len(records) != 20:
        raise ValueError(f"Expected 20 test prediction records, found {len(records)}")

    for row in test_csv.itertuples(index=False):
        rec = records[(row.family, row.condition)]
        y = np.asarray(rec["labels"], dtype=int)
        prob = np.asarray(rec["probability"], dtype=float)
        thr = float(rec["threshold"])
        if not np.isclose(roc_auc_score(y, prob), row.roc_auc, atol=1e-12):
            raise ValueError(f"ROC-AUC parity mismatch for {row.family}/{row.condition}")
        tn, fp, fn, tp = confusion_matrix(y, prob >= thr, labels=[0, 1]).ravel()
        if (tn, fp, fn, tp) != (row.tn, row.fp, row.fn, row.tp):
            raise ValueError(f"Confusion matrix mismatch for {row.family}/{row.condition}")

    return records, test_csv


def operating_point_metrics(y: np.ndarray, prob: np.ndarray, thr: float, label: str, model_name: str) -> dict:
    pred = prob >= thr
    tn, fp, fn, tp = map(int, confusion_matrix(y, pred, labels=[0, 1]).ravel())
    fpr_val = fp / (fp + tn)
    tpr_val = tp / (tp + fn)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    flagged_n = tp + fp
    return {
        "model": model_name,
        "operating_point": label,
        "threshold": round(float(thr), 4),
        "flagged_n": flagged_n,
        "flagged_pct": round(100.0 * flagged_n / len(y), 1),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "fpr_pct": round(100.0 * fpr_val, 1),
        "recall_tpr_pct": round(100.0 * tpr_val, 1),
        "precision_pct": round(100.0 * prec, 1),
        "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
        "mcc": round(float(matthews_corrcoef(y, pred)), 4),
    }


def export_operating_points(records: dict[tuple[str, str], dict]) -> pd.DataFrame:
    rows = []
    for cond, model_name in [("weight", "CatBoost + weighting (w=2)"), ("original", "CatBoost Original")]:
        rec = records[("cat", cond)]
        y = np.asarray(rec["labels"], dtype=int)
        prob = np.asarray(rec["probability"], dtype=float)
        fpr_arr, _, thr_arr = roc_curve(y, prob)
        for cap in (0.05, 0.10, 0.15, 0.20, 0.30):
            idx = np.where(fpr_arr <= cap)[0][-1]
            rows.append(operating_point_metrics(y, prob, thr_arr[idx], f"FPR <= {int(cap * 100)}%", model_name))
        rows.append(operating_point_metrics(y, prob, rec["threshold"], "Frozen validation MCC cutoff", model_name))

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "roc_operating_points_catboost.csv", index=False)
    return df


def plot_catboost_and_baselines(records: dict[tuple[str, str], dict]) -> None:
    with plt.rc_context(PLOT_RC):
        fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2), sharey=True)

        # Panel A: Original baselines + top weighting model
        ax = axes[0]
        ax.plot([0, 1], [0, 1], linestyle="--", color="#999999", lw=1.1, label="Random classifier (AUC = 0.500)")
        panel_a = [
            (("cat", "weight"), "CatBoost + weight (w=2)", "-", 2.3),
            (("cat", "original"), "CatBoost Original", "-", 2.0),
            (("xgb", "original"), "XGBoost Original", "-", 1.9),
            (("tabm", "original"), "TabM Original", "-", 1.8),
            (("lr", "original"), "Logistic Regression Original", "--", 1.7),
        ]
        for pair, label, ls, lw in panel_a:
            rec = records[pair]
            y, prob, thr = np.asarray(rec["labels"], int), np.asarray(rec["probability"], float), float(rec["threshold"])
            fpr, tpr, _ = roc_curve(y, prob)
            auc_v = roc_auc_score(y, prob)
            col = BASELINE_COLOURS[pair]
            ax.plot(fpr, tpr, color=col, linestyle=ls, lw=lw, label=f"{label} (AUC = {auc_v:.3f})")
            tn, fp, fn, tp = confusion_matrix(y, prob >= thr, labels=[0, 1]).ravel()
            ax.scatter([fp / (fp + tn)], [tp / (tp + fn)], color=col, edgecolor="white", s=65, zorder=5, linewidth=1.1)

        ax.annotate(
            "CatBoost + w=2 (MCC)\nFPR=39.3% (1,140 FP), TPR=81.1%",
            xy=(1140 / 2899, 150 / 185),
            xytext=(0.45, 0.57),
            fontsize=8.2,
            color="#8C5D00",
            arrowprops=dict(arrowstyle="->", color="#E69F00", lw=1.15),
            bbox=dict(boxstyle="round,pad=0.28", fc="#FFF9EC", ec="#E69F00", alpha=0.96),
        )
        ax.annotate(
            "XGBoost Orig (MCC)\nFPR=14.4% (416 FP), TPR=42.2%",
            xy=(416 / 2899, 78 / 185),
            xytext=(0.02, 0.84),
            fontsize=8.2,
            color="#00664B",
            arrowprops=dict(arrowstyle="->", color="#009E73", lw=1.15, connectionstyle="arc3,rad=0.12"),
            bbox=dict(boxstyle="round,pad=0.28", fc="#EEFAF6", ec="#009E73", alpha=0.96),
        )
        ax.set_title("A. Original Baselines & Top Model (CatBoost + w=2)")
        ax.set_xlabel("False Positive Rate (FP / 2,899 non-fraud)")
        ax.set_ylabel("True Positive Rate / Recall (TP / 185 fraud)")
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-0.01, 1.01)
        ax.grid(alpha=0.22, linestyle=":")
        ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.94)

        # Panel B: CatBoost across all 5 imbalance conditions
        ax = axes[1]
        ax.plot([0, 1], [0, 1], linestyle="--", color="#999999", lw=1.1, label="Random classifier (AUC = 0.500)")
        ax.axvline(0.10, color="#BBBBBB", linestyle=":", lw=1.1, zorder=1)
        ax.text(0.095, 0.93, "10% FPR\n(~290 FP)", fontsize=7.6, color="#555555", ha="right", va="top")
        ax.axvline(0.20, color="#BBBBBB", linestyle=":", lw=1.1, zorder=1)
        ax.text(0.21, 0.04, "20% FPR\n(~580 FP)", fontsize=7.6, color="#555555", ha="left", va="bottom")

        for cond in ("weight", "gsmotenc", "rus", "original", "smotenc"):
            rec = records[("cat", cond)]
            y, prob, thr = np.asarray(rec["labels"], int), np.asarray(rec["probability"], float), float(rec["threshold"])
            fpr, tpr, _ = roc_curve(y, prob)
            auc_v = roc_auc_score(y, prob)
            col = CONDITION_COLOURS[cond]
            lbl = "Weight (w=2)" if cond == "weight" else SHORT_LABEL[cond]
            ax.plot(fpr, tpr, color=col, lw=2.0 if cond in ("weight", "original") else 1.7,
                    label=f"{lbl} (AUC = {auc_v:.3f})")
            tn, fp, fn, tp = confusion_matrix(y, prob >= thr, labels=[0, 1]).ravel()
            ax.scatter([fp / (fp + tn)], [tp / (tp + fn)], color=col, edgecolor="white", s=65, zorder=5, linewidth=1.1)

        ax.annotate(
            "SMOTENC (MCC)\nFPR=18.2% (529 FP)",
            xy=(529 / 2899, 95 / 185),
            xytext=(0.27, 0.42),
            fontsize=8.0,
            color="#8A3F69",
            arrowprops=dict(arrowstyle="->", color="#CC79A7", lw=1.1),
            bbox=dict(boxstyle="round,pad=0.25", fc="#FDF2F8", ec="#CC79A7", alpha=0.95),
        )
        ax.set_title("B. CatBoost Across All 5 Imbalance Conditions")
        ax.set_xlabel("False Positive Rate (FP / 2,899 non-fraud)")
        ax.set_xlim(-0.01, 1.01)
        ax.grid(alpha=0.22, linestyle=":")
        ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92)

        fig.suptitle(
            "Held-Out Test ROC Curves & Frozen Validation-MCC Operating Points (N = 3,084; 6.00% fraud)",
            fontsize=12.5, fontweight="bold", y=1.01,
        )
        fig.text(
            0.5, -0.02,
            "Circles mark each model's frozen validation-MCC cutoff. Moving left along a curve lowers false positives at the cost of lower recall.",
            ha="center", fontsize=8.8, color="#444444",
        )
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(OUT_DIR / f"roc_catboost_and_baselines.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)


def plot_all_four_families(records: dict[tuple[str, str], dict]) -> None:
    with plt.rc_context(PLOT_RC):
        fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.6), sharex=True, sharey=True)
        for ax, fam in zip(axes.flat, ("lr", "xgb", "cat", "tabm")):
            ax.plot([0, 1], [0, 1], linestyle="--", color="#999999", lw=1.0)
            for cond in ("original", "weight", "rus", "smotenc", "gsmotenc"):
                rec = records[(fam, cond)]
                y, prob, thr = np.asarray(rec["labels"], int), np.asarray(rec["probability"], float), float(rec["threshold"])
                fpr, tpr, _ = roc_curve(y, prob)
                auc_v = roc_auc_score(y, prob)
                col = CONDITION_COLOURS[cond]
                lbl = "Weight (unweighted)" if (fam == "lr" and cond == "weight") else SHORT_LABEL[cond]
                ls = "--" if (fam == "lr" and cond == "weight") else "-"
                ax.plot(fpr, tpr, color=col, linestyle=ls, lw=1.8, label=f"{lbl} (AUC = {auc_v:.3f})")
                tn, fp, fn, tp = confusion_matrix(y, prob >= thr, labels=[0, 1]).ravel()
                ax.scatter([fp / (fp + tn)], [tp / (tp + fn)], color=col, edgecolor="white", s=50, zorder=5, linewidth=0.9)
            ax.set_title(FAMILY_LABEL[fam])
            ax.grid(alpha=0.22, linestyle=":")
            ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92)

        axes[1, 0].set_xlabel("False Positive Rate (FPR)")
        axes[1, 1].set_xlabel("False Positive Rate (FPR)")
        axes[0, 0].set_ylabel("True Positive Rate (Recall)")
        axes[1, 0].set_ylabel("True Positive Rate (Recall)")
        fig.suptitle(
            "Held-Out Test ROC Curves Across All Four Model Families & Five Conditions (N = 3,084)",
            fontsize=12.5, fontweight="bold", y=0.995,
        )
        fig.text(
            0.5, -0.01,
            "Circles mark frozen validation-MCC classification thresholds. All predictions loaded read-only from saved MI-20 test ensembles.",
            ha="center", fontsize=8.8, color="#444444",
        )
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(OUT_DIR / f"roc_all_four_families.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    records, _ = load_verified_test_predictions()
    op_df = export_operating_points(records)
    plot_catboost_and_baselines(records)
    plot_all_four_families(records)
    print("Verified 100% parity on all 20 models and exported supplementary ROC outputs to:", OUT_DIR)
    print(op_df.to_string(index=False))


if __name__ == "__main__":
    main()
