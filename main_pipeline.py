#!/usr/bin/env python3
"""Reproducible end-to-end benchmark for Spatial Image Denoising & Filter Recommendation.

Evaluates 4 spatial filters (Mean, Gaussian, Median, Bilateral) x 3 kernel sizes (3, 5, 7)
with MSE, PSNR, SSIM, EPI, Laplacian Sharpness Retention, Canny Edge F1, and execution latency
across TWO distinct suites:
  1. Controlled Curated Benchmark: 40 grayscale images (5 categories, 256x256) x 6 noise levels (2,880 runs).
  2. Unseen Real-Image Hold-out Benchmark: 15 real photographic/document/scientific images from
     `skimage.data` (never used during rule threshold design) x 7 noise levels including Mixed Noise
     (1,260 filter runs + 105 blind recommender evaluations + failure-case analysis).

Run from repository root:
    python main_pipeline.py
"""

from __future__ import annotations

import json
import os
import time

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.dataset_generator import generate_full_dataset
from src.metrics import evaluate_restoration
from src.noise_models import NOISE_CONFIGS, apply_noise_by_config
from src.real_benchmark import build_real_holdout_dataset
from src.recommender import recommend_filter
from src.spatial_filters import FILTER_SPECS, KERNEL_SIZES, apply_filter_timed
from src.visualizer import (
    plot_category_heatmap,
    plot_dataset_gallery_40,
    plot_demo_recommendation_snapshot,
    plot_filters_visual_comparison,
    plot_kernel_size_quantitative_curves,
    plot_kernel_size_tradeoff_visual,
    plot_noise_histogram_and_zoom,
    plot_noise_levels_overview,
    plot_processing_time_comparison,
    plot_psnr_ssim_benchmark_bars,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

REAL_NOISE_CONFIGS = [
    *NOISE_CONFIGS,
    {
        "id": "mixed_15_003",
        "type": "mixed",
        "name": "Mixed (σ=15 + S&P 3%)",
        "short_name": "Mixed σ=15+3%",
        "param_name": "sigma_prob",
        "param_value": 15.0,
        "sigma": 15.0,
        "prob": 0.03,
    },
]


def _resolve_path(rel_or_abs: str) -> str:
    return rel_or_abs if os.path.isabs(rel_or_abs) else os.path.join(BASE_DIR, rel_or_abs)


def plot_real_holdout_summary(
    df_real_meta: pd.DataFrame,
    df_real_summary: pd.DataFrame,
    df_real_rec: pd.DataFrame,
    out_path: str,
) -> None:
    """Plot real-image holdout gallery, Canny F1 & PSNR comparison, and recommender accuracy."""
    fig = plt.figure(figsize=(15.5, 9.2), dpi=200)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.1], hspace=0.35, wspace=0.25)

    # Row 1: Sample real hold-out images (camera, text, gravel) with Gaussian sigma=25 + recommended filter
    sample_ids = ["real_camera", "real_text", "real_gravel"]
    sample_cfg = NOISE_CONFIGS[1]  # Gaussian sigma=25
    for idx, sid in enumerate(sample_ids):
        row = df_real_meta[df_real_meta["image_id"] == sid].iloc[0]
        clean = cv2.imread(_resolve_path(row["filepath"]), cv2.IMREAD_GRAYSCALE)
        noisy = apply_noise_by_config(clean, sample_cfg, seed=2000 + int(row["index"]))
        rec = recommend_filter(noisy, user_noise_type="auto")
        filt, _ = apply_filter_timed(noisy, rec["recommended_filter"], rec["recommended_kernel"], repeats=1)
        m = evaluate_restoration(clean, noisy, filt)

        combined = np.hstack([clean, noisy, filt])
        ax = fig.add_subplot(gs[0, idx])
        ax.imshow(combined, cmap="gray", vmin=0, vmax=255)
        ax.axvline(256, color="#FACC15", lw=1.2)
        ax.axvline(512, color="#22C55E", lw=1.2)
        ax.set_title(
            f"{sid} ({row['domain']}) | Clean / Noisy(σ=25) / {rec['recommended_filter']} {rec['recommended_kernel']}x{rec['recommended_kernel']}\n"
            f"PSNR {m['psnr_noisy']:.1f}→{m['psnr_filtered']:.1f} dB | Canny F1={m['canny_f1_filtered']:.2f} | det={rec['detected_noise_type']}",
            fontsize=8.5,
            fontweight="bold",
        )
        ax.set_xticks([])
        ax.set_yticks([])

    # Row 2 Col 1: PSNR by noise & filter (kernel=5) on real holdout
    ax_psnr = fig.add_subplot(gs[1, 0])
    sub_k5 = df_real_summary[df_real_summary["kernel_size"] == 5]
    noise_order = [c["id"] for c in REAL_NOISE_CONFIGS]
    noise_labels = [c["short_name"] for c in REAL_NOISE_CONFIGS]
    x = np.arange(len(noise_order))
    w = 0.19
    colors = {"mean": "#64748B", "gaussian": "#2563EB", "median": "#10B981", "bilateral": "#F59E0B"}
    for i, f_spec in enumerate(FILTER_SPECS):
        fid = f_spec["id"]
        vals = [
            float(sub_k5[(sub_k5["noise_id"] == nid) & (sub_k5["filter_type"] == fid)]["psnr_filtered_mean"].iloc[0])
            for nid in noise_order
        ]
        ax_psnr.bar(x + (i - 1.5) * w, vals, width=w, label=f_spec["short_name"], color=colors[fid])
    ax_psnr.set_xticks(x)
    ax_psnr.set_xticklabels(noise_labels, rotation=28, ha="right", fontsize=8)
    ax_psnr.set_ylabel("Mean PSNR (dB)")
    ax_psnr.set_title("Real Hold-out (15 imgs): PSNR by Filter (k=5)", fontsize=10, fontweight="bold")
    ax_psnr.legend(fontsize=8, ncol=2)
    ax_psnr.grid(axis="y", linestyle="--", alpha=0.35)

    # Row 2 Col 2: Canny Edge F1 preservation on real holdout (kernel=5)
    ax_canny = fig.add_subplot(gs[1, 1])
    for i, f_spec in enumerate(FILTER_SPECS):
        fid = f_spec["id"]
        vals = [
            float(sub_k5[(sub_k5["noise_id"] == nid) & (sub_k5["filter_type"] == fid)]["canny_f1_mean"].iloc[0])
            for nid in noise_order
        ]
        ax_canny.bar(x + (i - 1.5) * w, vals, width=w, label=f_spec["short_name"], color=colors[fid])
    ax_canny.set_xticks(x)
    ax_canny.set_xticklabels(noise_labels, rotation=28, ha="right", fontsize=8)
    ax_canny.set_ylabel("Mean Canny Edge F1")
    ax_canny.set_ylim(0, 1.0)
    ax_canny.set_title("Real Hold-out (15 imgs): Canny Edge F1 (k=5)", fontsize=10, fontweight="bold")
    ax_canny.legend(fontsize=8, ncol=2)
    ax_canny.grid(axis="y", linestyle="--", alpha=0.35)

    # Row 2 Col 3: Blind recommender detection accuracy on unseen real images
    ax_acc = fig.add_subplot(gs[1, 2])
    acc_by_noise = (
        df_real_rec.groupby("true_noise_id")["correct_type_detection"]
        .mean()
        .reindex(noise_order)
        * 100.0
    )
    bar_c = ["#10B981" if v >= 85 else ("#F59E0B" if v >= 60 else "#EF4444") for v in acc_by_noise.values]
    bars = ax_acc.bar(noise_labels, acc_by_noise.values, color=bar_c, width=0.58)
    for b, v in zip(bars, acc_by_noise.values):
        ax_acc.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.0f}%", ha="center", fontsize=8.5, fontweight="bold")
    ax_acc.set_ylim(0, 114)
    ax_acc.set_xticks(range(len(noise_labels)))
    ax_acc.set_xticklabels(noise_labels, rotation=28, ha="right", fontsize=8)
    ax_acc.set_ylabel("Blind Noise Type Accuracy (%)")
    ax_acc.set_title("Unseen Real-Image Blind Detection Accuracy", fontsize=10, fontweight="bold")
    ax_acc.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(
        "Unseen Real-Image Hold-out Evaluation (15 Photographic / Document / Scientific Images)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def run_all_experiments() -> dict:
    t_start = time.perf_counter()
    print("=" * 78)
    print("  SPATIAL IMAGE DENOISING & RULE-BASED FILTER RECOMMENDER BENCHMARK")
    print("=" * 78)

    tables_dir = os.path.join(BASE_DIR, "outputs", "tables")
    fig_dir = os.path.join(BASE_DIR, "outputs", "figures")
    os.makedirs(tables_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    # Step 1: Curated synthetic benchmark (40 images, 5 categories)
    print("\n[1/5] Generating curated 40-image benchmark (5 categories, 256x256 grayscale)...")
    df_meta = generate_full_dataset(BASE_DIR)

    print("[2/5] Running curated benchmark (40 images x 6 noise levels x 4 filters x 3 kernels = 2,880 runs)...")
    benchmark_rows = []
    recommender_rows = []

    for _, img_row in df_meta.iterrows():
        img_id = img_row["image_id"]
        img_idx = int(img_row["index"])
        clean_img = cv2.imread(_resolve_path(img_row["filepath"]), cv2.IMREAD_GRAYSCALE)

        for n_cfg in NOISE_CONFIGS:
            noisy_img = apply_noise_by_config(clean_img, n_cfg, seed=1000 + img_idx)

            rec = recommend_filter(noisy_img, user_noise_type="auto")
            rec_filt_img, rec_time_ms = apply_filter_timed(
                noisy_img, rec["recommended_filter"], rec["recommended_kernel"], repeats=2
            )
            rec_eval = evaluate_restoration(clean_img, noisy_img, rec_filt_img, rec_time_ms)
            recommender_rows.append(
                {
                    "image_id": img_id,
                    "category_code": img_row["category_code"],
                    "category_name": img_row["category_name"],
                    "true_noise_id": n_cfg["id"],
                    "true_noise_type": n_cfg["type"],
                    "true_noise_name": n_cfg["name"],
                    "detected_noise_type": rec["detected_noise_type"],
                    "detected_severity": rec["detected_severity"],
                    "correct_type_detection": int(rec["detected_noise_type"] == n_cfg["type"]),
                    "recommended_filter": rec["recommended_filter"],
                    "recommended_kernel": rec["recommended_kernel"],
                    "impulse_ratio": rec["features"]["impulse_ratio"],
                    "unchanged_ratio": rec["features"]["unchanged_ratio"],
                    "est_sigma": rec["features"]["est_sigma"],
                    "edge_density": rec["features"]["edge_density"],
                    **rec_eval,
                }
            )

            for f_spec in FILTER_SPECS:
                f_code = f_spec["id"]
                for k_size in KERNEL_SIZES:
                    filt_img, elapsed_ms = apply_filter_timed(
                        noisy_img, filter_type=f_code, kernel_size=k_size, repeats=3
                    )
                    metrics = evaluate_restoration(clean_img, noisy_img, filt_img, elapsed_ms)
                    benchmark_rows.append(
                        {
                            "image_id": img_id,
                            "category_code": img_row["category_code"],
                            "category_name": img_row["category_name"],
                            "noise_id": n_cfg["id"],
                            "noise_type": n_cfg["type"],
                            "noise_name": n_cfg["name"],
                            "noise_short": n_cfg["short_name"],
                            "noise_param": n_cfg["param_value"],
                            "filter_type": f_code,
                            "filter_name": f_spec["name"],
                            "kernel_size": k_size,
                            **metrics,
                        }
                    )

    df_full = pd.DataFrame(benchmark_rows)
    df_rec = pd.DataFrame(recommender_rows)
    df_full.to_csv(os.path.join(tables_dir, "full_benchmark_results.csv"), index=False, encoding="utf-8-sig")
    df_rec.to_csv(os.path.join(tables_dir, "recommender_evaluation.csv"), index=False, encoding="utf-8-sig")

    df_summary = (
        df_full.groupby(
            ["noise_id", "noise_type", "noise_name", "noise_short", "filter_type", "filter_name", "kernel_size"],
            as_index=False,
        )
        .agg(
            psnr_noisy_mean=("psnr_noisy", "mean"),
            ssim_noisy_mean=("ssim_noisy", "mean"),
            mse_filtered_mean=("mse_filtered", "mean"),
            psnr_filtered_mean=("psnr_filtered", "mean"),
            psnr_filtered_std=("psnr_filtered", "std"),
            ssim_filtered_mean=("ssim_filtered", "mean"),
            ssim_filtered_std=("ssim_filtered", "std"),
            delta_psnr_mean=("delta_psnr", "mean"),
            delta_ssim_mean=("delta_ssim", "mean"),
            epi_filtered_mean=("epi_filtered", "mean"),
            sharpness_ratio_mean=("sharpness_ratio", "mean"),
            canny_f1_mean=("canny_f1_filtered", "mean"),
            time_ms_mean=("time_ms", "mean"),
        )
        .round(4)
    )
    df_summary.to_csv(os.path.join(tables_dir, "summary_by_noise_filter_kernel.csv"), index=False, encoding="utf-8-sig")

    idx_best = df_summary.groupby("noise_id")["psnr_filtered_mean"].idxmax()
    df_best = df_summary.loc[idx_best].sort_values("noise_id")
    df_best.to_csv(os.path.join(tables_dir, "best_filter_per_noise.csv"), index=False, encoding="utf-8-sig")

    df_rec_sum = (
        df_rec.groupby(["true_noise_id", "true_noise_name"], as_index=False)
        .agg(
            detection_accuracy=("correct_type_detection", lambda s: round(float(np.mean(s)) * 100.0, 2)),
            most_recommended_filter=("recommended_filter", lambda s: s.mode().iloc[0]),
            most_recommended_kernel=("recommended_kernel", lambda s: int(s.mode().iloc[0])),
            psnr_noisy_mean=("psnr_noisy", "mean"),
            psnr_after_rec_mean=("psnr_filtered", "mean"),
            delta_psnr_mean=("delta_psnr", "mean"),
            ssim_after_rec_mean=("ssim_filtered", "mean"),
            canny_f1_after_rec_mean=("canny_f1_filtered", "mean"),
            sharpness_ratio_mean=("sharpness_ratio", "mean"),
        )
        .round(3)
    )
    df_rec_sum.to_csv(os.path.join(tables_dir, "recommender_summary.csv"), index=False, encoding="utf-8-sig")

    # Step 3: Unseen Real-Image Hold-out Benchmark (15 skimage.data images x 7 noise configs incl. Mixed)
    print("\n[3/5] Running unseen real-image hold-out benchmark (15 images x 7 noise configs = 1,260 runs)...")
    df_real_meta = build_real_holdout_dataset(BASE_DIR)
    real_rows = []
    real_rec_rows = []

    for _, img_row in df_real_meta.iterrows():
        img_id = img_row["image_id"]
        img_idx = int(img_row["index"])
        clean_img = cv2.imread(_resolve_path(img_row["filepath"]), cv2.IMREAD_GRAYSCALE)

        for n_cfg in REAL_NOISE_CONFIGS:
            noisy_img = apply_noise_by_config(clean_img, n_cfg, seed=2000 + img_idx)

            oracle_best_psnr = -1.0
            oracle_best_cfg = ""
            for f_spec in FILTER_SPECS:
                f_code = f_spec["id"]
                for k_size in KERNEL_SIZES:
                    filt_img, elapsed_ms = apply_filter_timed(noisy_img, f_code, k_size, repeats=2)
                    m = evaluate_restoration(clean_img, noisy_img, filt_img, elapsed_ms)
                    if m["psnr_filtered"] > oracle_best_psnr:
                        oracle_best_psnr = m["psnr_filtered"]
                        oracle_best_cfg = f"{f_code}_{k_size}x{k_size}"
                    real_rows.append(
                        {
                            "image_id": img_id,
                            "domain": img_row["domain"],
                            "noise_id": n_cfg["id"],
                            "noise_type": n_cfg["type"],
                            "noise_short": n_cfg["short_name"],
                            "filter_type": f_code,
                            "filter_name": f_spec["name"],
                            "kernel_size": k_size,
                            **m,
                        }
                    )

            rec = recommend_filter(noisy_img, user_noise_type="auto")
            rec_img, rec_ms = apply_filter_timed(noisy_img, rec["recommended_filter"], rec["recommended_kernel"], repeats=2)
            rec_m = evaluate_restoration(clean_img, noisy_img, rec_img, rec_ms)
            real_rec_rows.append(
                {
                    "image_id": img_id,
                    "domain": img_row["domain"],
                    "true_noise_id": n_cfg["id"],
                    "true_noise_type": n_cfg["type"],
                    "detected_noise_type": rec["detected_noise_type"],
                    "correct_type_detection": int(rec["detected_noise_type"] == n_cfg["type"]),
                    "recommended_cfg": f"{rec['recommended_filter']}_{rec['recommended_kernel']}x{rec['recommended_kernel']}",
                    "oracle_best_cfg": oracle_best_cfg,
                    "oracle_best_psnr": round(oracle_best_psnr, 2),
                    "psnr_gap_to_oracle": round(oracle_best_psnr - rec_m["psnr_filtered"], 2),
                    "impulse_ratio": rec["features"]["impulse_ratio"],
                    "unchanged_ratio": rec["features"]["unchanged_ratio"],
                    "est_sigma": rec["features"]["est_sigma"],
                    **rec_m,
                }
            )

    df_real_full = pd.DataFrame(real_rows)
    df_real_rec = pd.DataFrame(real_rec_rows)
    df_real_full.to_csv(os.path.join(tables_dir, "real_holdout_full.csv"), index=False, encoding="utf-8-sig")
    df_real_rec.to_csv(os.path.join(tables_dir, "real_holdout_recommender.csv"), index=False, encoding="utf-8-sig")

    df_real_summary = (
        df_real_full.groupby(["noise_id", "noise_type", "noise_short", "filter_type", "kernel_size"], as_index=False)
        .agg(
            psnr_noisy_mean=("psnr_noisy", "mean"),
            psnr_filtered_mean=("psnr_filtered", "mean"),
            psnr_filtered_std=("psnr_filtered", "std"),
            ssim_filtered_mean=("ssim_filtered", "mean"),
            epi_filtered_mean=("epi_filtered", "mean"),
            sharpness_ratio_mean=("sharpness_ratio", "mean"),
            canny_f1_mean=("canny_f1_filtered", "mean"),
            time_ms_mean=("time_ms", "mean"),
        )
        .round(4)
    )
    df_real_summary.to_csv(os.path.join(tables_dir, "real_holdout_summary.csv"), index=False, encoding="utf-8-sig")

    # Failure-case analysis on unseen real images
    misclassified = df_real_rec[df_real_rec["correct_type_detection"] == 0]
    worst_gap = df_real_rec.sort_values("psnr_gap_to_oracle", ascending=False).head(5)

    real_pure = df_real_rec[df_real_rec["true_noise_type"] != "mixed"]
    sot = {
        "curated_benchmark": {
            "n_images": int(len(df_meta)),
            "n_runs": int(len(df_full)),
            "recommender_accuracy_pct": round(float(df_rec["correct_type_detection"].mean() * 100.0), 2),
            "best_per_noise": df_best[
                [
                    "noise_id",
                    "filter_type",
                    "kernel_size",
                    "psnr_noisy_mean",
                    "psnr_filtered_mean",
                    "psnr_filtered_std",
                    "ssim_filtered_mean",
                    "epi_filtered_mean",
                    "sharpness_ratio_mean",
                    "canny_f1_mean",
                    "time_ms_mean",
                ]
            ].to_dict(orient="records"),
        },
        "real_holdout_benchmark": {
            "n_images": int(len(df_real_meta)),
            "n_runs": int(len(df_real_full)),
            "recommender_total_evals": int(len(df_real_rec)),
            "recommender_pure_noise_accuracy_pct": round(float(real_pure["correct_type_detection"].mean() * 100.0), 2),
            "recommender_all_7_configs_accuracy_pct": round(float(df_real_rec["correct_type_detection"].mean() * 100.0), 2),
            "mean_psnr_gap_to_oracle_db": round(float(df_real_rec["psnr_gap_to_oracle"].mean()), 2),
            "median_psnr_gap_to_oracle_db": round(float(df_real_rec["psnr_gap_to_oracle"].median()), 2),
            "misclassified_count": int(len(misclassified)),
            "misclassified_breakdown": (
                misclassified.groupby(["true_noise_id", "detected_noise_type"]).size().reset_index(name="count").to_dict(orient="records")
                if len(misclassified) > 0
                else []
            ),
            "top5_worst_oracle_gaps": worst_gap[
                [
                    "image_id",
                    "domain",
                    "true_noise_id",
                    "detected_noise_type",
                    "recommended_cfg",
                    "oracle_best_cfg",
                    "psnr_filtered",
                    "oracle_best_psnr",
                    "psnr_gap_to_oracle",
                    "canny_f1_filtered",
                ]
            ].to_dict(orient="records"),
        },
        "runtime_seconds": round(time.perf_counter() - t_start, 2),
    }

    with open(os.path.join(tables_dir, "benchmark_sot.json"), "w", encoding="utf-8") as f:
        json.dump(sot, f, ensure_ascii=False, indent=2)

    # Step 4: Generate publication-grade figures
    print("\n[4/5] Generating figures in outputs/figures/...")
    sample_img = cv2.imread(_resolve_path(df_meta.iloc[0]["filepath"]), cv2.IMREAD_GRAYSCALE)
    plot_dataset_gallery_40(df_meta, os.path.join(fig_dir, "fig01_dataset_gallery.png"))
    plot_noise_levels_overview(sample_img, os.path.join(fig_dir, "fig02_noise_levels_overview.png"))
    plot_noise_histogram_and_zoom(sample_img, os.path.join(fig_dir, "fig03_noise_histogram_and_roi_zoom.png"))
    plot_filters_visual_comparison(sample_img, os.path.join(fig_dir, "fig04_filters_comparison_visual.png"))
    plot_kernel_size_tradeoff_visual(sample_img, os.path.join(fig_dir, "fig05_kernel_size_tradeoff_visual.png"))
    plot_psnr_ssim_benchmark_bars(df_summary, os.path.join(fig_dir, "fig06_psnr_ssim_by_noise_and_filter.png"))
    plot_kernel_size_quantitative_curves(df_summary, os.path.join(fig_dir, "fig07_kernel_size_quantitative_curves.png"))
    plot_processing_time_comparison(df_summary, os.path.join(fig_dir, "fig08_processing_time_comparison.png"))
    plot_category_heatmap(df_full, os.path.join(fig_dir, "fig09_category_heatmap_psnr.png"))
    plot_demo_recommendation_snapshot(sample_img, os.path.join(fig_dir, "fig10_demo_dashboard_snapshot.png"))
    plot_real_holdout_summary(
        df_real_meta,
        df_real_summary,
        df_real_rec,
        os.path.join(fig_dir, "fig11_real_holdout_and_failures.png"),
    )

    print("\n[5/5] SUMMARY")
    print("-" * 78)
    print(
        f"Curated (40 imgs, 2,880 runs): Recommender Acc = {sot['curated_benchmark']['recommender_accuracy_pct']}%"
    )
    print(
        f"Real Hold-out (15 imgs, 1,260 runs): Pure-Noise Acc = {sot['real_holdout_benchmark']['recommender_pure_noise_accuracy_pct']}% | "
        f"All-7 (incl. Mixed) Acc = {sot['real_holdout_benchmark']['recommender_all_7_configs_accuracy_pct']}% | "
        f"Mean PSNR gap to Oracle = {sot['real_holdout_benchmark']['mean_psnr_gap_to_oracle_db']} dB"
    )
    print(f"Completed in {time.perf_counter() - t_start:.2f}s")
    return sot


if __name__ == "__main__":
    run_all_experiments()
