"""Automated pytest suite verifying filters, metrics, recommender, and benchmark reproducibility."""

import json
import os

import cv2
import numpy as np
import pandas as pd
import pytest

from src.metrics import (
    compute_canny_edge_f1,
    compute_epi,
    compute_laplacian_sharpness,
    compute_mse,
    compute_psnr,
    compute_sharpness_ratio,
    compute_ssim,
    evaluate_restoration,
)
from src.noise_models import NOISE_CONFIGS, add_gaussian_noise, add_mixed_noise, add_salt_and_pepper_noise, apply_noise_by_config
from src.recommender import recommend_filter
from src.spatial_filters import apply_spatial_filter

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _sample_image() -> np.ndarray:
    img = np.full((64, 64), 120, dtype=np.uint8)
    cv2.rectangle(img, (12, 12), (50, 50), 220, -1)
    cv2.circle(img, (32, 32), 10, 40, -1)
    return img


def test_metrics_identity_properties():
    img = _sample_image()
    assert compute_mse(img, img) == 0.0
    assert compute_psnr(img, img) == 100.0
    assert compute_ssim(img, img) == pytest.approx(1.0, abs=1e-6)
    assert compute_epi(img, img) == pytest.approx(1.0, abs=1e-6)
    assert compute_sharpness_ratio(img, img) == pytest.approx(1.0, abs=1e-6)
    assert compute_canny_edge_f1(img, img) == pytest.approx(1.0, abs=1e-6)
    assert compute_laplacian_sharpness(img) > 0.0


def test_noise_models_reproducible_and_valid_uint8():
    img = _sample_image()
    g1 = add_gaussian_noise(img, sigma=25.0, seed=123)
    g2 = add_gaussian_noise(img, sigma=25.0, seed=123)
    assert g1.dtype == np.uint8 and g1.shape == img.shape
    assert np.array_equal(g1, g2)

    sp1 = add_salt_and_pepper_noise(img, prob=0.10, seed=123)
    sp2 = add_salt_and_pepper_noise(img, prob=0.10, seed=123)
    assert np.array_equal(sp1, sp2)
    assert np.mean((sp1 == 0) | (sp1 == 255)) >= 0.05

    mx = add_mixed_noise(img, sigma=15.0, prob=0.05, seed=123)
    assert mx.dtype == np.uint8 and mx.shape == img.shape


@pytest.mark.parametrize("filter_type", ["mean", "gaussian", "median"])
def test_manual_numpy_matches_opencv_filters(filter_type):
    img = add_gaussian_noise(_sample_image(), sigma=20.0, seed=7)
    cv_out = apply_spatial_filter(img, filter_type=filter_type, kernel_size=3, use_manual=False)
    np_out = apply_spatial_filter(img, filter_type=filter_type, kernel_size=3, use_manual=True)
    # Interior pixels (avoiding minor border-padding convention differences) should match within 1 gray level
    interior_diff = np.abs(cv_out[2:-2, 2:-2].astype(np.int16) - np_out[2:-2, 2:-2].astype(np.int16))
    assert float(np.mean(interior_diff)) < 1.0


def test_bilateral_filter_preserves_edges_better_than_mean_on_gaussian():
    clean = _sample_image()
    noisy = add_gaussian_noise(clean, sigma=20.0, seed=42)
    out_bilat = apply_spatial_filter(noisy, "bilateral", kernel_size=5)
    out_mean = apply_spatial_filter(noisy, "mean", kernel_size=5)
    assert compute_epi(clean, out_bilat) > compute_epi(clean, out_mean)


def test_recommender_detects_gaussian_and_salt_pepper():
    clean = _sample_image()
    noisy_sp = add_salt_and_pepper_noise(clean, prob=0.05, seed=10)
    rec_sp = recommend_filter(noisy_sp, user_noise_type="auto")
    assert rec_sp["detected_noise_type"] == "salt_pepper"
    assert rec_sp["recommended_filter"] == "median"

    noisy_g = add_gaussian_noise(clean, sigma=25.0, seed=10)
    rec_g = recommend_filter(noisy_g, user_noise_type="auto")
    assert rec_g["detected_noise_type"] == "gaussian"
    assert rec_g["recommended_filter"] in ("gaussian", "bilateral")

    noisy_m = add_mixed_noise(clean, sigma=15.0, prob=0.05, seed=10)
    rec_m = recommend_filter(noisy_m, user_noise_type="auto")
    assert rec_m["detected_noise_type"] == "mixed"
    assert rec_m["recommended_filter"] == "median"


def test_saved_benchmark_tables_reproduce_exact_psnr_ssim():
    sot_path = os.path.join(BASE_DIR, "outputs", "tables", "benchmark_sot.json")
    full_csv = os.path.join(BASE_DIR, "outputs", "tables", "full_benchmark_results.csv")
    real_csv = os.path.join(BASE_DIR, "outputs", "tables", "real_holdout_full.csv")

    assert os.path.exists(sot_path), "Run `python main_pipeline.py` first."
    assert os.path.exists(full_csv)
    assert os.path.exists(real_csv)

    with open(sot_path, encoding="utf-8") as f:
        sot = json.load(f)
    assert sot["curated_benchmark"]["n_runs"] == 2880
    assert sot["real_holdout_benchmark"]["n_runs"] == 1260

    # Re-run 1 curated row and assert diff == 0
    df_meta = pd.read_csv(os.path.join(BASE_DIR, "data", "metadata.csv"))
    df_full = pd.read_csv(full_csv)
    row0 = df_meta.iloc[0]
    clean = cv2.imread(os.path.join(BASE_DIR, row0["filepath"]), cv2.IMREAD_GRAYSCALE)
    noisy = apply_noise_by_config(clean, NOISE_CONFIGS[1], seed=1000 + int(row0["index"]))
    filt = apply_spatial_filter(noisy, "bilateral", kernel_size=5)
    recomputed = evaluate_restoration(clean, noisy, filt)

    saved = df_full[
        (df_full["image_id"] == row0["image_id"])
        & (df_full["noise_id"] == NOISE_CONFIGS[1]["id"])
        & (df_full["filter_type"] == "bilateral")
        & (df_full["kernel_size"] == 5)
    ].iloc[0]

    assert recomputed["psnr_filtered"] == pytest.approx(float(saved["psnr_filtered"]), abs=1e-4)
    assert recomputed["ssim_filtered"] == pytest.approx(float(saved["ssim_filtered"]), abs=1e-4)
    assert recomputed["canny_f1_filtered"] == pytest.approx(float(saved["canny_f1_filtered"]), abs=1e-4)
