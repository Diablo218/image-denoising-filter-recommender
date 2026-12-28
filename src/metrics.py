"""Objective image quality & edge/sharpness preservation metrics.

Includes:
- MSE (Mean Squared Error)
- PSNR (Peak Signal-to-Noise Ratio, dB)
- SSIM (Structural Similarity Index, Wang et al., 2004)
- EPI (Laplacian Edge Preservation Index)
- Laplacian Variance Sharpness & Retention Ratio
- Canny Edge Preservation F1 Score
"""

from __future__ import annotations

import cv2
import numpy as np


def compute_mse(clean_img: np.ndarray, test_img: np.ndarray) -> float:
    diff = clean_img.astype(np.float64) - test_img.astype(np.float64)
    return float(np.mean(diff**2))


def compute_psnr(clean_img: np.ndarray, test_img: np.ndarray, max_val: float = 255.0) -> float:
    mse = compute_mse(clean_img, test_img)
    if mse < 1e-10:
        return 100.0
    return float(10.0 * np.log10((max_val**2) / mse))


def compute_ssim(
    clean_img: np.ndarray,
    test_img: np.ndarray,
    window_size: int = 11,
    sigma: float = 1.5,
    max_val: float = 255.0,
) -> float:
    c1 = (0.01 * max_val) ** 2
    c2 = (0.03 * max_val) ** 2

    img1 = clean_img.astype(np.float64)
    img2 = test_img.astype(np.float64)

    mu1 = cv2.GaussianBlur(img1, (window_size, window_size), sigma)
    mu2 = cv2.GaussianBlur(img2, (window_size, window_size), sigma)

    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = cv2.GaussianBlur(img1 * img1, (window_size, window_size), sigma) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(img2 * img2, (window_size, window_size), sigma) - mu2_sq
    sigma12 = cv2.GaussianBlur(img1 * img2, (window_size, window_size), sigma) - mu1_mu2

    numerator = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    denominator = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)

    ssim_map = numerator / np.maximum(denominator, 1e-12)
    return float(np.mean(ssim_map))


def compute_epi(clean_img: np.ndarray, test_img: np.ndarray) -> float:
    """Laplacian-based Edge Preservation Index (closer to 1.0 is better)."""
    lap1 = cv2.Laplacian(clean_img.astype(np.float64), cv2.CV_64F, ksize=3)
    lap2 = cv2.Laplacian(test_img.astype(np.float64), cv2.CV_64F, ksize=3)

    d1 = lap1 - np.mean(lap1)
    d2 = lap2 - np.mean(lap2)

    num = np.sum(d1 * d2)
    den = np.sqrt(np.sum(d1**2) * np.sum(d2**2))
    if den < 1e-10:
        return 0.0
    return float(np.clip(num / den, 0.0, 1.0))


def compute_laplacian_sharpness(image: np.ndarray) -> float:
    """Variance of the 3x3 Laplacian response (classic focus / sharpness measure)."""
    lap = cv2.Laplacian(image.astype(np.float64), cv2.CV_64F, ksize=3)
    return float(np.var(lap))


def compute_sharpness_ratio(clean_img: np.ndarray, test_img: np.ndarray) -> float:
    """Ratio of filtered Laplacian variance to clean reference variance (1.0 = matched sharpness)."""
    ref_var = compute_laplacian_sharpness(clean_img)
    test_var = compute_laplacian_sharpness(test_img)
    if ref_var < 1e-8:
        return 1.0 if test_var < 1e-8 else 0.0
    return float(test_var / ref_var)


def compute_canny_edge_f1(
    clean_img: np.ndarray,
    test_img: np.ndarray,
    low_thresh: int = 50,
    high_thresh: int = 150,
) -> float:
    """F1 overlap score between Canny edge maps of clean reference and denoised output."""
    edges_clean = cv2.Canny(clean_img, low_thresh, high_thresh) > 0
    edges_test = cv2.Canny(test_img, low_thresh, high_thresh) > 0

    n_clean = int(np.sum(edges_clean))
    n_test = int(np.sum(edges_test))
    if n_clean == 0 and n_test == 0:
        return 1.0
    if n_clean == 0 or n_test == 0:
        return 0.0

    tp = int(np.sum(edges_clean & edges_test))
    precision = tp / n_test
    recall = tp / n_clean
    if precision + recall == 0.0:
        return 0.0
    return float(2.0 * precision * recall / (precision + recall))


def evaluate_restoration(
    clean_img: np.ndarray,
    noisy_img: np.ndarray,
    filtered_img: np.ndarray,
    elapsed_ms: float = 0.0,
) -> dict:
    """Compute complete restoration quality, edge/sharpness preservation, and latency metrics."""
    mse_noisy = compute_mse(clean_img, noisy_img)
    psnr_noisy = compute_psnr(clean_img, noisy_img)
    ssim_noisy = compute_ssim(clean_img, noisy_img)
    canny_noisy = compute_canny_edge_f1(clean_img, noisy_img)

    mse_filt = compute_mse(clean_img, filtered_img)
    psnr_filt = compute_psnr(clean_img, filtered_img)
    ssim_filt = compute_ssim(clean_img, filtered_img)
    epi_filt = compute_epi(clean_img, filtered_img)
    lap_clean = compute_laplacian_sharpness(clean_img)
    lap_filt = compute_laplacian_sharpness(filtered_img)
    sharp_ratio = compute_sharpness_ratio(clean_img, filtered_img)
    canny_filt = compute_canny_edge_f1(clean_img, filtered_img)

    return {
        "mse_noisy": round(mse_noisy, 2),
        "psnr_noisy": round(psnr_noisy, 2),
        "ssim_noisy": round(ssim_noisy, 4),
        "canny_f1_noisy": round(canny_noisy, 4),
        "mse_filtered": round(mse_filt, 2),
        "psnr_filtered": round(psnr_filt, 2),
        "ssim_filtered": round(ssim_filt, 4),
        "delta_psnr": round(psnr_filt - psnr_noisy, 2),
        "delta_ssim": round(ssim_filt - ssim_noisy, 4),
        "epi_filtered": round(epi_filt, 4),
        "laplacian_var_clean": round(lap_clean, 2),
        "laplacian_var_filtered": round(lap_filt, 2),
        "sharpness_ratio": round(sharp_ratio, 4),
        "canny_f1_filtered": round(canny_filt, 4),
        "delta_canny_f1": round(canny_filt - canny_noisy, 4),
        "time_ms": round(elapsed_ms, 3),
    }
