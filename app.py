#!/usr/bin/env python3
"""Interactive Streamlit App — Spatial Image Denoising & Filter Recommender.

Run:
    streamlit run app.py
"""

import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.metrics import evaluate_restoration
from src.noise_models import add_gaussian_noise, add_mixed_noise, add_salt_and_pepper_noise
from src.recommender import recommend_filter
from src.spatial_filters import FILTER_SPECS, KERNEL_SIZES, apply_filter_timed

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _resolve_path(fp: str) -> str:
    return fp if os.path.isabs(fp) else os.path.join(BASE_DIR, fp)


st.set_page_config(
    page_title="Spatial Image Denoising & Filter Recommender",
    page_icon="🖼️",
    layout="wide",
)

st.title("🖼️ Spatial Image Denoising & Rule-Based Filter Recommender")
st.markdown(
    "Interactive benchmark for **Mean, Gaussian, Median, and Bilateral** spatial filters (`3×3`, `5×5`, `7×7`) "
    "with blind noise detection, ROI/Histogram inspection, **PSNR / SSIM / EPI / Laplacian Sharpness / Canny Edge F1**, "
    "and both **Real Photographic Hold-out** & **Curated 40-Image** test suites."
)

real_meta_path = os.path.join(BASE_DIR, "data", "real_holdout_metadata.csv")
curated_meta_path = os.path.join(BASE_DIR, "data", "metadata.csv")
df_real = pd.read_csv(real_meta_path) if os.path.exists(real_meta_path) else pd.DataFrame()
df_curated = pd.read_csv(curated_meta_path) if os.path.exists(curated_meta_path) else pd.DataFrame()

st.sidebar.header("1. Input Image")
input_mode = st.sidebar.radio(
    "Image Source:",
    [
        "Real Photographic Hold-out (15 images)",
        "Curated Benchmark (40 images, 5 categories)",
        "Upload Custom Image",
    ],
)

clean_img = None
img_label = ""

if input_mode.startswith("Real") and not df_real.empty:
    options = [f"{r['image_id']} ({r['domain']}) — {r['description']}" for _, r in df_real.iterrows()]
    sel = st.sidebar.selectbox("Select real image:", options)
    sel_id = sel.split(" ")[0]
    row = df_real[df_real["image_id"] == sel_id].iloc[0]
    clean_img = cv2.imread(_resolve_path(row["filepath"]), cv2.IMREAD_GRAYSCALE)
    img_label = f"{row['image_id']} ({row['domain']}): {row['description']}"
elif input_mode.startswith("Curated") and not df_curated.empty:
    cat_names = df_curated["category_name"].unique().tolist()
    selected_cat = st.sidebar.selectbox("Category:", cat_names)
    sub = df_curated[df_curated["category_name"] == selected_cat]
    options = [f"{r['image_id']} — {r['description']}" for _, r in sub.iterrows()]
    sel = st.sidebar.selectbox("Select image:", options)
    sel_id = sel.split(" — ")[0]
    row = sub[sub["image_id"] == sel_id].iloc[0]
    clean_img = cv2.imread(_resolve_path(row["filepath"]), cv2.IMREAD_GRAYSCALE)
    img_label = f"{row['image_id']} ({row['category_name']}): {row['description']}"
else:
    uploaded = st.sidebar.file_uploader("Upload image (PNG, JPG, BMP):", type=["png", "jpg", "jpeg", "bmp"])
    if uploaded is not None:
        raw = cv2.imdecode(np.asarray(bytearray(uploaded.read()), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if raw is not None:
            clean_img = cv2.resize(raw, (256, 256))
            img_label = f"Uploaded: {uploaded.name} (256×256)"

if clean_img is None:
    if not df_real.empty:
        row = df_real.iloc[0]
        clean_img = cv2.imread(_resolve_path(row["filepath"]), cv2.IMREAD_GRAYSCALE)
        img_label = f"{row['image_id']} ({row['domain']})"
    else:
        st.error("Run `python main_pipeline.py` first to generate the benchmark images.")
        st.stop()

st.sidebar.markdown("---")
st.sidebar.header("2. Noise Simulation")
noise_choice = st.sidebar.selectbox(
    "Noise Model:",
    ["Gaussian (AWGN)", "Salt & Pepper (Impulse)", "Mixed (Gaussian + S&P)"],
)
seed_val = int(st.sidebar.number_input("Random Seed:", min_value=1, max_value=9999, value=42))

if noise_choice.startswith("Gaussian"):
    sigma_val = st.sidebar.slider("Gaussian σ:", 5.0, 75.0, 25.0, 5.0)
    noisy_img = add_gaussian_noise(clean_img, sigma=sigma_val, seed=seed_val)
    noise_desc = f"Gaussian (σ={sigma_val:.0f})"
    user_hint = "gaussian"
elif noise_choice.startswith("Salt"):
    prob_pct = st.sidebar.slider("Impulse Density (%):", 1, 30, 5, 1)
    noisy_img = add_salt_and_pepper_noise(clean_img, prob=prob_pct / 100.0, seed=seed_val)
    noise_desc = f"Salt & Pepper (p={prob_pct}%)"
    user_hint = "salt_pepper"
else:
    sigma_val = st.sidebar.slider("Gaussian σ:", 5.0, 50.0, 15.0, 5.0)
    prob_pct = st.sidebar.slider("Impulse Density (%):", 1, 20, 3, 1)
    noisy_img = add_mixed_noise(clean_img, sigma=sigma_val, prob=prob_pct / 100.0, seed=seed_val)
    noise_desc = f"Mixed (σ={sigma_val:.0f}, p={prob_pct}%)"
    user_hint = "mixed"

rec_mode = st.sidebar.radio("Recommendation Mode:", ["Blind Auto-Detection", "Use Selected Noise Type"])
rec_result = recommend_filter(noisy_img, user_noise_type="auto" if rec_mode.startswith("Blind") else user_hint)

st.sidebar.markdown("---")
st.sidebar.header("3. Spatial Filter Selection")
use_rec = st.sidebar.checkbox("Apply Recommended Filter & Kernel", value=True)
id_to_name = {spec["id"]: spec["name"] for spec in FILTER_SPECS}
name_to_id = {spec["name"]: spec["id"] for spec in FILTER_SPECS}

if use_rec:
    selected_filter_id = rec_result["recommended_filter"]
    selected_kernel = int(rec_result["recommended_kernel"])
    st.sidebar.success(f"Recommended: **{id_to_name[selected_filter_id]}** ({selected_kernel}×{selected_kernel})")
else:
    chosen_name = st.sidebar.selectbox("Filter:", list(name_to_id.keys()))
    selected_filter_id = name_to_id[chosen_name]
    selected_kernel = st.sidebar.selectbox("Kernel Size:", KERNEL_SIZES, index=0)

use_manual = st.sidebar.checkbox("Use Pure NumPy Reference Implementation", value=False)

filtered_img, elapsed_ms = apply_filter_timed(
    noisy_img, selected_filter_id, selected_kernel, use_manual=use_manual, repeats=3
)
eval_sel = evaluate_restoration(clean_img, noisy_img, filtered_img, elapsed_ms)

tab1, tab2, tab3 = st.tabs([
    "🔍 1. Denoising, Recommendation & Metrics",
    "📊 2. Histogram & Local ROI Zoom",
    "📈 3. Full Benchmark & Real Hold-out Results",
])

with tab1:
    st.subheader(f"Active Image: {img_label}")
    feats = rec_result["features"]
    c_info, c_rec = st.columns([1.15, 2.0])
    with c_info:
        st.info(
            f"**Blind Statistical Features:**\n"
            f"- Impulse Ratio (0/255 outliers): **{feats['impulse_ratio']*100:.2f}%**\n"
            f"- Unchanged Ratio (|I−Med3|≤2): **{feats['unchanged_ratio']*100:.1f}%**\n"
            f"- Estimated σ̂ (Laplacian MAD): **{feats['est_sigma']:.2f}**\n"
            f"- Sobel Edge Density: **{feats['edge_density']*100:.2f}%**\n"
            f"- Diagnosis: **{rec_result['detected_noise_type']}** ({rec_result['detected_severity']})"
        )
    with c_rec:
        st.success(
            f"**Rule-Based Recommendation:** `{rec_result['recommended_filter'].upper()}` "
            f"(`{rec_result['recommended_kernel']}×{rec_result['recommended_kernel']}`)\n\n"
            f"- **Alternative:** {rec_result['alternative_option']}\n"
            f"- **Rationale:** {rec_result['reasoning']}"
        )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.image(clean_img, caption="1. Clean Reference", use_container_width=True, clamp=True)
        st.metric("PSNR / SSIM", "∞ dB / 1.000")
    with c2:
        st.image(noisy_img, caption=f"2. Noisy: {noise_desc}", use_container_width=True, clamp=True)
        st.metric("Noisy PSNR / SSIM", f"{eval_sel['psnr_noisy']:.2f} dB / {eval_sel['ssim_noisy']:.3f}")
    with c3:
        st.image(
            filtered_img,
            caption=f"3. Filtered: {selected_filter_id.upper()} ({selected_kernel}×{selected_kernel})",
            use_container_width=True,
            clamp=True,
        )
        st.metric(
            "Filtered PSNR / SSIM",
            f"{eval_sel['psnr_filtered']:.2f} dB / {eval_sel['ssim_filtered']:.3f}",
            delta=f"{eval_sel['delta_psnr']:+.2f} dB | {eval_sel['delta_ssim']:+.3f} SSIM",
        )
    with c4:
        residual = np.abs(noisy_img.astype(np.int16) - filtered_img.astype(np.int16)).astype(np.uint8)
        st.image(np.clip(residual * 3, 0, 255).astype(np.uint8), caption="4. Removed Residual (×3)", use_container_width=True, clamp=True)
        st.metric(
            "Canny F1 / Sharpness Ratio",
            f"{eval_sel['canny_f1_filtered']:.3f} / {eval_sel['sharpness_ratio']:.2f}×",
            delta=f"EPI={eval_sel['epi_filtered']:.3f} | {eval_sel['time_ms']:.2f} ms",
        )

    st.markdown("---")
    st.subheader("All 12 Filter × Kernel Configurations on Current Image")
    comp_rows = []
    for f_spec in FILTER_SPECS:
        for k in KERNEL_SIZES:
            f_img, t_ms = apply_filter_timed(noisy_img, f_spec["id"], k, repeats=2)
            m = evaluate_restoration(clean_img, noisy_img, f_img, t_ms)
            comp_rows.append(
                {
                    "Filter": f_spec["short_name"],
                    "Kernel": f"{k}×{k}",
                    "PSNR (dB)": m["psnr_filtered"],
                    "ΔPSNR (dB)": m["delta_psnr"],
                    "SSIM": m["ssim_filtered"],
                    "EPI": m["epi_filtered"],
                    "Canny F1": m["canny_f1_filtered"],
                    "Sharpness Ratio": m["sharpness_ratio"],
                    "Time (ms)": m["time_ms"],
                }
            )
    st.dataframe(pd.DataFrame(comp_rows).sort_values("PSNR (dB)", ascending=False), use_container_width=True, hide_index=True)

with tab2:
    st.subheader("Grayscale Histogram & Local ROI Zoom")
    cz1, cz2, cz3 = st.columns(3)
    roi_x = cz1.slider("ROI x0:", 0, 180, 90, 5)
    roi_y = cz2.slider("ROI y0:", 0, 180, 60, 5)
    roi_w = cz3.slider("ROI size (px):", 40, 100, 70, 10)

    fig_roi, axes = plt.subplots(2, 3, figsize=(13.5, 7.0), dpi=150)
    panels = [
        ("Clean Reference", clean_img, "#1f77b4"),
        (f"Noisy ({noise_desc})", noisy_img, "#d62728"),
        (f"Filtered ({selected_filter_id.upper()} {selected_kernel}×{selected_kernel})", filtered_img, "#2ca02c"),
    ]
    for idx_p, (title, img_p, col_p) in enumerate(panels):
        axes[0, idx_p].imshow(img_p[roi_y : roi_y + roi_w, roi_x : roi_x + roi_w], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        axes[0, idx_p].set_title(f"ROI — {title}", fontsize=9.5, fontweight="bold")
        axes[0, idx_p].set_xticks([])
        axes[0, idx_p].set_yticks([])

        hist = cv2.calcHist([img_p], [0], None, [256], [0, 256]).ravel()
        axes[1, idx_p].bar(np.arange(256), (hist / img_p.size) * 100.0, width=1.0, color=col_p, alpha=0.85)
        axes[1, idx_p].set_xlim(-5, 260)
        axes[1, idx_p].set_title(f"Histogram (μ={np.mean(img_p):.1f}, σ={np.std(img_p):.1f})", fontsize=9.5)
        axes[1, idx_p].set_xlabel("Intensity (0–255)")
        axes[1, idx_p].set_ylabel("Pixels (%)")
        axes[1, idx_p].grid(True, linestyle="--", alpha=0.35)
    plt.tight_layout()
    st.pyplot(fig_roi)

with tab3:
    st.subheader("Benchmark Summary Tables (Curated 40-Image + Unseen Real 15-Image Hold-out)")
    real_sum_csv = os.path.join(BASE_DIR, "outputs", "tables", "real_holdout_summary.csv")
    best_csv = os.path.join(BASE_DIR, "outputs", "tables", "best_filter_per_noise.csv")
    if os.path.exists(best_csv):
        st.markdown("#### Curated 40-Image Best Filter per Noise Level")
        st.dataframe(pd.read_csv(best_csv), use_container_width=True, hide_index=True)
    if os.path.exists(real_sum_csv):
        st.markdown("#### Unseen Real Hold-out (15 Images × 7 Noise Levels)")
        st.dataframe(pd.read_csv(real_sum_csv), use_container_width=True, hide_index=True)

st.markdown("---")
st.caption("Spatial Image Denoising & Filter Recommender • Author: Nguyen Dinh Khoi")
