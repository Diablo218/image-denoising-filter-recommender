"""
Mô-đun trực quan hóa dữ liệu và xuất các biểu đồ phân tích chất lượng cao (300 DPI)
phục vụ báo cáo tiểu luận và minh họa thực nghiệm.
"""

import os
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from src.noise_models import add_gaussian_noise, add_salt_and_pepper_noise
from src.spatial_filters import apply_spatial_filter
from src.metrics import compute_psnr, compute_ssim, compute_epi
from src.recommender import recommend_filter


plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Liberation Sans"]
plt.rcParams["axes.unicode_minus"] = False


def plot_dataset_gallery_40(df_meta: pd.DataFrame, out_path: str) -> None:
    """
    Hình 1: Trưng bày toàn bộ 40 ảnh sạch thuộc 5 nhóm nội dung (5 hàng x 8 cột).
    """
    fig, axes = plt.subplots(5, 8, figsize=(16, 10.5), dpi=250)
    fig.suptitle(
        "BỘ DỮ LIỆU 40 ẢNH SẠCH ĐA NỘI DUNG (5 NHÓM × 8 ẢNH)",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )

    categories = df_meta["category_code"].unique()
    short_cat_labels = {
        "geometric": "Hình học &\nBiên sắc nét",
        "natural": "Phong cảnh &\nChuyển sắc",
        "text_chart": "Văn bản &\nBiểu đồ nét mảnh",
        "texture": "Kết cấu &\nHoa văn",
        "medical_bio": "Y sinh &\nVi cấu trúc",
    }
    for row_idx, cat_code in enumerate(categories):
        sub_df = df_meta[df_meta["category_code"] == cat_code].sort_values("index")
        cat_name = short_cat_labels.get(cat_code, sub_df.iloc[0]["category_name"])
        for col_idx, (_, row) in enumerate(sub_df.iterrows()):
            ax = axes[row_idx, col_idx]
            raw_fp = row["filepath"]
            resolved_fp = (
                raw_fp
                if os.path.isabs(raw_fp)
                else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), raw_fp)
            )
            img = cv2.imread(resolved_fp, cv2.IMREAD_GRAYSCALE)
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
            ax.set_title(f"{row['image_id']} (ED={row['edge_density']:.2f})", fontsize=7.5)
            ax.set_xticks([])
            ax.set_yticks([])
            if col_idx == 0:
                ax.set_ylabel(
                    cat_name,
                    fontsize=9.0,
                    fontweight="bold",
                    rotation=90,
                    labelpad=8,
                )

    plt.tight_layout(rect=[0, 0, 1, 0.955])
    plt.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def plot_noise_levels_overview(sample_img: np.ndarray, out_path: str) -> None:
    """
    Hình 2: Minh họa ảnh sạch và các phiên bản nhiễu Gaussian (sigma=10, 25, 50)
    cùng nhiễu Salt-and-Pepper (p=2%, 5%, 15%).
    """
    fig, axes = plt.subplots(2, 4, figsize=(14, 7.2), dpi=250)
    fig.suptitle(
        "MINH HỌA CÁC MỨC ĐỘ NHIỄU GAUSSIAN VÀ NHIỄU XUNG SALT-AND-PEPPER",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    # Hàng 1: Ảnh sạch + 3 mức Gaussian
    axes[0, 0].imshow(sample_img, cmap="gray", vmin=0, vmax=255)
    axes[0, 0].set_title("Ảnh gốc sạch (Clean)\nPSNR = ∞ | SSIM = 1.000", fontsize=9.5, fontweight="bold")

    for i, sigma in enumerate([10, 25, 50], start=1):
        noisy_g = add_gaussian_noise(sample_img, sigma=sigma, seed=42)
        psnr_v = compute_psnr(sample_img, noisy_g)
        ssim_v = compute_ssim(sample_img, noisy_g)
        axes[0, i].imshow(noisy_g, cmap="gray", vmin=0, vmax=255)
        axes[0, i].set_title(
            f"Nhiễu Gaussian (σ = {sigma})\nPSNR = {psnr_v:.2f} dB | SSIM = {ssim_v:.3f}",
            fontsize=9.5,
        )

    # Hàng 2: Ảnh sạch + 3 mức Salt-and-Pepper
    axes[1, 0].imshow(sample_img, cmap="gray", vmin=0, vmax=255)
    axes[1, 0].set_title("Ảnh gốc sạch (Tham chiếu)\nĐộ phân giải 256×256 (8-bit)", fontsize=9.5, fontweight="bold")

    for i, prob in enumerate([0.02, 0.05, 0.15], start=1):
        noisy_sp = add_salt_and_pepper_noise(sample_img, prob=prob, seed=42)
        psnr_v = compute_psnr(sample_img, noisy_sp)
        ssim_v = compute_ssim(sample_img, noisy_sp)
        axes[1, i].imshow(noisy_sp, cmap="gray", vmin=0, vmax=255)
        axes[1, i].set_title(
            f"Nhiễu Salt & Pepper (p = {int(prob*100)}%)\nPSNR = {psnr_v:.2f} dB | SSIM = {ssim_v:.3f}",
            fontsize=9.5,
        )

    for ax in axes.flat:
        ax.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def plot_noise_histogram_and_zoom(sample_img: np.ndarray, out_path: str) -> None:
    """
    Hình 3 (Yêu cầu 2): Khảo sát đặc điểm từng loại nhiễu bằng Histogram mức xám
    và ảnh phóng đại cục bộ (ROI Zoom).
    """
    noisy_gauss = add_gaussian_noise(sample_img, sigma=25.0, seed=42)
    noisy_sp = add_salt_and_pepper_noise(sample_img, prob=0.05, seed=42)
    noisy_sp_heavy = add_salt_and_pepper_noise(sample_img, prob=0.15, seed=42)

    # Vùng ROI để phóng đại cục bộ (chứa cả vùng phẳng lẫn biên cạnh sắc nét)
    y0, y1, x0, x1 = 40, 110, 130, 200

    cases = [
        ("Ảnh gốc sạch (Clean)", sample_img, "#1f77b4"),
        ("Nhiễu cộng Gaussian (σ = 25)", noisy_gauss, "#ff7f0e"),
        ("Nhiễu xung Salt & Pepper (p = 5%)", noisy_sp, "#2ca02c"),
        ("Nhiễu xung Salt & Pepper (p = 15%)", noisy_sp_heavy, "#d62728"),
    ]

    fig, axes = plt.subplots(3, 4, figsize=(15.5, 10.5), dpi=250)
    fig.suptitle(
        "KHẢO SÁT ĐẶC ĐIỂM NHIỄU BẰNG ẢNH PHÓNG ĐẠI CỤC BỘ (ROI) VÀ HISTOGRAM MỨC XÁM",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    for col, (title, img, color) in enumerate(cases):
        # Hàng 1: Ảnh toàn cục có đóng khung đỏ vùng ROI
        ax_full = axes[0, col]
        ax_full.imshow(img, cmap="gray", vmin=0, vmax=255)
        rect = Rectangle((x0, y0), x1 - x0, y1 - y0, linewidth=2.0, edgecolor="red", facecolor="none")
        ax_full.add_patch(rect)
        ax_full.set_title(title, fontsize=10, fontweight="bold")
        ax_full.axis("off")

        # Hàng 2: Ảnh phóng đại cục bộ vùng ROI
        ax_roi = axes[1, col]
        roi = img[y0:y1, x0:x1]
        ax_roi.imshow(roi, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax_roi.set_title(f"Phóng đại cục bộ ROI [{x0}:{x1}, {y0}:{y1}]", fontsize=9, color="#b22222")
        ax_roi.set_xticks([])
        ax_roi.set_yticks([])
        for spine in ax_roi.spines.values():
            spine.set_edgecolor("red")
            spine.set_linewidth(1.8)

        # Hàng 3: Histogram phân bố mức xám (0..255)
        ax_hist = axes[2, col]
        hist = cv2.calcHist([img], [0], None, [256], [0, 256]).ravel()
        hist_pct = (hist / img.size) * 100.0
        ax_hist.bar(np.arange(256), hist_pct, width=1.0, color=color, alpha=0.85)
        ax_hist.set_xlim(-5, 260)
        ax_hist.set_ylim(0, max(12.0, min(30.0, float(np.max(hist_pct)) * 1.12)))
        ax_hist.set_title(
            f"Histogram (μ={np.mean(img):.1f}, σ={np.std(img):.1f})",
            fontsize=9,
        )
        ax_hist.set_xlabel("Mức xám (0 - 255)", fontsize=8.5)
        if col == 0:
            ax_hist.set_ylabel("Tỷ lệ điểm ảnh (%)", fontsize=8.5)
        ax_hist.grid(True, linestyle="--", alpha=0.35)

        # Chú thích đỉnh xung tại 0 và 255 cho Salt & Pepper
        if "Salt & Pepper" in title:
            p0 = hist_pct[0]
            p255 = hist_pct[255]
            ax_hist.annotate(
                f"Xung đen (0): {p0:.1f}%",
                xy=(0, min(p0, 25)),
                xytext=(25, ax_hist.get_ylim()[1] * 0.78),
                arrowprops=dict(arrowstyle="->", color="black", lw=1),
                fontsize=7.5,
                fontweight="bold",
            )
            ax_hist.annotate(
                f"Xung trắng (255): {p255:.1f}%",
                xy=(255, min(p255, 25)),
                xytext=(115, ax_hist.get_ylim()[1] * 0.62),
                arrowprops=dict(arrowstyle="->", color="black", lw=1),
                fontsize=7.5,
                fontweight="bold",
            )

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def plot_filters_visual_comparison(sample_img: np.ndarray, out_path: str) -> None:
    """
    Hình 4 (Yêu cầu 3): So sánh hiệu quả của 4 bộ lọc không gian (k=3x3)
    trên nhiễu cộng Gaussian (sigma=25) và nhiễu xung Salt & Pepper (p=5%).
    """
    noisy_g = add_gaussian_noise(sample_img, sigma=25.0, seed=42)
    noisy_sp = add_salt_and_pepper_noise(sample_img, prob=0.05, seed=42)

    filters = [
        ("mean", "Lọc Trung bình (3×3)"),
        ("gaussian", "Lọc Gaussian (3×3)"),
        ("median", "Lọc Trung vị (3×3)"),
        ("bilateral", "Lọc Song phương (3×3)"),
    ]

    fig, axes = plt.subplots(2, 5, figsize=(16.5, 7.2), dpi=250)
    fig.suptitle(
        "SO SÁNH HIỆU QUẢ 4 BỘ LỌC KHÔNG GIAN (KERNEL 3×3) TRÊN NHIỄU CỘNG VÀ NHIỄU XUNG",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    for row_idx, (row_label, noisy_img) in enumerate([
        ("Nhiễu Gaussian\n(σ = 25)", noisy_g),
        ("Nhiễu Salt & Pepper\n(p = 5%)", noisy_sp),
    ]):
        ax0 = axes[row_idx, 0]
        p0 = compute_psnr(sample_img, noisy_img)
        s0 = compute_ssim(sample_img, noisy_img)
        ax0.imshow(noisy_img, cmap="gray", vmin=0, vmax=255)
        ax0.set_title(f"Ảnh đầu vào: {row_label}\nPSNR: {p0:.2f} dB | SSIM: {s0:.3f}", fontsize=9.5, fontweight="bold", color="#b22222")
        ax0.axis("off")

        for col_idx, (f_code, f_title) in enumerate(filters, start=1):
            ax = axes[row_idx, col_idx]
            filt_img = apply_spatial_filter(noisy_img, f_code, kernel_size=3)
            p_val = compute_psnr(sample_img, filt_img)
            s_val = compute_ssim(sample_img, filt_img)
            ax.imshow(filt_img, cmap="gray", vmin=0, vmax=255)
            is_best = (row_idx == 0 and f_code in ("bilateral", "gaussian")) or (row_idx == 1 and f_code == "median")
            title_color = "#006400" if is_best else "#222222"
            prefix = "★ " if is_best else ""
            ax.set_title(
                f"{prefix}{f_title}\nPSNR: {p_val:.2f} dB | SSIM: {s_val:.3f}",
                fontsize=9.5,
                fontweight="bold" if is_best else "normal",
                color=title_color,
            )
            ax.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def plot_kernel_size_tradeoff_visual(sample_img: np.ndarray, out_path: str) -> None:
    """
    Hình 5 (Yêu cầu 4): Phân tích cân bằng giữa khử nhiễu và mất chi tiết biên
    khi thay đổi kích thước kernel (3x3, 5x5, 7x7) kèm mặt cắt cường độ 1D qua biên.
    """
    noisy_g = add_gaussian_noise(sample_img, sigma=25.0, seed=42)
    fig, axes = plt.subplots(3, 4, figsize=(15.5, 10.8), dpi=250)
    fig.suptitle(
        "PHÂN TÍCH ĐÁNH ĐỔI GIỮA KHỬ NHIỄU VÀ MẤT CHI TIẾT BIÊN THEO KÍCH THƯỚC KERNEL (3×3, 5×5, 7×7)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    filter_rows = [
        ("gaussian", "Lọc Gaussian"),
        ("median", "Lọc Trung vị (Median)"),
        ("bilateral", "Lọc Song phương (Bilateral)"),
    ]

    # Dòng quét ngang y = 70 đi qua biên của hình chữ nhật và hình tròn trên ảnh clean_01
    scan_y = 70

    for r_idx, (f_code, f_name) in enumerate(filter_rows):
        profile_ax = axes[r_idx, 3]
        profile_ax.plot(
            sample_img[scan_y, 10:140],
            label="Ảnh sạch (Biên chuẩn)",
            color="black",
            linewidth=2.0,
            linestyle="--",
        )

        colors_k = {3: "#1f77b4", 5: "#ff7f0e", 7: "#d62728"}
        for c_idx, k in enumerate([3, 5, 7]):
            ax = axes[r_idx, c_idx]
            filt = apply_spatial_filter(noisy_g, f_code, kernel_size=k)
            p_val = compute_psnr(sample_img, filt)
            s_val = compute_ssim(sample_img, filt)
            e_val = compute_epi(sample_img, filt)

            ax.imshow(filt, cmap="gray", vmin=0, vmax=255)
            ax.axhline(scan_y, color=colors_k[k], linestyle=":", linewidth=1.3)
            ax.set_title(
                f"{f_name} — Kernel {k}×{k}\nPSNR={p_val:.2f}dB | SSIM={s_val:.3f} | EPI={e_val:.3f}",
                fontsize=9,
            )
            ax.axis("off")

            profile_ax.plot(
                filt[scan_y, 10:140],
                label=f"Kernel {k}×{k} (EPI={e_val:.2f})",
                color=colors_k[k],
                linewidth=1.5,
                alpha=0.9,
            )

        profile_ax.set_title(f"Mặt cắt biên 1D (y={scan_y}) — {f_name}", fontsize=9.5, fontweight="bold")
        profile_ax.set_xlabel("Tọa độ ngang x (pixel)", fontsize=8.5)
        profile_ax.set_ylabel("Cường độ xám", fontsize=8.5)
        profile_ax.set_ylim(0, 255)
        profile_ax.grid(True, linestyle="--", alpha=0.35)
        profile_ax.legend(fontsize=7.5, loc="lower right")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def plot_psnr_ssim_benchmark_bars(df_summary: pd.DataFrame, out_path: str) -> None:
    """
    Hình 6 (Yêu cầu 5): Biểu đồ so sánh PSNR và SSIM trung bình của 4 bộ lọc
    trên 6 mức nhiễu (chọn kernel tối ưu hoặc k=3x3 chuẩn).
    """
    sub = df_summary[df_summary["kernel_size"] == 3].copy()
    noise_order = ["gauss_10", "gauss_25", "gauss_50", "sp_002", "sp_005", "sp_015"]
    noise_labels = [
        "Gaussian\nσ=10",
        "Gaussian\nσ=25",
        "Gaussian\nσ=50",
        "Salt&Pepper\np=2%",
        "Salt&Pepper\np=5%",
        "Salt&Pepper\np=15%",
    ]
    filter_order = [
        ("mean", "Lọc Trung bình (Mean)", "#4c72b0"),
        ("gaussian", "Lọc Gaussian", "#dd8452"),
        ("median", "Lọc Trung vị (Median)", "#55a868"),
        ("bilateral", "Lọc Song phương (Bilateral)", "#c44e52"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.2), dpi=250)
    fig.suptitle(
        "ĐÁNH GIÁ KHÁCH QUAN PSNR & SSIM TRUNG BÌNH TRÊN 40 ẢNH THEO LOẠI NHIỄU VÀ BỘ LỌC (KERNEL 3×3)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )

    x = np.arange(len(noise_order))
    width = 0.19

    for i, (f_code, f_label, color) in enumerate(filter_order):
        f_df = sub[sub["filter_type"] == f_code].set_index("noise_id").reindex(noise_order)
        offset = (i - 1.5) * width
        bars1 = ax1.bar(
            x + offset,
            f_df["psnr_filtered_mean"],
            width,
            label=f_label,
            color=color,
            alpha=0.92,
            edgecolor="black",
            linewidth=0.5,
        )
        bars2 = ax2.bar(
            x + offset,
            f_df["ssim_filtered_mean"],
            width,
            label=f_label,
            color=color,
            alpha=0.92,
            edgecolor="black",
            linewidth=0.5,
        )
        for b in bars1:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 0.4, f"{h:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
        for b in bars2:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")

    ax1.set_title("Chỉ số PSNR trung bình (dB) — Cao hơn là tốt hơn", fontsize=11, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(noise_labels, fontsize=9)
    ax1.set_ylabel("PSNR (dB)", fontsize=10)
    ax1.set_ylim(10, 48)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8.5, loc="upper left")

    ax2.set_title("Chỉ số SSIM trung bình [0, 1] — Cao hơn là tốt hơn", fontsize=11, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(noise_labels, fontsize=9)
    ax2.set_ylabel("SSIM", fontsize=10)
    ax2.set_ylim(0.2, 1.08)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8.5, loc="lower left")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def plot_kernel_size_quantitative_curves(df_summary: pd.DataFrame, out_path: str) -> None:
    """
    Hình 7 (Yêu cầu 4 & 5): Đồ thị đường phân tích tác động của kích thước Kernel (3x3, 5x5, 7x7)
    đến PSNR, SSIM và chỉ số bảo toàn biên EPI trên nhiễu nhẹ vs nhiễu nặng.
    """
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.8), dpi=250)
    fig.suptitle(
        "ẢNH HƯỞNG CỦA KÍCH THƯỚC KERNEL (3×3, 5×5, 7×7) ĐẾN PSNR, SSIM VÀ ĐỘ BẢO TOÀN BIÊN (EPI)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    filter_styles = [
        ("mean", "Mean", "#4c72b0", "o"),
        ("gaussian", "Gaussian", "#dd8452", "s"),
        ("median", "Median", "#55a868", "^"),
        ("bilateral", "Bilateral", "#c44e52", "D"),
    ]

    scenarios = [
        ("gauss_10", "Nhiễu Gaussian Nhẹ (σ=10)"),
        ("gauss_50", "Nhiễu Gaussian Nặng (σ=50)"),
        ("sp_015", "Nhiễu Salt & Pepper Nặng (p=15%)"),
    ]

    for col_idx, (n_id, n_title) in enumerate(scenarios):
        sub = df_summary[df_summary["noise_id"] == n_id]
        ax_psnr = axes[0, col_idx]
        ax_epi = axes[1, col_idx]

        for f_code, f_name, color, marker in filter_styles:
            f_sub = sub[sub["filter_type"] == f_code].sort_values("kernel_size")
            ks = f_sub["kernel_size"].values
            ax_psnr.plot(
                ks,
                f_sub["psnr_filtered_mean"].values,
                marker=marker,
                linewidth=2.0,
                color=color,
                label=f_name,
            )
            ax_epi.plot(
                ks,
                f_sub["epi_filtered_mean"].values,
                marker=marker,
                linewidth=2.0,
                color=color,
                label=f_name,
            )

        ax_psnr.set_title(f"PSNR theo Kernel — {n_title}", fontsize=10, fontweight="bold")
        ax_psnr.set_xticks([3, 5, 7])
        ax_psnr.set_xticklabels(["3×3", "5×5", "7×7"])
        ax_psnr.set_ylabel("PSNR trung bình (dB)")
        ax_psnr.grid(True, linestyle="--", alpha=0.4)
        ax_psnr.legend(fontsize=8)

        ax_epi.set_title(f"Bảo toàn biên (EPI) — {n_title}", fontsize=10, fontweight="bold")
        ax_epi.set_xticks([3, 5, 7])
        ax_epi.set_xticklabels(["3×3", "5×5", "7×7"])
        ax_epi.set_xlabel("Kích thước Kernel")
        ax_epi.set_ylabel("Chỉ số bảo toàn biên EPI [0, 1]")
        ax_epi.grid(True, linestyle="--", alpha=0.4)
        ax_epi.legend(fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def plot_processing_time_comparison(df_summary: pd.DataFrame, out_path: str) -> None:
    """
    Hình 8 (Yêu cầu 5): So sánh thời gian xử lý trung bình (ms) theo bộ lọc và kích thước Kernel.
    """
    time_df = (
        df_summary.groupby(["filter_type", "kernel_size"], as_index=False)["time_ms_mean"]
        .mean()
    )

    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=250)
    filter_order = [
        ("mean", "Lọc Trung bình (Mean)", "#4c72b0"),
        ("gaussian", "Lọc Gaussian", "#dd8452"),
        ("median", "Lọc Trung vị (Median)", "#55a868"),
        ("bilateral", "Lọc Song phương (Bilateral)", "#c44e52"),
    ]

    x = np.arange(3)
    width = 0.19
    for i, (f_code, f_label, color) in enumerate(filter_order):
        sub = time_df[time_df["filter_type"] == f_code].sort_values("kernel_size")
        offset = (i - 1.5) * width
        bars = ax.bar(x + offset, sub["time_ms_mean"], width, label=f_label, color=color, alpha=0.9)
        for b in bars:
            h = b.get_height()
            ax.text(
                b.get_x() + b.get_width() / 2,
                h + 0.008,
                f"{h:.3f} ms",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_title(
        "SO SÁNH THỜI GIAN XỬ LÝ TRUNG BÌNH TRÊN 1 ẢNH (256×256) THEO BỘ LỌC VÀ KÍCH THƯỚC KERNEL",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(["Kernel 3×3", "Kernel 5×5", "Kernel 7×7"], fontsize=10)
    ax.set_ylabel("Thời gian thực thi trung bình (mili-giây / ảnh)", fontsize=10)
    ax.set_ylim(0, float(time_df["time_ms_mean"].max()) * 1.25)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=9.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def plot_category_heatmap(df_full: pd.DataFrame, out_path: str) -> None:
    """
    Hình 9: Heatmap hiệu quả khử nhiễu (PSNR trung bình) theo 5 Nhóm nội dung ảnh và 4 Bộ lọc (Kernel 3x3).
    """
    sub = df_full[df_full["kernel_size"] == 3].copy()
    sub["config_col"] = sub["noise_short"] + "\n+ " + sub["filter_type"].str.capitalize()

    piv = sub.pivot_table(
        index="category_name",
        columns=["noise_short", "filter_type"],
        values="psnr_filtered",
        aggfunc="mean",
    )

    fig, ax = plt.subplots(figsize=(15.5, 5.8), dpi=250)
    im = ax.imshow(piv.values, cmap="YlGnBu", aspect="auto")

    col_labels = [f"{n}\n({f.capitalize()})" for n, f in piv.columns]
    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(np.arange(len(piv.index)))
    ax.set_yticklabels(piv.index, fontsize=9.5, fontweight="bold")

    for r in range(piv.shape[0]):
        for c in range(piv.shape[1]):
            val = piv.values[r, c]
            text_color = "white" if val > 28 else "black"
            ax.text(c, r, f"{val:.1f}", ha="center", va="center", color=text_color, fontsize=7.5)

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("PSNR trung bình (dB)", fontsize=9.5)
    ax.set_title(
        "MA TRẬN NHIỆT (HEATMAP) CHỈ SỐ PSNR (dB) THEO NHÓM NỘI DUNG ẢNH VÀ PHƯƠNG PHÁP LỌC (KERNEL 3×3)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )

    plt.tight_layout()
    plt.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def plot_demo_recommendation_snapshot(sample_img: np.ndarray, out_path: str) -> None:
    """
    Hình 10 (Yêu cầu 6 & 7): Ảnh tổng hợp minh họa quy trình Demo:
    Thêm nhiễu -> Tự động trích xuất đặc trưng & Gợi ý bộ lọc -> Hiển thị ảnh trước/sau & Bảng chỉ số.
    """
    noisy_sp = add_salt_and_pepper_noise(sample_img, prob=0.05, seed=42)
    rec_sp = recommend_filter(noisy_sp, user_noise_type="auto")
    filt_sp = apply_spatial_filter(noisy_sp, rec_sp["recommended_filter"], rec_sp["recommended_kernel"])

    noisy_g = add_gaussian_noise(sample_img, sigma=25.0, seed=42)
    rec_g = recommend_filter(noisy_g, user_noise_type="auto")
    filt_g = apply_spatial_filter(noisy_g, rec_g["recommended_filter"], rec_g["recommended_kernel"])

    fig, axes = plt.subplots(2, 4, figsize=(16, 8.2), dpi=250)
    fig.suptitle(
        "MINH HỌA QUY TRÌNH DEMO: THÊM NHIỄU — LUẬT GỢI Ý BỘ LỌC TỰ ĐỘNG — SO SÁNH TRƯỚC/SAU LỌC",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    demos = [
        ("Kịch bản 1: Nhiễu xung Salt & Pepper (p=5%)", sample_img, noisy_sp, filt_sp, rec_sp),
        ("Kịch bản 2: Nhiễu cộng Gaussian (σ=25)", sample_img, noisy_g, filt_g, rec_g),
    ]

    for r_idx, (sc_title, clean, noisy, filt, rec) in enumerate(demos):
        p_n = compute_psnr(clean, noisy)
        s_n = compute_ssim(clean, noisy)
        p_f = compute_psnr(clean, filt)
        s_f = compute_ssim(clean, filt)

        axes[r_idx, 0].imshow(clean, cmap="gray", vmin=0, vmax=255)
        axes[r_idx, 0].set_title(f"{sc_title}\n[1] Ảnh gốc sạch", fontsize=9.5, fontweight="bold")
        axes[r_idx, 0].axis("off")

        axes[r_idx, 1].imshow(noisy, cmap="gray", vmin=0, vmax=255)
        axes[r_idx, 1].set_title(
            f"[2] Ảnh sau khi thêm nhiễu\nPSNR = {p_n:.2f} dB | SSIM = {s_n:.3f}",
            fontsize=9.5,
            color="#b22222",
        )
        axes[r_idx, 1].axis("off")

        axes[r_idx, 2].imshow(filt, cmap="gray", vmin=0, vmax=255)
        axes[r_idx, 2].set_title(
            f"[3] Ảnh sau lọc ({rec['recommended_filter_name']} {rec['recommended_kernel']}×{rec['recommended_kernel']})\n"
            f"PSNR = {p_f:.2f} dB (+{p_f - p_n:.2f} dB) | SSIM = {s_f:.3f}",
            fontsize=9.5,
            color="#006400",
            fontweight="bold",
        )
        axes[r_idx, 2].axis("off")

        # Cột 4: Hộp thông tin hệ luật gợi ý & bảng chỉ số
        ax_info = axes[r_idx, 3]
        ax_info.axis("off")
        feats = rec["features"]
        info_text = (
            f"KẾT QUẢ HỆ LUẬT GỢI Ý TỰ ĐỘNG\n"
            f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"• Đặc trưng trích xuất từ ảnh nhiễu:\n"
            f"  - Tỷ lệ xung cực trị: {feats['impulse_ratio']*100:.2f}%\n"
            f"  - Độ lệch chuẩn nhiễu σ̂: {feats['est_sigma']:.2f}\n"
            f"  - Mật độ biên cạnh: {feats['edge_density']*100:.2f}%\n\n"
            f"• Chẩn đoán loại nhiễu:\n"
            f"  {rec['detected_noise_name']}\n"
            f"  Mức độ: {rec['detected_severity_name']}\n\n"
            f"• Bộ lọc & Kernel đề xuất:\n"
            f"  ★ {rec['recommended_filter_name']}\n"
            f"  ★ Kích thước nhân lọc: {rec['recommended_kernel']}×{rec['recommended_kernel']}\n\n"
            f"• Đánh giá cải thiện chất lượng:\n"
            f"  - ΔPSNR: +{p_f - p_n:.2f} dB ({p_n:.2f} → {p_f:.2f})\n"
            f"  - ΔSSIM: +{s_f - s_n:.3f} ({s_n:.3f} → {s_f:.3f})"
        )
        ax_info.text(
            0.03,
            0.96,
            info_text,
            transform=ax_info.transAxes,
            fontsize=8.5,
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#f4f8fb", edgecolor="#4c72b0", linewidth=1.5),
        )

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)
