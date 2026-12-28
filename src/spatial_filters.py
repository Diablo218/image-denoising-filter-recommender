"""
Mô-đun cài đặt các bộ lọc không gian (Spatial Domain Filters):
1. Bộ lọc Trung bình (Mean / Box Filter) - Tuyến tính
2. Bộ lọc Gaussian (Gaussian Smoothing Filter) - Tuyến tính
3. Bộ lọc Trung vị (Median Filter) - Phi tuyến (Thống kê thứ tự)
4. Bộ lọc Song phương (Bilateral Filter) - Phi tuyến bảo toàn biên (Edge-preserving)

Hỗ trợ các kích thước nhân lọc (Kernel sizes): 3x3, 5x5, 7x7.
Bao gồm cả cài đặt thủ công bằng NumPy (minh họa bản chất toán học)
và cài đặt tối ưu bằng OpenCV (phục vụ đánh giá tốc độ thực thi).
"""

import time
import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


KERNEL_SIZES = [3, 5, 7]

FILTER_SPECS = [
    {
        "id": "mean",
        "name": "Lọc Trung bình (Mean)",
        "short_name": "Mean",
        "category": "Tuyến tính (Linear)",
        "best_for": "Nhiễu cộng Gaussian nhẹ/vừa trên vùng ảnh phẳng, tốc độ xử lý cực nhanh.",
        "limitation": "Làm mờ biên cạnh mạnh khi tăng kích thước kernel (5x5, 7x7); không triệt tiêu được nhiễu xung.",
    },
    {
        "id": "gaussian",
        "name": "Lọc Gaussian",
        "short_name": "Gaussian",
        "category": "Tuyến tính có trọng số (Weighted Linear)",
        "best_for": "Nhiễu cộng Gaussian (AWGN); giảm hiện tượng nhòe khối (ringing/blocky) tốt hơn lọc Trung bình.",
        "limitation": "Vẫn làm suy giảm độ sắc nét tại các biên có độ dốc lớn khi dùng kernel lớn.",
    },
    {
        "id": "median",
        "name": "Lọc Trung vị (Median)",
        "short_name": "Median",
        "category": "Phi tuyến thống kê thứ tự (Order-Statistic Nonlinear)",
        "best_for": "Nhiễu xung Muối - Tiêu (Salt-and-Pepper); loại bỏ điểm cực trị (0 và 255) mà vẫn giữ sắc nét biên cạnh.",
        "limitation": "Chi phí tính toán cao hơn lọc tuyến tính do phải sắp xếp; làm bệt các chi tiết mảnh nhỏ hơn nửa cửa sổ lọc.",
    },
    {
        "id": "bilateral",
        "name": "Lọc Song phương (Bilateral)",
        "short_name": "Bilateral",
        "category": "Phi tuyến bảo toàn biên (Edge-Preserving Nonlinear)",
        "best_for": "Nhiễu cộng Gaussian trên ảnh giàu chi tiết/biên sắc nét; làm mịn vùng đồng nhất nhưng giữ nguyên cạnh biên.",
        "limitation": "Không hiệu quả với nhiễu xung Salt-and-Pepper (vì điểm 0/255 có chênh lệch cường độ lớn nên bị giữ lại); thời gian tính toán lâu hơn.",
    },
]


def build_gaussian_kernel_2d(kernel_size: int = 3, sigma: float | None = None) -> np.ndarray:
    """
    Tạo ma trận nhân lọc Gaussian 2 chiều chuẩn hóa:
        G(u, v) = (1 / Z) * exp(-(u^2 + v^2) / (2 * sigma^2))
    """
    if sigma is None or sigma <= 0:
        # Công thức chuẩn tính sigma theo kích thước kernel k: sigma = 0.3*((k-1)*0.5 - 1) + 0.8
        sigma = 0.3 * ((kernel_size - 1) * 0.5 - 1) + 0.8
    rad = kernel_size // 2
    y, x = np.mgrid[-rad : rad + 1, -rad : rad + 1].astype(np.float64)
    kernel = np.exp(-(x**2 + y**2) / (2.0 * sigma**2))
    kernel /= np.sum(kernel)
    return kernel


def manual_mean_filter(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Cài đặt thủ công bộ lọc Trung bình bằng cửa sổ trượt NumPy."""
    pad = kernel_size // 2
    padded = np.pad(image.astype(np.float64), pad, mode="reflect")
    windows = sliding_window_view(padded, (kernel_size, kernel_size))
    out = np.mean(windows, axis=(-2, -1))
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def manual_gaussian_filter(
    image: np.ndarray, kernel_size: int = 3, sigma: float | None = None
) -> np.ndarray:
    """Cài đặt thủ công bộ lọc Gaussian 2D bằng tích chập trên cửa sổ trượt."""
    pad = kernel_size // 2
    kernel = build_gaussian_kernel_2d(kernel_size, sigma)
    padded = np.pad(image.astype(np.float64), pad, mode="reflect")
    windows = sliding_window_view(padded, (kernel_size, kernel_size))
    out = np.tensordot(windows, kernel, axes=([-2, -1], [0, 1]))
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def manual_median_filter(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Cài đặt thủ công bộ lọc Trung vị bằng thống kê thứ tự trên cửa sổ trượt."""
    pad = kernel_size // 2
    padded = np.pad(image, pad, mode="reflect")
    windows = sliding_window_view(padded, (kernel_size, kernel_size))
    out = np.median(windows, axis=(-2, -1))
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def manual_bilateral_filter(
    image: np.ndarray,
    kernel_size: int = 3,
    sigma_color: float = 55.0,
    sigma_space: float = 35.0,
) -> np.ndarray:
    """
    Cài đặt thủ công bộ lọc Song phương (Bilateral Filter) bằng NumPy vector hóa:
        w(i, j, k, l) = exp(-((i-k)^2 + (j-l)^2) / (2*sigma_space^2))
                      * exp(-(|I(i,j) - I(k,l)|^2) / (2*sigma_color^2))
    """
    pad = kernel_size // 2
    img_f = image.astype(np.float64)
    padded = np.pad(img_f, pad, mode="reflect")

    y_idx, x_idx = np.mgrid[-pad : pad + 1, -pad : pad + 1].astype(np.float64)
    spatial_weights = np.exp(-(x_idx**2 + y_idx**2) / (2.0 * sigma_space**2))

    num = np.zeros_like(img_f)
    den = np.zeros_like(img_f)
    h, w = img_f.shape[:2]

    for dy in range(kernel_size):
        for dx in range(kernel_size):
            shifted = padded[dy : dy + h, dx : dx + w]
            diff = shifted - img_f
            range_weight = np.exp(-(diff**2) / (2.0 * sigma_color**2))
            weight = spatial_weights[dy, dx] * range_weight
            num += weight * shifted
            den += weight

    out = num / np.maximum(den, 1e-8)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def apply_spatial_filter(
    image: np.ndarray,
    filter_type: str,
    kernel_size: int = 3,
    use_manual: bool = False,
    sigma_color: float = 65.0,
    sigma_space: float = 35.0,
) -> np.ndarray:
    """
    Áp dụng bộ lọc không gian theo tên bộ lọc và kích thước kernel (3, 5, 7).
    """
    if kernel_size % 2 == 0 or kernel_size < 3:
        raise ValueError(f"Kích thước kernel phải là số lẻ >= 3, nhận được: {kernel_size}")

    ftype = filter_type.lower().strip()

    if use_manual:
        if ftype == "mean":
            return manual_mean_filter(image, kernel_size)
        elif ftype == "gaussian":
            return manual_gaussian_filter(image, kernel_size)
        elif ftype == "median":
            return manual_median_filter(image, kernel_size)
        elif ftype == "bilateral":
            return manual_bilateral_filter(image, kernel_size, sigma_color, sigma_space)
        raise ValueError(f"Bộ lọc không xác định: {filter_type}")

    # Sử dụng OpenCV tối ưu hóa
    if ftype == "mean":
        return cv2.blur(image, (kernel_size, kernel_size))
    elif ftype == "gaussian":
        return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
    elif ftype == "median":
        return cv2.medianBlur(image, kernel_size)
    elif ftype == "bilateral":
        return cv2.bilateralFilter(
            image, d=kernel_size, sigmaColor=sigma_color, sigmaSpace=sigma_space
        )
    else:
        raise ValueError(f"Bộ lọc không xác định: {filter_type}")


def apply_filter_timed(
    image: np.ndarray,
    filter_type: str,
    kernel_size: int = 3,
    use_manual: bool = False,
    repeats: int = 3,
) -> tuple[np.ndarray, float]:
    """
    Áp dụng bộ lọc không gian và đo thời gian xử lý trung bình (đơn vị: mili-giây).
    """
    t0 = time.perf_counter()
    result = None
    for _ in range(repeats):
        result = apply_spatial_filter(
            image, filter_type=filter_type, kernel_size=kernel_size, use_manual=use_manual
        )
    elapsed_ms = ((time.perf_counter() - t0) / repeats) * 1000.0
    return result, elapsed_ms
