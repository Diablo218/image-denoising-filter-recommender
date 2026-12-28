"""
Rule-based Spatial Filter Recommender System.
Recommends optimal filter type (Mean, Gaussian, Median, Bilateral) and kernel size (3x3, 5x5, 7x7)
either from user-specified noise type or blind statistical features extracted directly from the noisy image.
"""

import cv2
import numpy as np


def extract_simple_image_features(image: np.ndarray) -> dict:
    """
    Trích xuất 4 đặc trưng thống kê đơn giản từ ảnh đầu vào (không cần ảnh gốc sạch):
    1. impulse_ratio: Tỷ lệ điểm ảnh tại biên cực trị (0 hoặc 255) lệch mạnh (>45 mức xám)
       so với trung vị lân cận 5x5.
    2. unchanged_ratio: Tỷ lệ điểm ảnh gần như không đổi (|I - Median3x3(I)| <= 2) —
       Đặc trưng phân biệt cốt lõi: Nhiễu xung Salt & Pepper chỉ làm hỏng một phần nhỏ pixel
       nên phần lớn nền ảnh giữ nguyên (unchanged_ratio cao > 45%), trong khi nhiễu cộng
       Gaussian làm biến thiên liên tục toàn bộ pixel (unchanged_ratio thấp).
    3. est_sigma: Độ lệch chuẩn nhiễu nền Gaussian ước lượng bằng toán tử Laplacian MAD.
    4. edge_density: Mật độ biên cạnh (tỷ lệ pixel có gradient Sobel > 65 trên ảnh đã lọc sơ bộ),
       phản ánh mức độ giàu chi tiết của ảnh.
    """
    img_f = image.astype(np.float64)
    med3 = cv2.medianBlur(image, 3).astype(np.float64)
    med5 = cv2.medianBlur(image, 5).astype(np.float64)

    # 1. Phát hiện điểm nhiễu xung tại đúng mức 0 hoặc 255 lệch mạnh so với trung vị 5x5
    is_exact_extreme = (image == 0) | (image == 255)
    diff_med5 = np.abs(img_f - med5)
    impulse_mask = is_exact_extreme & (diff_med5 > 45.0)
    impulse_ratio = float(np.mean(impulse_mask))

    # 2. Tỷ lệ pixel nguyên vẹn so với lân cận trung vị 3x3
    diff_med3 = np.abs(img_f - med3)
    unchanged_ratio = float(np.mean(diff_med3 <= 2.0))

    # 3. Ước lượng độ lệch chuẩn nhiễu nền Gaussian
    lap_kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    if impulse_ratio >= 0.008 and unchanged_ratio >= 0.42:
        # Nếu là nhiễu xung thuần túy, đo nhiễu nền sau khi loại bỏ các điểm xung
        non_impulse = diff_med3 <= 15.0
        conv = cv2.filter2D(med3, cv2.CV_64F, lap_kernel)
        mad = np.median(np.abs(conv[non_impulse])) if np.any(non_impulse) else 0.0
        est_sigma = float((mad / 0.6745) / 6.0)
    else:
        conv = cv2.filter2D(img_f, cv2.CV_64F, lap_kernel)
        mad = np.median(np.abs(conv))
        est_sigma = float((mad / 0.6745) / 6.0)

    # 4. Tính mật độ biên cạnh trên ảnh đã làm sạch sơ bộ
    gx = cv2.Sobel(med3, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(med3, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx**2 + gy**2)
    edge_density = float(np.mean(grad_mag > 65.0))

    extreme_hist_ratio = float(np.mean(is_exact_extreme))
    # Histogram spike sharpness: distinguishes true S&P impulses (isolated spikes at 0 & 255)
    # from heavy Gaussian saturation clipping (smooth tail across bins 1..5 and 250..254).
    hist = cv2.calcHist([image], [0], None, [256], [0, 256]).ravel()
    extreme_count = float(hist[0] + hist[255])
    near_boundary_avg = float(np.mean(np.concatenate([hist[1:6], hist[250:255]])))
    spike_ratio = float(extreme_count / max(near_boundary_avg * 2.0, 1.0))

    return {
        "impulse_ratio": round(impulse_ratio, 4),
        "unchanged_ratio": round(unchanged_ratio, 4),
        "extreme_hist_ratio": round(extreme_hist_ratio, 4),
        "spike_ratio": round(spike_ratio, 2),
        "est_sigma": round(est_sigma, 2),
        "edge_density": round(edge_density, 4),
        "mean_intensity": round(float(np.mean(image)), 2),
        "std_intensity": round(float(np.std(image)), 2),
    }


def recommend_filter(
    image: np.ndarray,
    user_noise_type: str = "auto",
    user_severity: str = "auto",
) -> dict:
    """
    Hệ luật gợi ý bộ lọc và kích thước kernel (3x3, 5x5, 7x7).

    Tham số:
        image: Ảnh cần khử nhiễu (uint8).
        user_noise_type: 'auto' (tự nhận diện từ ảnh), 'gaussian', 'salt_pepper', hoặc 'mixed'.
        user_severity: 'auto' (tự ước lượng mức nhiễu), 'light', 'medium', hoặc 'heavy'.

    Trả về:
        Dict chứa bộ lọc khuyến nghị, kích thước kernel, bộ lọc thay thế và lời giải thích luật.
    """
    feats = extract_simple_image_features(image)
    imp = feats["impulse_ratio"]
    unchanged = feats["unchanged_ratio"]
    spike = feats["spike_ratio"]
    sigma = feats["est_sigma"]
    edge_d = feats["edge_density"]

    # Bước 1: Xác định loại nhiễu dựa trên đặc trưng
    if user_noise_type == "auto":
        if imp >= 0.008 and unchanged >= 0.42:
            noise_type = "salt_pepper"
        elif imp >= 0.015 and sigma >= 8.0 and spike >= 2.2:
            noise_type = "mixed"
        elif sigma >= 4.0 and unchanged < 0.42:
            noise_type = "gaussian"
        else:
            noise_type = "clean_or_very_low"
    else:
        noise_type = user_noise_type

    # Bước 2: Xác định mức độ nhiễu (Severity)
    if user_severity == "auto":
        if noise_type == "salt_pepper":
            if imp < 0.032:
                severity = "light"
            elif imp < 0.095:
                severity = "medium"
            else:
                severity = "heavy"
        elif noise_type == "gaussian":
            if sigma < 16.0:
                severity = "light"
            elif sigma < 34.0:
                severity = "medium"
            else:
                severity = "heavy"
        elif noise_type == "mixed":
            severity = "medium" if (imp < 0.08 and sigma < 25.0) else "heavy"
        else:
            severity = "light"
    else:
        severity = user_severity

    high_detail = edge_d >= 0.14  # Ảnh có mật độ biên/văn bản cao

    # Bước 3: Áp dụng tập luật suy diễn (Inference Rules)
    if noise_type == "salt_pepper":
        rec_filter = "median"
        rec_filter_name = "Lọc Trung vị (Median Filter)"
        if severity in ("light", "medium"):
            rec_kernel = 3
            alt_option = "Median 5x5 (nếu còn sót điểm nhiễu chụm đôi)"
            reason = (
                f"Phát hiện nhiễu xung Salt & Pepper (tỷ lệ xung cực trị ~{imp*100:.1f}%, "
                f"tỷ lệ nền nguyên vẹn = {unchanged*100:.1f}%). Lọc Median 3x3 loại bỏ triệt để "
                f"các điểm cực trị 0/255 đồng thời bảo toàn tối đa chi tiết biên cạnh (mật độ biên = {edge_d*100:.1f}%)."
            )
        else:
            rec_kernel = 5
            alt_option = "Median 7x7 (cho vùng phẳng mật độ xung >20%)"
            reason = (
                f"Phát hiện nhiễu xung Salt & Pepper mức nặng (tỷ lệ xung ~{imp*100:.1f}%). "
                f"Ở mật độ cao, cửa sổ 3x3 có thể chứa quá 5/9 điểm nhiễu gây sót xung; "
                f"do đó nhân lọc Median 5x5 là điểm cân bằng tối ưu giữa khử xung và giữ cấu trúc."
            )

    elif noise_type == "gaussian":
        if severity == "light":
            if high_detail:
                rec_filter = "bilateral"
                rec_filter_name = "Lọc Song phương (Bilateral Filter)"
                rec_kernel = 5
                alt_option = "Gaussian 3x3 (nếu ưu tiên tốc độ xử lý nhanh)"
                reason = (
                    f"Nhiễu cộng Gaussian mức nhẹ (σ̂ ≈ {sigma:.1f}) trên ảnh giàu chi tiết/biên "
                    f"(mật độ biên = {edge_d*100:.1f}%). Lọc Bilateral 5x5 làm mịn nhiễu nền "
                    f"nhưng không làm nhòe các cạnh sắc nét."
                )
            else:
                rec_filter = "gaussian"
                rec_filter_name = "Lọc Gaussian (Gaussian Filter)"
                rec_kernel = 3
                alt_option = "Bilateral 5x5 hoặc Mean 3x3"
                reason = (
                    f"Nhiễu cộng Gaussian mức nhẹ (σ̂ ≈ {sigma:.1f}) trên ảnh có vùng chuyển sắc mượt. "
                    f"Lọc Gaussian 3x3 khử nhiễu hiệu quả với thời gian thực thi cực nhanh."
                )
        elif severity == "medium":
            if high_detail:
                rec_filter = "bilateral"
                rec_filter_name = "Lọc Song phương (Bilateral Filter)"
                rec_kernel = 7
                alt_option = "Gaussian 5x5 (chấp nhận mờ biên nhẹ)"
                reason = (
                    f"Nhiễu cộng Gaussian mức trung bình (σ̂ ≈ {sigma:.1f}) trên ảnh nhiều biên cạnh "
                    f"(mật độ biên = {edge_d*100:.1f}%). Bilateral 7x7 mở rộng vùng lân cận không gian "
                    f"để tăng PSNR mà vẫn ngăn hiện tượng nhòe biên nhờ trọng số cường độ."
                )
            else:
                rec_filter = "gaussian"
                rec_filter_name = "Lọc Gaussian (Gaussian Filter)"
                rec_kernel = 5
                alt_option = "Bilateral 7x7 hoặc Mean 5x5"
                reason = (
                    f"Nhiễu cộng Gaussian mức trung bình (σ̂ ≈ {sigma:.1f}) trên ảnh ít biên gắt. "
                    f"Nhân lọc Gaussian 5x5 giúp triệt tiêu phương sai nhiễu tốt hơn 3x3 "
                    f"mà ít gây hiện tượng khối vuông như lọc Trung bình."
                )
        else:  # heavy gaussian
            if high_detail:
                rec_filter = "gaussian"
                rec_filter_name = "Lọc Gaussian (Gaussian Filter)"
                rec_kernel = 5
                alt_option = "Gaussian 7x7 hoặc Mean 5x5"
                reason = (
                    f"Nhiễu cộng Gaussian mức nặng (σ̂ ≈ {sigma:.1f}) trên ảnh có cấu trúc biên. "
                    f"Dùng Gaussian 5x5 để giảm mạnh phương sai nhiễu mà không làm mất hoàn toàn "
                    f"chi tiết như kernel 7x7."
                )
            else:
                rec_filter = "gaussian"
                rec_filter_name = "Lọc Gaussian (Gaussian Filter)"
                rec_kernel = 7
                alt_option = "Mean 7x7"
                reason = (
                    f"Nhiễu cộng Gaussian rất nặng (σ̂ ≈ {sigma:.1f}) trên ảnh vùng phẳng/chuyển sắc. "
                    f"Cần cửa sổ lớn Gaussian 7x7 để trung bình hóa đủ nhiều mẫu pixel nhằm phục hồi nền."
                )

    elif noise_type == "mixed":
        rec_filter = "median"
        rec_filter_name = "Lọc Trung vị (Median Filter)"
        rec_kernel = 3 if severity == "medium" else 5
        alt_option = "Kết hợp Median 3x3 -> Gaussian/Bilateral 3x3"
        reason = (
            f"Phát hiện nhiễu hỗn hợp gồm cả nhiễu xung (tỷ lệ ~{imp*100:.1f}%) và nhiễu nền Gaussian "
            f"(σ̂ ≈ {sigma:.1f}). Cần ưu tiên lọc Median {rec_kernel}x{rec_kernel} để loại bỏ các điểm xung "
            f"đột biến trước (vì lọc tuyến tính sẽ làm loang điểm xung ra vùng lân cận)."
        )

    else:
        rec_filter = "bilateral"
        rec_filter_name = "Lọc Song phương (Bilateral Filter)"
        rec_kernel = 3
        alt_option = "Gaussian 3x3 (hoặc giữ nguyên ảnh gốc)"
        reason = (
            f"Ảnh có mức nhiễu rất thấp (σ̂ ≈ {sigma:.1f}, tỷ lệ xung ~{imp*100:.2f}%). "
            f"Khuyến nghị dùng Bilateral 3x3 nhẹ nhàng để làm sạch nhiễu vi mô mà bảo toàn 100% chi tiết."
        )

    severity_vi = {
        "light": "Nhẹ (Light)",
        "medium": "Trung bình (Medium)",
        "heavy": "Nặng (Heavy)",
    }.get(severity, severity)

    noise_vi = {
        "gaussian": "Nhiễu cộng Gaussian (AWGN)",
        "salt_pepper": "Nhiễu xung Muối - Tiêu (Salt & Pepper)",
        "mixed": "Nhiễu hỗn hợp (Gaussian + Salt & Pepper)",
        "clean_or_very_low": "Nhiễu rất thấp / Ảnh sạch",
    }.get(noise_type, noise_type)

    return {
        "detected_noise_type": noise_type,
        "detected_noise_name": noise_vi,
        "detected_severity": severity,
        "detected_severity_name": severity_vi,
        "recommended_filter": rec_filter,
        "recommended_filter_name": rec_filter_name,
        "recommended_kernel": rec_kernel,
        "alternative_option": alt_option,
        "features": feats,
        "reasoning": reason,
    }
