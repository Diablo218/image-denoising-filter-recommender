"""
Mô-đun mô phỏng các loại nhiễu ảnh số thường gặp:
1. Nhiễu cộng Gaussian (Additive White Gaussian Noise - AWGN)
2. Nhiễu xung Muối - Tiêu (Salt-and-Pepper Impulse Noise)
3. Nhiễu hỗn hợp (Gaussian + Salt-and-Pepper)
"""

import numpy as np


def add_gaussian_noise(
    image: np.ndarray,
    sigma: float = 25.0,
    mean: float = 0.0,
    seed: int | None = None,
) -> np.ndarray:
    """
    Thêm nhiễu cộng Gaussian (AWGN) vào ảnh xám hoặc ảnh màu.

    Công thức toán học:
        g(x, y) = clip(f(x, y) + n(x, y), 0, 255)
        trong đó n(x, y) ~ N(mean, sigma^2)

    Tham số:
        image: Ảnh gốc kiểu uint8 (H, W) hoặc (H, W, C).
        sigma: Độ lệch chuẩn của nhiễu (mức độ nhiễu, ví dụ: 10, 25, 50).
        mean: Kỳ vọng của nhiễu (mặc định = 0).
        seed: Hạt giống ngẫu nhiên để tái lập kết quả.

    Trả về:
        Ảnh đã thêm nhiễu kiểu uint8.
    """
    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=mean, scale=sigma, size=image.shape)
    noisy = image.astype(np.float64) + noise
    return np.clip(np.round(noisy), 0, 255).astype(np.uint8)


def add_salt_and_pepper_noise(
    image: np.ndarray,
    prob: float = 0.05,
    salt_ratio: float = 0.5,
    seed: int | None = None,
) -> np.ndarray:
    """
    Thêm nhiễu xung Muối - Tiêu (Salt-and-Pepper) vào ảnh.

    Công thức toán học:
        g(x, y) = 255 (Muối - Salt)   với xác suất p_salt = prob * salt_ratio
        g(x, y) = 0   (Tiêu - Pepper) với xác suất p_pepper = prob * (1 - salt_ratio)
        g(x, y) = f(x, y)             với xác suất 1 - prob

    Tham số:
        image: Ảnh gốc kiểu uint8 (H, W) hoặc (H, W, C).
        prob: Tổng tỷ lệ điểm ảnh bị nhiễu (ví dụ: 0.02 = 2%, 0.05 = 5%, 0.15 = 15%).
        salt_ratio: Tỷ lệ hạt muối (trắng) trong tổng số điểm nhiễu (mặc định 0.5).
        seed: Hạt giống ngẫu nhiên để tái lập kết quả.

    Trả về:
        Ảnh đã thêm nhiễu xung kiểu uint8.
    """
    rng = np.random.default_rng(seed)
    noisy = image.copy()

    # Sinh mặt nạ xác suất trên không gian 2D (H, W)
    h, w = image.shape[:2]
    rand_map = rng.random((h, w))

    salt_threshold = prob * salt_ratio
    pepper_threshold = prob

    salt_mask = rand_map < salt_threshold
    pepper_mask = (rand_map >= salt_threshold) & (rand_map < pepper_threshold)

    if image.ndim == 2:
        noisy[salt_mask] = 255
        noisy[pepper_mask] = 0
    else:
        noisy[salt_mask, :] = 255
        noisy[pepper_mask, :] = 0

    return noisy


def add_mixed_noise(
    image: np.ndarray,
    sigma: float = 15.0,
    prob: float = 0.03,
    seed: int | None = None,
) -> np.ndarray:
    """
    Thêm nhiễu hỗn hợp (Gaussian + Salt-and-Pepper).
    Mô phỏng trường hợp cảm biến vừa chịu nhiễu nhiệt (Gaussian) vừa có lỗi truyền dẫn (Impulse).
    """
    seed_g = seed if seed is None else seed
    seed_sp = None if seed is None else seed + 1000
    step1 = add_gaussian_noise(image, sigma=sigma, seed=seed_g)
    step2 = add_salt_and_pepper_noise(step1, prob=prob, seed=seed_sp)
    return step2


NOISE_CONFIGS = [
    {
        "id": "gauss_10",
        "type": "gaussian",
        "name": "Gaussian nhẹ (σ=10)",
        "short_name": "Gaussian σ=10",
        "param_name": "sigma",
        "param_value": 10.0,
    },
    {
        "id": "gauss_25",
        "type": "gaussian",
        "name": "Gaussian trung bình (σ=25)",
        "short_name": "Gaussian σ=25",
        "param_name": "sigma",
        "param_value": 25.0,
    },
    {
        "id": "gauss_50",
        "type": "gaussian",
        "name": "Gaussian nặng (σ=50)",
        "short_name": "Gaussian σ=50",
        "param_name": "sigma",
        "param_value": 50.0,
    },
    {
        "id": "sp_002",
        "type": "salt_pepper",
        "name": "Salt & Pepper nhẹ (p=2%)",
        "short_name": "S&P p=2%",
        "param_name": "prob",
        "param_value": 0.02,
    },
    {
        "id": "sp_005",
        "type": "salt_pepper",
        "name": "Salt & Pepper trung bình (p=5%)",
        "short_name": "S&P p=5%",
        "param_name": "prob",
        "param_value": 0.05,
    },
    {
        "id": "sp_015",
        "type": "salt_pepper",
        "name": "Salt & Pepper nặng (p=15%)",
        "short_name": "S&P p=15%",
        "param_name": "prob",
        "param_value": 0.15,
    },
]


def apply_noise_by_config(image: np.ndarray, config: dict, seed: int = 42) -> np.ndarray:
    """Áp dụng cấu hình nhiễu từ từ điển cấu hình chuẩn."""
    if config["type"] == "gaussian":
        return add_gaussian_noise(image, sigma=float(config["param_value"]), seed=seed)
    elif config["type"] == "salt_pepper":
        return add_salt_and_pepper_noise(image, prob=float(config["param_value"]), seed=seed)
    elif config["type"] == "mixed":
        return add_mixed_noise(
            image,
            sigma=float(config.get("sigma", 15.0)),
            prob=float(config.get("prob", 0.03)),
            seed=seed,
        )
    raise ValueError(f"Loại nhiễu không hợp lệ: {config['type']}")
