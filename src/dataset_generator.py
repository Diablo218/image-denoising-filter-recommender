"""
Mô-đun khởi tạo bộ dữ liệu 40 ảnh sạch đa nội dung (5 nhóm x 8 ảnh = 40 ảnh)
và sinh các phiên bản ảnh nhiễu ở nhiều mức độ để phục vụ khảo sát & thực nghiệm.

5 Nhóm nội dung (Categories):
1. Hình học & Biên sắc nét (Geometric & Sharp Edges)
2. Phong cảnh & Chuyển sắc tự nhiên (Natural Scenes & Smooth Gradients)
3. Văn bản, Biểu đồ & Chi tiết nét mảnh (Text, Documents & Fine Line Charts)
4. Kết cấu & Hoa văn tuần hoàn (Textures & Periodic Patterns)
5. Ảnh Y sinh & Vi cấu trúc mô phỏng (Medical Phantoms & Microstructures)
"""

import os
import cv2
import numpy as np
import pandas as pd

from src.noise_models import NOISE_CONFIGS, apply_noise_by_config


IMAGE_SIZE = 256


def _create_geometric_image(idx: int, size: int = IMAGE_SIZE) -> tuple[np.ndarray, str]:
    """Tạo 8 ảnh thuộc nhóm Hình học & Biên sắc nét (idx: 0..7)."""
    img = np.full((size, size), 30, dtype=np.uint8)
    y, x = np.mgrid[:size, :size]

    if idx == 0:
        desc = "Đa giác, hình tròn và hình chữ nhật đa mức xám"
        cv2.rectangle(img, (20, 20), (115, 115), 210, -1, cv2.LINE_AA)
        cv2.circle(img, (185, 70), 48, 160, -1, cv2.LINE_AA)
        pts = np.array([[70, 145], [20, 235], [125, 235]], np.int32)
        cv2.fillPoly(img, [pts], 235, cv2.LINE_AA)
        cv2.rectangle(img, (145, 145), (235, 230), 110, -1, cv2.LINE_AA)
        cv2.circle(img, (190, 188), 24, 240, -1, cv2.LINE_AA)
    elif idx == 1:
        desc = "Các vòng tròn đồng tâm (Target Rings) sắc nét"
        cx, cy = size // 2, size // 2
        r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
        for radius, val in [(115, 220), (92, 55), (70, 195), (48, 80), (26, 240), (10, 40)]:
            img[r <= radius] = val
    elif idx == 2:
        desc = "Bàn cờ (Checkerboard) đa độ phân giải không gian"
        block = 32
        checker = ((x // block) + (y // block)) % 2
        img = np.where(checker == 0, 45, 215).astype(np.uint8)
        # Vùng trung tâm có ô nhỏ hơn (16x16)
        sub_x, sub_y = x[64:192, 64:192], y[64:192, 64:192]
        sub_c = ((sub_x // 16) + (sub_y // 16)) % 2
        img[64:192, 64:192] = np.where(sub_c == 0, 70, 235).astype(np.uint8)
    elif idx == 3:
        desc = "Hình ngôi sao & các tia hướng tâm (Siemens Star)"
        cx, cy = size // 2, size // 2
        angle = np.arctan2(y - cy, x - cx)
        dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
        sectors = np.sin(16 * angle) > 0
        img = np.where(sectors, 215, 50).astype(np.uint8)
        img[dist > 118] = 35
        img[dist < 16] = 240
    elif idx == 4:
        desc = "Dải bậc thang mức xám (Step Wedge) và khối vuông tương phản"
        for i in range(8):
            x0, x1 = i * 32, (i + 1) * 32
            img[:, x0:x1] = int(25 + i * 30)
        cv2.circle(img, (80, 128), 38, 225, -1, cv2.LINE_AA)
        cv2.rectangle(img, (148, 90), (224, 166), 45, -1, cv2.LINE_AA)
    elif idx == 5:
        desc = "Các khối lập phương 2.5D chiếu sáng ba mặt"
        img[:] = 40
        centers = [(80, 90), (175, 95), (128, 175)]
        for cx, cy in centers:
            r = 42
            top = np.array([[cx, cy - r], [cx + r, cy - r // 2], [cx, cy], [cx - r, cy - r // 2]], np.int32)
            left = np.array([[cx - r, cy - r // 2], [cx, cy], [cx, cy + r], [cx - r, cy + r // 2]], np.int32)
            right = np.array([[cx, cy], [cx + r, cy - r // 2], [cx + r, cy + r // 2], [cx, cy + r]], np.int32)
            cv2.fillPoly(img, [top], 230, cv2.LINE_AA)
            cv2.fillPoly(img, [left], 150, cv2.LINE_AA)
            cv2.fillPoly(img, [right], 85, cv2.LINE_AA)
    elif idx == 6:
        desc = "Khung lưới hình học lồng nhau (Nested Frames)"
        img[:] = 35
        vals = [225, 65, 200, 85, 175, 50, 240]
        for i, v in enumerate(vals):
            pad = 16 * (i + 1)
            cv2.rectangle(img, (pad, pad), (size - pad, size - pad), v, -1)
        cv2.line(img, (0, 0), (size - 1, size - 1), 130, 3, cv2.LINE_AA)
        cv2.line(img, (size - 1, 0), (0, size - 1), 130, 3, cv2.LINE_AA)
    else:
        desc = "Tập hợp các đĩa tròn kích thước biến thiên (Multi-scale Disks)"
        img[:] = 45
        disks = [
            (65, 65, 42, 220), (180, 60, 32, 185), (125, 130, 36, 240),
            (55, 185, 28, 155), (195, 185, 40, 205), (125, 50, 16, 130),
            (60, 128, 14, 235), (195, 122, 18, 120), (130, 210, 22, 175),
        ]
        for cx, cy, rad, val in disks:
            cv2.circle(img, (cx, cy), rad, val, -1, cv2.LINE_AA)
            cv2.circle(img, (cx, cy), max(4, rad // 3), 60, -1, cv2.LINE_AA)

    return img, desc


def _create_natural_image(idx: int, size: int = IMAGE_SIZE) -> tuple[np.ndarray, str]:
    """Tạo 8 ảnh thuộc nhóm Phong cảnh & Chuyển sắc tự nhiên (idx: 0..7)."""
    y, x = np.mgrid[:size, :size].astype(np.float64)

    if idx == 0:
        desc = "Phong cảnh dãy núi trùng điệp và mặt trời hoàng hôn"
        sky = 220 - 0.55 * y
        img = np.clip(sky, 60, 235).astype(np.uint8)
        cv2.circle(img, (185, 68), 28, 248, -1, cv2.LINE_AA)
        h1 = 125 + 22 * np.sin(x / 32.0) + 12 * np.cos(x / 13.0)
        h2 = 162 + 18 * np.cos(x / 25.0 + 1.0) + 8 * np.sin(x / 9.0)
        h3 = 198 + 12 * np.sin(x / 20.0 + 2.2)
        img[y > h1] = 115
        img[y > h2] = 75
        img[y > h3] = 42
    elif idx == 1:
        desc = "Mặt hồ phản chiếu ánh trăng và bầu trời đêm chuyển sắc"
        sky = 40 + 0.45 * y
        img = np.clip(sky, 35, 170).astype(np.uint8)
        cv2.circle(img, (128, 56), 24, 245, -1, cv2.LINE_AA)
        # Mặt nước từ y = 140
        water_mask = y >= 140
        ripple = 18 * np.sin((y - 140) * 0.45) * np.exp(-((x - 128) ** 2) / (2 * 28**2))
        water_base = 85 - 0.25 * (y - 140) + ripple + 45 * np.exp(-((x - 128) ** 2) / (2 * 22**2))
        img[water_mask] = np.clip(water_base[water_mask], 25, 240).astype(np.uint8)
    elif idx == 2:
        desc = "Đồi cát sa mạc với đường biên bóng đổ mượt"
        bg = 210 - 0.3 * y
        img = np.clip(bg, 100, 230).astype(np.uint8)
        crest = 135 + 28 * np.sin(x / 40.0)
        mask_dune = y > crest
        # Bên trái sườn sáng, bên phải sườn tối theo đạo hàm của crest
        slope = np.cos(x / 40.0)
        dune_shade = 155 + 45 * slope - 0.2 * (y - crest)
        img[mask_dune] = np.clip(dune_shade[mask_dune], 50, 225).astype(np.uint8)
    elif idx == 3:
        desc = "Cánh đồng đồi cỏ và hàng cây thông tiền cảnh"
        sky = 230 - 0.4 * y + 12 * np.sin(x / 28.0) * np.cos(y / 22.0)
        img = np.clip(sky, 80, 245).astype(np.uint8)
        hill = 155 + 18 * np.sin(x / 45.0)
        img[y > hill] = np.clip(110 - 0.3 * (y - hill), 45, 130)[y > hill].astype(np.uint8)
        for tx in [45, 95, 160, 210]:
            ty = int(155 + 18 * np.sin(tx / 45.0))
            cv2.rectangle(img, (tx - 3, ty - 12), (tx + 3, ty + 15), 30, -1)
            for layer in range(3):
                pts = np.array([
                    [tx, ty - 52 + layer * 12],
                    [tx - 18 + layer * 2, ty - 18 + layer * 10],
                    [tx + 18 - layer * 2, ty - 18 + layer * 10],
                ], np.int32)
                cv2.fillPoly(img, [pts], 48 + layer * 8, cv2.LINE_AA)
    elif idx == 4:
        desc = "Quả cầu 3D chiếu sáng Phong (Lambertian + Specular Highlight)"
        img = np.clip(50 + 0.25 * x, 40, 120).astype(np.uint8)
        cx, cy, r = 128.0, 122.0, 78.0
        dx, dy = (x - cx) / r, (y - cy) / r
        d2 = dx**2 + dy**2
        mask = d2 <= 1.0
        dz = np.sqrt(np.maximum(0.0, 1.0 - d2))
        # Hướng sáng (-0.45, -0.5, 0.74)
        lx, ly, lz = -0.45, -0.50, 0.74
        diffuse = np.maximum(0.0, dx * lx + dy * ly + dz * lz)
        spec = np.maximum(0.0, dz * 0.85 - dx * 0.35 - dy * 0.38) ** 18
        sphere_val = 35 + 175 * diffuse + 45 * spec
        # Bóng đổ dưới nền
        shadow = ((x - 162) / 68.0) ** 2 + ((y - 196) / 20.0) ** 2 <= 1.0
        img[shadow] = 28
        img[mask] = np.clip(sphere_val[mask], 25, 252).astype(np.uint8)
    elif idx == 5:
        desc = "Kiến trúc tòa nhà đô thị nhìn trong sương sớm"
        img = np.clip(225 - 0.5 * y, 90, 235).astype(np.uint8)
        buildings = [
            (15, 85, 58, 130), (65, 60, 112, 95), (105, 95, 152, 65),
            (148, 48, 198, 110), (192, 80, 242, 75),
        ]
        for x0, top, x1, shade in buildings:
            cv2.rectangle(img, (x0, top), (x1, size), shade, -1)
            for wy in range(top + 10, size - 15, 16):
                for wx in range(x0 + 8, x1 - 8, 12):
                    cv2.rectangle(img, (wx, wy), (wx + 6, wy + 9), min(240, shade + 85), -1)
    elif idx == 6:
        desc = "Thung lũng sông uốn lượn nhìn từ trên cao"
        base = 115 + 35 * np.sin(x / 42.0) * np.cos(y / 48.0)
        img = np.clip(base, 55, 180).astype(np.uint8)
        river_center = 128 + 48 * np.sin(y / 38.0)
        river_width = 14 + 0.06 * y
        dist_river = np.abs(x - river_center)
        bank_mask = dist_river < (river_width + 8)
        river_mask = dist_river < river_width
        img[bank_mask] = 175
        img[river_mask] = np.clip(225 - 3.5 * dist_river[river_mask], 185, 240).astype(np.uint8)
    else:
        desc = "Bầu trời mây mềm kết hợp đảo đá ven biển"
        clouds = (
            180
            + 30 * np.sin(x / 25.0 + y / 35.0)
            + 20 * np.cos(x / 14.0 - y / 18.0)
        )
        img = np.clip(clouds, 110, 240).astype(np.uint8)
        sea_y = 156
        img[y >= sea_y] = np.clip(95 + 12 * np.sin((y - sea_y) / 3.5), 65, 125)[y >= sea_y].astype(np.uint8)
        island = np.array([[55, 156], [90, 108], [132, 122], [165, 96], [205, 156]], np.int32)
        cv2.fillPoly(img, [island], 52, cv2.LINE_AA)

    return img, desc


def _create_text_chart_image(idx: int, size: int = IMAGE_SIZE) -> tuple[np.ndarray, str]:
    """Tạo 8 ảnh thuộc nhóm Văn bản, Biểu đồ & Chi tiết nét mảnh (idx: 0..7)."""
    img = np.full((size, size), 238, dtype=np.uint8)

    if idx == 0:
        desc = "Trang tài liệu văn bản kỹ thuật đa cỡ chữ"
        cv2.rectangle(img, (14, 14), (size - 14, size - 14), 60, 2)
        cv2.putText(img, "DIGITAL IMAGE", (26, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.75, 20, 2, cv2.LINE_AA)
        cv2.putText(img, "PROCESSING LAB", (26, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.70, 35, 2, cv2.LINE_AA)
        cv2.line(img, (26, 90), (size - 26, 90), 50, 2)
        lines = [
            "1. Gaussian Noise (AWGN)",
            "2. Salt & Pepper Impulse",
            "3. Mean & Gaussian Filter",
            "4. Median Nonlinear Filter",
            "5. Bilateral Edge-Preserving",
            "6. PSNR & SSIM Evaluation",
        ]
        for i, text in enumerate(lines):
            cv2.putText(img, text, (26, 116 + i * 21), cv2.FONT_HERSHEY_SIMPLEX, 0.43, 30, 1, cv2.LINE_AA)
    elif idx == 1:
        desc = "Biểu đồ cột (Bar Chart) có lưới tọa độ mảnh"
        cv2.line(img, (36, 28), (36, 220), 25, 2)
        cv2.line(img, (36, 220), (236, 220), 25, 2)
        for gy in range(50, 220, 34):
            cv2.line(img, (36, gy), (232, gy), 185, 1)
        heights = [95, 145, 118, 172, 132]
        shades = [65, 115, 85, 45, 140]
        for i, (h, s) in enumerate(zip(heights, shades)):
            x0 = 50 + i * 36
            cv2.rectangle(img, (x0, 220 - h), (x0 + 24, 220), s, -1)
            cv2.rectangle(img, (x0, 220 - h), (x0 + 24, 220), 20, 1)
        cv2.putText(img, "PSNR Comparison", (55, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, 20, 1, cv2.LINE_AA)
    elif idx == 2:
        desc = "Bản vẽ kỹ thuật CAD với đường tâm và kích thước"
        img[:] = 40
        for g in range(32, size, 32):
            cv2.line(img, (g, 0), (g, size), 58, 1)
            cv2.line(img, (0, g), (size, g), 58, 1)
        cv2.rectangle(img, (44, 54), (212, 202), 230, 2)
        cv2.circle(img, (128, 128), 46, 235, 2, cv2.LINE_AA)
        cv2.circle(img, (128, 128), 18, 210, 1, cv2.LINE_AA)
        cv2.line(img, (30, 128), (226, 128), 175, 1)
        cv2.line(img, (128, 38), (128, 218), 175, 1)
        for cx, cy in [(64, 74), (192, 74), (64, 182), (192, 182)]:
            cv2.circle(img, (cx, cy), 9, 225, 2, cv2.LINE_AA)
    elif idx == 3:
        desc = "Mã vạch 1D và cấu trúc ma trận QR 2D tương phản cao"
        rng = np.random.default_rng(103)
        # Phần trên: Barcode 1D
        x_pos = 24
        while x_pos < 232:
            w_bar = int(rng.integers(2, 7))
            if rng.random() > 0.42:
                cv2.rectangle(img, (x_pos, 24), (min(232, x_pos + w_bar), 102), 20, -1)
            x_pos += w_bar + int(rng.integers(2, 5))
        # Phần dưới: Ma trận kiểu QR
        qr = rng.integers(0, 2, size=(12, 12))
        cell = 9
        ox, oy = 74, 124
        for r in range(12):
            for c in range(12):
                val = 20 if qr[r, c] else 235
                cv2.rectangle(img, (ox + c * cell, oy + r * cell), (ox + (c + 1) * cell, oy + (r + 1) * cell), val, -1)
        cv2.rectangle(img, (ox, oy), (ox + 3 * cell, oy + 3 * cell), 20, 2)
    elif idx == 4:
        desc = "Đồ thị đường (Line Plot) đa chuỗi tín hiệu"
        cv2.rectangle(img, (28, 24), (234, 224), 40, 2)
        for g in range(60, 220, 32):
            cv2.line(img, (28, g), (234, g), 205, 1)
            cv2.line(img, (g, 24), (g, 224), 205, 1)
        xs = np.linspace(34, 228, 40).astype(np.int32)
        y1 = (125 - 55 * np.sin((xs - 34) / 28.0)).astype(np.int32)
        y2 = (145 + 42 * np.cos((xs - 34) / 22.0)).astype(np.int32)
        pts1 = np.column_stack([xs, y1]).reshape((-1, 1, 2))
        pts2 = np.column_stack([xs, y2]).reshape((-1, 1, 2))
        cv2.polylines(img, [pts1], False, 25, 2, cv2.LINE_AA)
        cv2.polylines(img, [pts2], False, 105, 2, cv2.LINE_AA)
        for px, py in zip(xs[::4], y1[::4]):
            cv2.circle(img, (int(px), int(py)), 4, 20, -1, cv2.LINE_AA)
    elif idx == 5:
        desc = "Sơ đồ mạch in điện tử (PCB Traces & Pads)"
        img[:] = 45
        pads = [(45, 50), (45, 128), (45, 205), (210, 50), (210, 128), (210, 205), (128, 90), (128, 168)]
        routes = [
            [(45, 50), (95, 50), (128, 90), (170, 90), (210, 50)],
            [(45, 128), (85, 128), (128, 168), (210, 128)],
            [(45, 205), (128, 205), (128, 168), (175, 205), (210, 205)],
        ]
        for route in routes:
            pts = np.array(route, np.int32).reshape((-1, 1, 2))
            cv2.polylines(img, [pts], False, 205, 4, cv2.LINE_AA)
        cv2.rectangle(img, (104, 108), (152, 148), 160, -1)
        cv2.rectangle(img, (104, 108), (152, 148), 235, 2)
        for px, py in pads:
            cv2.circle(img, (px, py), 10, 235, -1, cv2.LINE_AA)
            cv2.circle(img, (px, py), 4, 45, -1, cv2.LINE_AA)
    elif idx == 6:
        desc = "Bảng kiểm tra thị lực & độ phân giải ký tự (Typography Chart)"
        scales = [1.3, 0.95, 0.72, 0.55, 0.42]
        texts = ["XLAS 2026", "PSNR SSIM", "GAUSSIAN 3x3", "MEDIAN FILTER 5x5", "BILATERAL EDGE PRESERVE"]
        ys = [55, 102, 142, 178, 210]
        for sc, tx, yp in zip(scales, texts, ys):
            cv2.putText(img, tx, (22, yp), cv2.FONT_HERSHEY_SIMPLEX, sc, 25, max(1, int(sc * 2)), cv2.LINE_AA)
        cv2.rectangle(img, (12, 12), (244, 244), 45, 2)
    else:
        desc = "Bảng dữ liệu ma trận & ký hiệu toán học"
        for r in range(6):
            y_pos = 32 + r * 34
            cv2.line(img, (20, y_pos), (236, y_pos), 50, 1 + (1 if r in (0, 1, 5) else 0))
        for c in range(4):
            x_pos = 20 + c * 72
            cv2.line(img, (x_pos, 32), (x_pos, 202), 50, 1)
        headers = ["Filter", "k=3", "k=5"]
        for c, h_txt in enumerate(headers):
            cv2.putText(img, h_txt, (28 + c * 72, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.48, 15, 1, cv2.LINE_AA)
        rows = [
            ("Mean", "31.2", "28.4"),
            ("Gauss", "33.5", "30.8"),
            ("Median", "35.1", "32.9"),
            ("Bilat", "34.2", "33.1"),
        ]
        for r, row_vals in enumerate(rows):
            for c, val in enumerate(row_vals):
                cv2.putText(img, val, (28 + c * 72, 90 + r * 34), cv2.FONT_HERSHEY_SIMPLEX, 0.45, 35, 1, cv2.LINE_AA)

    return img, desc


def _create_texture_image(idx: int, size: int = IMAGE_SIZE) -> tuple[np.ndarray, str]:
    """Tạo 8 ảnh thuộc nhóm Kết cấu & Hoa văn tuần hoàn (idx: 0..7)."""
    y, x = np.mgrid[:size, :size].astype(np.float64)

    if idx == 0:
        desc = "Sóng giao thoa hình sin 2 chiều (2D Sinusoidal Interference)"
        pattern = (
            128
            + 52 * np.sin(2 * np.pi * x / 28.0 + 2 * np.pi * y / 36.0)
            + 42 * np.cos(2 * np.pi * x / 22.0 - 2 * np.pi * y / 28.0)
        )
        img = np.clip(pattern, 20, 235).astype(np.uint8)
    elif idx == 1:
        desc = "Kết cấu tường gạch xếp lệch tầng (Brick Wall Texture)"
        img = np.full((size, size), 215, dtype=np.uint8)  # Mạch vữa sáng
        brick_h, brick_w, mortar = 28, 56, 4
        rng = np.random.default_rng(201)
        for row in range(size // brick_h + 1):
            y0 = row * brick_h
            y1 = min(size, y0 + brick_h - mortar)
            offset = (brick_w // 2) if (row % 2 == 1) else 0
            for col in range(-1, size // brick_w + 2):
                x0 = max(0, col * brick_w + offset)
                x1 = min(size, (col + 1) * brick_w + offset - mortar)
                if x1 > x0 and y1 > y0:
                    shade = int(rng.integers(75, 145))
                    img[y0:y1, x0:x1] = shade
    elif idx == 2:
        desc = "Kết cấu sợi dệt đan chéo (Woven Fabric Mesh)"
        wx = np.sin(2 * np.pi * x / 16.0)
        wy = np.sin(2 * np.pi * y / 16.0)
        weave = 128 + 55 * wx * (wy > 0) + 55 * wy * (wx <= 0) + 20 * np.cos(2 * np.pi * (x + y) / 32.0)
        img = np.clip(weave, 30, 230).astype(np.uint8)
    elif idx == 3:
        desc = "Vân gỗ tự nhiên đồng tâm lệch trục (Wood Grain Rings)"
        cx, cy = -40.0, 128.0
        r = np.sqrt((x - cx) ** 2 + 1.8 * (y - cy) ** 2)
        turbulence = 6.5 * np.sin(x / 18.0) * np.cos(y / 24.0)
        grain = 135 + 68 * np.sin((r + turbulence) / 3.8)
        img = np.clip(grain, 45, 225).astype(np.uint8)
    elif idx == 4:
        desc = "Cấu trúc tổ ong lục giác đều (Hexagonal Honeycomb)"
        img = np.full((size, size), 55, dtype=np.uint8)
        dx_hex, dy_hex = 32, 28
        for row in range(-1, size // dy_hex + 2):
            for col in range(-1, size // dx_hex + 2):
                cx = col * dx_hex + (dx_hex // 2 if row % 2 else 0)
                cy = row * dy_hex
                cv2.circle(img, (cx, cy), 12, 195, -1, cv2.LINE_AA)
                cv2.circle(img, (cx, cy), 8, 125, -1, cv2.LINE_AA)
    elif idx == 5:
        desc = "Vân đá cẩm thạch biến thiên tần số (Marble Vein Pattern)"
        vein = np.sin(x / 16.0 + 3.2 * np.sin(y / 22.0 + 1.5 * np.cos(x / 28.0)))
        marble = 145 + 75 * vein
        img = np.clip(marble, 35, 235).astype(np.uint8)
    elif idx == 6:
        desc = "Tập hợp các gói sóng Gabor đa hướng (Multi-orientation Gabor Patches)"
        img = np.full((size, size), 128, dtype=np.uint8)
        angles = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
        centers = [(68, 68), (188, 68), (68, 188), (188, 188)]
        for theta, (cx, cy) in zip(angles, centers):
            xr = (x - cx) * np.cos(theta) + (y - cy) * np.sin(theta)
            yr = -(x - cx) * np.sin(theta) + (y - cy) * np.cos(theta)
            env = np.exp(-(xr**2 + yr**2) / (2 * 34.0**2))
            gabor = 95 * env * np.cos(2 * np.pi * xr / 14.0)
            img = np.clip(img.astype(np.float64) + gabor, 20, 235).astype(np.uint8)
    else:
        desc = "Cấu trúc tế bào Voronoi đa giác (Voronoi Cellular Texture)"
        rng = np.random.default_rng(208)
        pts = rng.uniform(16, size - 16, size=(28, 2))
        vals = rng.integers(55, 225, size=28)
        # Tính khoảng cách tới các tâm Voronoi
        dists = np.sqrt((x[..., None] - pts[:, 0]) ** 2 + (y[..., None] - pts[:, 1]) ** 2)
        nearest = np.argmin(dists, axis=-1)
        sorted_d = np.sort(dists, axis=-1)
        border = (sorted_d[..., 1] - sorted_d[..., 0]) < 2.2
        img = vals[nearest].astype(np.uint8)
        img[border] = 30

    return img, desc


def _create_medical_bio_image(idx: int, size: int = IMAGE_SIZE) -> tuple[np.ndarray, str]:
    """Tạo 8 ảnh thuộc nhóm Ảnh Y sinh & Vi cấu trúc mô phỏng (idx: 0..7)."""
    img = np.full((size, size), 20, dtype=np.uint8)
    y, x = np.mgrid[:size, :size].astype(np.float64)

    if idx == 0:
        desc = "Mô hình cắt lớp sọ não Shepp-Logan Phantom chuẩn y khoa"
        cv2.ellipse(img, (128, 128), (86, 110), 0, 0, 360, 235, -1, cv2.LINE_AA)
        cv2.ellipse(img, (128, 128), (78, 102), 0, 0, 360, 115, -1, cv2.LINE_AA)
        cv2.ellipse(img, (106, 128), (22, 48), 18, 0, 360, 60, -1, cv2.LINE_AA)
        cv2.ellipse(img, (150, 128), (22, 48), -18, 0, 360, 60, -1, cv2.LINE_AA)
        cv2.ellipse(img, (128, 72), (18, 22), 0, 0, 360, 165, -1, cv2.LINE_AA)
        cv2.circle(img, (128, 182), 14, 185, -1, cv2.LINE_AA)
        cv2.circle(img, (98, 188), 7, 210, -1, cv2.LINE_AA)
        cv2.circle(img, (158, 188), 7, 210, -1, cv2.LINE_AA)
    elif idx == 1:
        desc = "Ảnh hiển vi tế bào hồng cầu lõm hai mặt (Red Blood Cells)"
        img[:] = 210
        cells = [
            (65, 65, 28), (145, 58, 26), (205, 92, 25),
            (75, 145, 30), (148, 138, 27), (60, 210, 24),
            (132, 205, 28), (202, 190, 26),
        ]
        for cx, cy, rad in cells:
            r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2) / rad
            mask = r <= 1.0
            # Hồ sơ tế bào hồng cầu: viền đậm hơn, tâm sáng hơn
            profile = 90 + 65 * np.exp(-((r - 0.0) ** 2) / 0.18) - 35 * np.exp(-((r - 0.72) ** 2) / 0.08)
            img[mask] = np.clip(profile[mask], 55, 180).astype(np.uint8)
    elif idx == 2:
        desc = "Ảnh đáy mắt và hệ thống mạch máu võng mạc (Retinal Fundus)"
        img[:] = 18
        disk_r = np.sqrt((x - 128) ** 2 + (y - 128) ** 2)
        fundus_mask = disk_r <= 112
        fundus_val = 145 - 0.35 * disk_r
        img[fundus_mask] = np.clip(fundus_val[fundus_mask], 65, 160).astype(np.uint8)
        # Đĩa thị (Optic Disc)
        cv2.circle(img, (72, 128), 18, 232, -1, cv2.LINE_AA)
        # Các nhánh mạch máu
        branches = [
            [(72, 128), (105, 92), (148, 68), (195, 58)],
            [(105, 92), (138, 102), (182, 92)],
            [(72, 128), (108, 162), (154, 185), (202, 192)],
            [(108, 162), (145, 148), (190, 155)],
        ]
        for br in branches:
            pts = np.array(br, np.int32).reshape((-1, 1, 2))
            cv2.polylines(img, [pts], False, 48, 3, cv2.LINE_AA)
    elif idx == 3:
        desc = "Ảnh X-quang mô phỏng cấu trúc khớp xương (Bone Joint X-Ray)"
        img[:] = 28
        # Mô mềm bao quanh
        soft_mask = np.abs(x - 128) < (68 + 10 * np.sin(y / 40.0))
        img[soft_mask] = 72
        # Xương trên & xương dưới
        cv2.rectangle(img, (106, 15), (150, 102), 205, -1)
        cv2.ellipse(img, (128, 104), (36, 22), 0, 0, 360, 220, -1, cv2.LINE_AA)
        cv2.rectangle(img, (114, 15), (142, 95), 145, -1)  # Tủy xương
        cv2.ellipse(img, (128, 152), (38, 20), 0, 0, 360, 215, -1, cv2.LINE_AA)
        cv2.rectangle(img, (108, 154), (148, 240), 200, -1)
        cv2.rectangle(img, (116, 162), (140, 240), 140, -1)
        img = cv2.GaussianBlur(img, (5, 5), 1.2)
    elif idx == 4:
        desc = "Mô hình siêu âm nang dịch và vùng phản âm sáng (Ultrasound Phantom)"
        base = 115 + 15 * np.sin(y / 28.0) + 10 * np.cos(x / 32.0)
        img = np.clip(base, 70, 165).astype(np.uint8)
        # Nang trống âm (Anechoic cyst) kèm tăng sáng phía sau
        cv2.circle(img, (92, 110), 32, 28, -1, cv2.LINE_AA)
        cv2.rectangle(img, (64, 142), (120, 225), 162, -1)
        cv2.circle(img, (92, 110), 32, 28, -1, cv2.LINE_AA)
        # Nốt tăng âm (Hyperechoic lesion) kèm bóng cản âm
        cv2.circle(img, (175, 105), 24, 228, -1, cv2.LINE_AA)
        cv2.rectangle(img, (154, 129), (196, 225), 48, -1)
        cv2.circle(img, (175, 105), 24, 228, -1, cv2.LINE_AA)
    elif idx == 5:
        desc = "Ảnh hiển vi huỳnh quang nhân tế bào (Fluorescence Nuclei)"
        img[:] = 22
        rng = np.random.default_rng(505)
        for _ in range(22):
            cx = int(rng.integers(28, size - 28))
            cy = int(rng.integers(28, size - 28))
            rx = int(rng.integers(10, 20))
            ry = int(rng.integers(8, 18))
            ang = int(rng.integers(0, 180))
            intensity = int(rng.integers(145, 240))
            cv2.ellipse(img, (cx, cy), (rx, ry), ang, 0, 360, intensity, -1, cv2.LINE_AA)
            cv2.circle(img, (cx + 2, cy - 2), max(2, rx // 4), min(255, intensity + 30), -1, cv2.LINE_AA)
    elif idx == 6:
        desc = "Ảnh cắt lớp CT lồng ngực mô phỏng (Thoracic CT Phantom)"
        img[:] = 20
        cv2.ellipse(img, (128, 132), (104, 78), 0, 0, 360, 165, -1, cv2.LINE_AA)
        # Hai lá phổi (mức xám thấp)
        cv2.ellipse(img, (86, 128), (38, 52), 10, 0, 360, 42, -1, cv2.LINE_AA)
        cv2.ellipse(img, (170, 128), (38, 52), -10, 0, 360, 42, -1, cv2.LINE_AA)
        # Tim & cột sống
        cv2.circle(img, (122, 122), 24, 190, -1, cv2.LINE_AA)
        cv2.circle(img, (128, 178), 15, 242, -1, cv2.LINE_AA)
        # Các mạch máu phổi nhỏ
        for px, py in [(78, 110), (92, 135), (75, 148), (165, 112), (178, 138), (162, 150)]:
            cv2.circle(img, (px, py), 4, 185, -1, cv2.LINE_AA)
    else:
        desc = "Vi cấu trúc sợi cơ vân và màng bao (Striated Muscle Microstructure)"
        striation = 135 + 45 * np.sin(2 * np.pi * x / 10.0 + 0.35 * np.sin(y / 14.0))
        img = np.clip(striation, 55, 215).astype(np.uint8)
        for by in [64, 128, 192]:
            y_curve = (by + 6 * np.sin(x / 25.0)).astype(np.int32)
            pts = np.column_stack([np.arange(size), y_curve]).reshape((-1, 1, 2))
            cv2.polylines(img, [pts], False, 35, 4, cv2.LINE_AA)

    return img, desc


def compute_edge_density(image: np.ndarray) -> float:
    """Tính mật độ biên cạnh của ảnh bằng toán tử Sobel chuẩn hóa."""
    gx = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.sqrt(gx**2 + gy**2)
    return float(np.mean(mag > 60.0))


def generate_full_dataset(base_dir: str) -> pd.DataFrame:
    """
    Khởi tạo toàn bộ 40 ảnh sạch thuộc 5 nhóm nội dung (mỗi nhóm 8 ảnh)
    và lưu các mẫu ảnh nhiễu đại diện.
    """
    clean_dir = os.path.join(base_dir, "data", "clean")
    noisy_dir = os.path.join(base_dir, "data", "noisy_samples")
    os.makedirs(clean_dir, exist_ok=True)
    os.makedirs(noisy_dir, exist_ok=True)

    categories = [
        ("geometric", "Hình học & Biên sắc nét", _create_geometric_image),
        ("natural", "Phong cảnh & Chuyển sắc", _create_natural_image),
        ("text_chart", "Văn bản & Biểu đồ nét mảnh", _create_text_chart_image),
        ("texture", "Kết cấu & Hoa văn tuần hoàn", _create_texture_image),
        ("medical_bio", "Y sinh & Vi cấu trúc", _create_medical_bio_image),
    ]

    records = []
    img_counter = 1

    for cat_code, cat_name_vi, generator_fn in categories:
        for sub_idx in range(8):
            img, desc = generator_fn(sub_idx, size=IMAGE_SIZE)
            image_id = f"clean_{img_counter:02d}"
            filename = f"{image_id}_{cat_code}_{sub_idx + 1:02d}.png"
            filepath = os.path.join(clean_dir, filename)
            cv2.imwrite(filepath, img)

            # Lưu các phiên bản nhiễu mẫu cho ảnh đầu tiên của mỗi nhóm (5 ảnh x 6 mức nhiễu = 30 mẫu nhiễu)
            if sub_idx == 0:
                for n_cfg in NOISE_CONFIGS:
                    noisy_img = apply_noise_by_config(img, n_cfg, seed=100 + img_counter)
                    noisy_fname = f"{image_id}_{cat_code}_{n_cfg['id']}.png"
                    cv2.imwrite(os.path.join(noisy_dir, noisy_fname), noisy_img)

            rel_filepath = os.path.join("data", "clean", filename)
            records.append({
                "image_id": image_id,
                "index": img_counter,
                "filename": filename,
                "filepath": rel_filepath,
                "category_code": cat_code,
                "category_name": cat_name_vi,
                "description": desc,
                "height": int(img.shape[0]),
                "width": int(img.shape[1]),
                "mean_intensity": round(float(np.mean(img)), 2),
                "std_intensity": round(float(np.std(img)), 2),
                "edge_density": round(compute_edge_density(img), 4),
            })
            img_counter += 1

    df_meta = pd.DataFrame(records)
    meta_path = os.path.join(base_dir, "data", "metadata.csv")
    df_meta.to_csv(meta_path, index=False, encoding="utf-8-sig")
    return df_meta
