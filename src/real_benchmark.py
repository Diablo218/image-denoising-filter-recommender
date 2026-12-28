"""Built-in real photographic & scientific hold-out image benchmark loader.

Uses public standard images bundled in `scikit-image.data` (no external download required)
so the rule-based filter recommender and spatial filters can be evaluated on real-world
textures, documents, portraits, astronomy, and microscopy images never used during rule design.
"""

from __future__ import annotations

import os
import cv2
import numpy as np
import pandas as pd
from skimage import data as skdata


REAL_IMAGE_SPECS = [
    ("real_camera", "camera", "Photo / Portrait", "Cameraman classic grayscale benchmark"),
    ("real_coins", "coins", "Photo / Objects", "Greek coins with sharp metallic rims"),
    ("real_astronaut", "astronaut", "Photo / Portrait", "Astronaut portrait (converted to grayscale)"),
    ("real_cat", "cat", "Photo / Animal", "Cat fur fine high-frequency texture"),
    ("real_coffee", "coffee", "Photo / Still Life", "Coffee cup with specular highlights"),
    ("real_moon", "moon", "Astronomy", "Lunar surface craters & low-contrast terrain"),
    ("real_page", "page", "Document", "Scanned printed book page with uneven lighting"),
    ("real_text", "text", "Document", "High-contrast small printed text"),
    ("real_brick", "brick", "Texture", "Periodic brick wall texture"),
    ("real_grass", "grass", "Texture", "Natural grass stochastic texture"),
    ("real_gravel", "gravel", "Texture", "High-frequency gravel stones texture"),
    ("real_clock", "clock", "Photo / Objects", "Motion-blurred clock face"),
    ("real_rocket", "rocket", "Photo / Scene", "Rocket launch with smoke & bright highlights"),
    ("real_hubble", "hubble_deep_field", "Astronomy", "Hubble deep field point-like stars & galaxies"),
    ("real_cell", "cell", "Biomedical", "Microscopy biological cell structure"),
]


def _to_grayscale_256(img: np.ndarray, size: int = 256) -> np.ndarray:
    """Convert arbitrary skimage array to 256x256 uint8 grayscale cleanly."""
    arr = np.asarray(img)
    if arr.ndim == 3:
        if arr.shape[2] == 4:
            arr = arr[:, :, :3]
        arr = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    if arr.dtype != np.uint8:
        arr = arr.astype(np.float64)
        mn, mx = float(arr.min()), float(arr.max())
        if mx > mn:
            arr = (arr - mn) / (mx - mn) * 255.0
        arr = np.clip(np.round(arr), 0, 255).astype(np.uint8)
    # Center-crop to square before resizing to avoid aspect-ratio distortion
    h, w = arr.shape[:2]
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    cropped = arr[y0 : y0 + side, x0 : x0 + side]
    interp = cv2.INTER_AREA if side > size else cv2.INTER_CUBIC
    return cv2.resize(cropped, (size, size), interpolation=interp)


def build_real_holdout_dataset(base_dir: str, size: int = 256) -> pd.DataFrame:
    """Export the 15 real photographic & scientific benchmark images to data/real_holdout/."""
    out_dir = os.path.join(base_dir, "data", "real_holdout")
    os.makedirs(out_dir, exist_ok=True)

    rows = []
    for idx, (img_id, fn_name, domain, desc) in enumerate(REAL_IMAGE_SPECS, start=1):
        loader = getattr(skdata, fn_name, None)
        if loader is None:
            continue
        raw = loader()
        gray = _to_grayscale_256(raw, size=size)
        rel_path = os.path.join("data", "real_holdout", f"{img_id}.png")
        abs_path = os.path.join(base_dir, rel_path)
        cv2.imwrite(abs_path, gray)

        rows.append(
            {
                "index": idx,
                "image_id": img_id,
                "source_name": fn_name,
                "domain": domain,
                "description": desc,
                "width": size,
                "height": size,
                "mean_intensity": round(float(np.mean(gray)), 2),
                "std_intensity": round(float(np.std(gray)), 2),
                "filepath": rel_path,
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(base_dir, "data", "real_holdout_metadata.csv"), index=False, encoding="utf-8-sig")
    return df
