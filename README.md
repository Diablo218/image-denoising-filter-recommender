# Spatial Image Denoising & Rule-Based Filter Recommender

A reproducible Computer Vision benchmark and interactive Streamlit application comparing **4 classical spatial filters** (`Mean`, `Gaussian`, `Median`, `Bilateral`) across **3 kernel sizes** (`3×3`, `5×5`, `7×7`) — implemented in **both pure vectorized NumPy and optimized OpenCV** — paired with a blind, feature-driven **Filter Recommender System**.

Evaluated across **4,140 total filter runs** spanning both a controlled 40-image multi-category benchmark and an **unseen 15-image real photographic / document / scientific hold-out suite** (`scikit-image.data`), measuring **MSE, PSNR, SSIM, EPI, Laplacian Sharpness Retention, Canny Edge F1, and runtime latency**.

---

## Key Highlights

- **Dual Filter Implementations:** Every filter (`Mean`, `Gaussian`, `Median`, `Bilateral`) is implemented both from scratch with vectorized NumPy (`sliding_window_view`) and with OpenCV (`cv2`), with automated `pytest` tests verifying numerical equivalence (`mean interior diff < 1 gray level`).
- **Comprehensive Edge & Sharpness Metrics:** Beyond PSNR and SSIM, `src/metrics.py` measures **Laplacian Edge Preservation Index (EPI)**, **Laplacian Variance Sharpness Retention Ratio**, and **Canny Edge Preservation F1** to rigorously quantify the denoising-vs-blurring trade-off.
- **Unseen Real-Image Hold-out Validation:** Rules are evaluated blind on **15 real images** (`camera`, `coins`, `astronaut`, `cat`, `coffee`, `moon`, `page`, `text`, `brick`, `grass`, `gravel`, `clock`, `rocket`, `hubble_deep_field`, `cell`) across **7 noise configurations** including **Mixed Noise (AWGN + Salt & Pepper)**, achieving a **median PSNR gap of only `0.57 dB`** (mean `1.01 dB`) relative to the per-image Oracle best filter.
- **Honest Failure-Mode Analysis:** Documents exact edge cases where blind heuristics fail (heavy AWGN boundary clipping at $\sigma = 50$ and rough stochastic textures like `grass`/`gravel`).
- **One-Command Reproducibility & Verification:** `python main_pipeline.py` regenerates all tables, JSON metrics, and 11 figures; `pytest -v` verifies filter math, metric identities, and exact table reproducibility (`diff = 0`).

---

## Benchmark Results

### 1. Curated 40-Image Benchmark (5 Content Categories × 256×256 Grayscale, 2,880 Runs)

Best-performing filter × kernel per noise configuration (mean ± std across 40 images):

| Noise Configuration | Best Filter & Kernel | Noisy PSNR (dB) | Filtered PSNR (dB) | SSIM | EPI | Canny F1 | Sharpness Ratio | Runtime (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Gaussian ($\sigma = 10$) | **Bilateral 5×5** | 28.19 | **35.39 ± 2.48** | 0.934 | 0.865 | 0.752 | 0.81× | 0.28 |
| Gaussian ($\sigma = 25$) | **Bilateral 7×7** | 20.67 | **30.19 ± 1.95** | 0.826 | 0.687 | 0.654 | 2.31× | 0.45 |
| Gaussian ($\sigma = 50$) | **Gaussian 7×7** | 15.31 | **23.59 ± 3.53** | 0.664 | 0.324 | 0.436 | 0.59× | 0.02 |
| Salt & Pepper ($p = 2\%$) | **Median 3×3** | 21.70 | **38.69 ± 9.90** | 0.974 | 0.897 | 0.858 | 0.91× | 0.02 |
| Salt & Pepper ($p = 5\%$) | **Median 3×3** | 17.77 | **35.77 ± 8.47** | 0.971 | 0.855 | 0.820 | 0.97× | 0.02 |
| Salt & Pepper ($p = 15\%$) | **Median 5×5** | 13.01 | **30.42 ± 7.83** | 0.941 | 0.679 | 0.687 | 1.06× | 0.14 |

![PSNR and SSIM Benchmark](outputs/figures/fig06_psnr_ssim_by_noise_and_filter.png)

### 2. Unseen Real-Image Hold-out Benchmark (15 Real Images × 7 Noise Levels, 1,260 Runs)

Evaluated blind with `recommend_filter(noisy_img, user_noise_type="auto")` across `105` test cases (`6` pure noise + `1` mixed noise $\sigma=15, p=3\%$):

| Metric | Result |
| :--- | :---: |
| Blind Noise-Type Accuracy (all 7 configs incl. Mixed) | **80.95%** (`85 / 105`) |
| Mixed Noise Detection (`σ=15 + S&P 3%`) | **100.0%** (`15 / 15`) |
| Median PSNR Gap to Per-Image Oracle Best Filter | **0.57 dB** |
| Mean PSNR Gap to Per-Image Oracle Best Filter | **1.01 dB** |

![Real Hold-out Evaluation](outputs/figures/fig11_real_holdout_and_failures.png)

<details>
<summary>View Additional Visual Analysis Figures (Kernel Trade-off, Histograms, Runtime, Category Heatmap)</summary>

![Visual Filter Comparison](outputs/figures/fig04_filters_comparison_visual.png)
![Kernel Size Tradeoff](outputs/figures/fig07_kernel_size_quantitative_curves.png)
![Runtime Comparison](outputs/figures/fig08_processing_time_comparison.png)
![Category Heatmap](outputs/figures/fig09_category_heatmap_psnr.png)

</details>

---

## Failure-Mode Analysis & Limitations

Evaluating on unseen photographic, document, and texture images surfaced three concrete failure modes of lightweight blind heuristics:

1. **Heavy Gaussian Clipping vs. Impulse Spikes (`gauss_50`):** At $\sigma = 50$, continuous Gaussian tails saturate into exact `0` and `255` bins, mimicking impulse spikes and causing `14 / 15` real images at $\sigma = 50$ to be labeled `mixed` (routing to `Median 5×5` instead of `Gaussian 7×7`, adding up to `4.35 dB` gap on smooth scenes like `real_clock`).
2. **Rough Stochastic Natural Textures (`grass`, `gravel`):** High-frequency organic textures naturally have low local median-agreement (`unchanged_ratio < 0.42`) even without Gaussian noise, causing pure Salt & Pepper on these 2 textures (`6` cases) to route to `mixed` — though `Median` is still correctly selected.
3. **Fine-Stroke Erosion Under Large Kernels:** On thin-stroke documents (`real_page`) and dense brickwork (`real_brick`) at `15%` S&P noise, `Median 5×5` oversmooths fine detail compared to `Median 3×3` (`~4.2 dB` gap to Oracle). Adaptive switching median or non-local means / BM3D is a natural next step.

---

## Project Structure

```text
image-denoising-filter-recommender/
├── app.py                        # Interactive Streamlit demo (Real Hold-out, Curated 40, Custom Upload)
├── main_pipeline.py              # Single-command reproducible benchmark (4,140 runs + 11 figures)
├── src/
│   ├── dataset_generator.py      # 40-image controlled 5-category benchmark generator
│   ├── real_benchmark.py         # 15-image real photographic/scientific hold-out loader (skimage.data)
│   ├── noise_models.py           # Reproducible AWGN, Salt & Pepper, and Mixed noise models
│   ├── spatial_filters.py        # Mean, Gaussian, Median, Bilateral (NumPy manual + OpenCV)
│   ├── metrics.py                # MSE, PSNR, SSIM, EPI, Laplacian Sharpness, Canny Edge F1
│   ├── recommender.py            # Blind statistical feature extractor & filter recommendation rules
│   └── visualizer.py             # High-DPI plotting utilities
├── outputs/
│   ├── figures/                  # 11 analytical figures (fig01 .. fig11)
│   └── tables/                   # Reproducible CSV summaries & benchmark_sot.json
├── tests/
│   └── test_denoising.py         # Automated pytest verification suite (8 tests)
├── requirements.txt
└── LICENSE
```

---

## Quick Start

```bash
git clone https://github.com/Diablo218/image-denoising-filter-recommender.git
cd image-denoising-filter-recommender
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Reproduce all 4,140 benchmark runs, tables & figures
python main_pipeline.py

# 2. Run automated verification tests
pytest -v

# 3. Launch the interactive Streamlit demo
streamlit run app.py
```

---

## References

- Gonzalez, R. C., & Woods, R. E. (2018). *Digital Image Processing* (4th ed.). Pearson.
- Tomasi, C., & Manduchi, R. (1998). *Bilateral Filtering for Gray and Color Images*. ICCV 1998.
- Wang, Z., Bovik, A. C., Sheikh, H. R., & Simoncelli, E. P. (2004). *Image Quality Assessment: From Error Visibility to Structural Similarity*. IEEE TIP, 13(4), 600–612.
- Immerkaer, J. (1996). *Fast Noise Variance Estimation*. Computer Vision and Image Understanding, 64(2), 300–302.

---

## Author

**Nguyen Dinh Khoi** ([@Diablo218](https://github.com/Diablo218))

Licensed under the [MIT License](LICENSE).
