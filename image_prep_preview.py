#!/usr/bin/env python3
"""
Image prep preview — loads sample.jpg next to this file, runs a fixed preprocessing
pipeline with OpenCV, and writes PNG previews with Matplotlib (Python 3.8+).
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
SAMPLE_IMAGE = SCRIPT_DIR / "sample.jpg"
OUTPUT_DIR = SCRIPT_DIR / "output"


def ensure_output_dir() -> None:
    """Ensure the output directory exists before writing files."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def save_figure(path: Path, display: bool = True) -> None:
    """
    Save the current figure. When display is True, pop up a window without blocking
    (the script keeps going); those windows stay open until you close them or the script ends.
    When display is False, the figure is closed immediately after saving (no pop-up).
    """
    plt.savefig(path, bbox_inches="tight", dpi=150)
    if display:
        plt.show(block=False)
        plt.pause(0.05)  # yield so the window can appear before the next figure is created
    else:
        plt.close()
    print(f"✅ Saved: {path}")


# ---------------------------------------------------------------------------
# Load & display original (BGR → RGB for correct colors in Matplotlib)
# ---------------------------------------------------------------------------
def load_original(image_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """
    OpenCV loads JPEGs as BGR; Matplotlib expects RGB, so we convert or reds and blues swap.
    """
    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(8, 6))
    plt.imshow(img_rgb)
    plt.title("Original Image")
    plt.axis("off")
    save_figure(OUTPUT_DIR / "1_original.png")

    return img_bgr, img_rgb


# ---------------------------------------------------------------------------
# Grayscale
# ---------------------------------------------------------------------------
def export_grayscale(img_bgr: np.ndarray) -> np.ndarray:
    """
    Single channel intensity simplifies blurring, thresholding, and many CV steps
    that only depend on brightness, not color.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    plt.figure(figsize=(8, 6))
    plt.imshow(gray, cmap="gray")
    plt.title("Grayscale Image")
    plt.axis("off")
    save_figure(OUTPUT_DIR / "2_grayscale.png")

    return gray


# ---------------------------------------------------------------------------
# Resize
# ---------------------------------------------------------------------------
def export_resized(img_bgr: np.ndarray, width: int = 300, height: int = 300) -> np.ndarray:
    """
    Fixed size is useful for batching, thumbnails, or models that expect constant H×W.
    """
    resized_bgr = cv2.resize(img_bgr, (width, height), interpolation=cv2.INTER_AREA)
    resized_rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(6, 6))
    plt.imshow(resized_rgb)
    plt.title("Resized Image (300x300)")
    plt.axis("off")
    save_figure(OUTPUT_DIR / "3_resized.png")

    return resized_bgr


# ---------------------------------------------------------------------------
# Gaussian vs median blur
# ---------------------------------------------------------------------------
def export_blur_pair(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Gaussian blur averages with a bell-shaped weight (smooth denoise).
    Median blur takes the neighborhood median (robust to salt-and-pepper noise).
    """
    gaussian = cv2.GaussianBlur(gray, (5, 5), 0)
    median = cv2.medianBlur(gray, 5)

    plt.figure(figsize=(8, 6))
    plt.imshow(gaussian, cmap="gray")
    plt.title("Gaussian Blur")
    plt.axis("off")
    save_figure(OUTPUT_DIR / "4_gaussian_blur.png", display=False)

    plt.figure(figsize=(8, 6))
    plt.imshow(median, cmap="gray")
    plt.title("Median Blur")
    plt.axis("off")
    save_figure(OUTPUT_DIR / "4_median_blur.png", display=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(gaussian, cmap="gray")
    axes[0].set_title("Gaussian Blur")
    axes[0].axis("off")
    axes[1].imshow(median, cmap="gray")
    axes[1].set_title("Median Blur")
    axes[1].axis("off")
    plt.tight_layout()
    plt.show(block=False)
    plt.pause(0.05)

    return gaussian, median


# ---------------------------------------------------------------------------
# Binary threshold
# ---------------------------------------------------------------------------
def export_threshold(gray: np.ndarray, thresh_value: int = 127) -> np.ndarray:
    """
    Pixels above the cutoff become white, below become black — quick foreground/background split
    when contrast is simple.
    """
    _, binary = cv2.threshold(gray, thresh_value, 255, cv2.THRESH_BINARY)

    plt.figure(figsize=(8, 6))
    plt.imshow(binary, cmap="gray")
    plt.title("Thresholded Image")
    plt.axis("off")
    save_figure(OUTPUT_DIR / "5_threshold.png")

    return binary


# ---------------------------------------------------------------------------
# Normalize to 0.0–1.0
# ---------------------------------------------------------------------------
def export_normalized(gray: np.ndarray) -> np.ndarray:
    """Float range [0, 1] matches what many numerical pipelines expect."""
    normalized = gray.astype(np.float64) / 255.0

    plt.figure(figsize=(8, 6))
    plt.imshow(normalized, cmap="gray", vmin=0.0, vmax=1.0)
    plt.title("Normalized Image")
    plt.axis("off")
    save_figure(OUTPUT_DIR / "6_normalized.png")

    return normalized


# ---------------------------------------------------------------------------
# Single-sheet comparison (2×4 grid, seven panels)
# ---------------------------------------------------------------------------
def export_comparison_sheet(
    img_rgb: np.ndarray,
    gray: np.ndarray,
    resized_bgr: np.ndarray,
    gaussian: np.ndarray,
    median: np.ndarray,
    binary: np.ndarray,
    normalized: np.ndarray,
) -> None:
    """One figure with every intermediate result for a quick side-by-side look."""
    resized_rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    panels: list[tuple[np.ndarray, str, dict]] = [
        (img_rgb, "Original", {"cmap": None}),
        (gray, "Grayscale", {"cmap": "gray"}),
        (resized_rgb, "Resized (300×300)", {"cmap": None}),
        (gaussian, "Gaussian Blur", {"cmap": "gray"}),
        (median, "Median Blur", {"cmap": "gray"}),
        (binary, "Thresholded", {"cmap": "gray"}),
        (normalized, "Normalized", {"cmap": "gray", "vmin": 0.0, "vmax": 1.0}),
    ]

    for i, (data, title, kw) in enumerate(panels):
        r, c = divmod(i, 4)
        ax = axes[r, c]
        if kw.get("cmap") is None:
            ax.imshow(data)
        else:
            im_kw = {k: v for k, v in kw.items() if k != "cmap"}
            ax.imshow(data, cmap=kw["cmap"], **im_kw)
        ax.set_title(title)
        ax.axis("off")

    axes[1, 3].axis("off")

    plt.tight_layout()
    save_figure(OUTPUT_DIR / "0_full_comparison.png", display=True)


def main() -> None:
    if not SAMPLE_IMAGE.is_file():
        print(
            f"Error: '{SAMPLE_IMAGE.name}' was not found.\n"
            f"Put a JPEG named 'sample.jpg' here: {SCRIPT_DIR}\n"
            "Then run this script again.",
            file=sys.stderr,
        )
        sys.exit(1)

    ensure_output_dir()

    plt.ion()

    img_bgr, img_rgb = load_original(SAMPLE_IMAGE)
    gray = export_grayscale(img_bgr)
    resized_bgr = export_resized(img_bgr)
    gaussian, median = export_blur_pair(gray)
    binary = export_threshold(gray)
    normalized = export_normalized(gray)

    export_comparison_sheet(
        img_rgb,
        gray,
        resized_bgr,
        gaussian,
        median,
        binary,
        normalized,
    )

    print(f"\nFinished. PNGs are in: {OUTPUT_DIR}")
    if plt.get_fignums():
        print("Close all preview windows to exit.")
        plt.show(block=True)


if __name__ == "__main__":
    main()
