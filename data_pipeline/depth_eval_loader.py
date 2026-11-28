"""
data_pipeline/depth_eval_loader.py

Metric Depth Dataset Loader & Formatter.
Processes NYU Depth V2 (indoor) and KITTI / DIODE (outdoor) RGB-D image pairs.
Standardizes depth ground truth into 16-bit millimeter PNGs and .npy float32 metric matrices.
"""

import os
import numpy as np
import cv2

class MetricDepthProcessor:
    """
    Standardizes metric depth maps for evaluation and training.
    Normalizes depth to float32 meters and 16-bit millimeter PNG format.
    """
    def __init__(self, max_depth_m: float = 10.0):
        self.max_depth_m = max_depth_m

    def load_kitti_depth(self, png_path: str) -> np.ndarray:
        """
        Loads standard KITTI 16-bit depth PNG:
        depth_in_meters = depth_png / 256.0
        """
        depth_raw = cv2.imread(png_path, cv2.IMREAD_UNCHANGED)
        if depth_raw is None:
            raise FileNotFoundError(f"Cannot load KITTI depth at: {png_path}")
        depth_m = depth_raw.astype(np.float32) / 256.0
        depth_m[depth_m > self.max_depth_m] = 0.0
        return depth_m

    def save_standardized_16bit_depth(self, depth_m: np.ndarray, output_path: str):
        """
        Saves float32 metric depth array as 16-bit millimeter PNG:
        1 unit = 1 mm. Max range: 65.535 meters.
        """
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        depth_mm = np.clip(depth_m * 1000.0, 0, 65535).astype(np.uint16)
        cv2.imwrite(output_path, depth_mm)

    def save_metric_npy(self, depth_m: np.ndarray, output_path: str):
        """Saves as raw float32 metric NumPy matrix."""
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        np.save(output_path, depth_m.astype(np.float32))
