"""
spatial_engine/percentile_depth.py

10th-20th Percentile Nearest Depth Sampler & 3D Pinhole Back-Projection.
Prevents background penetration errors on hollow objects (chairs, open doorways, thin poles)
by strictly measuring the physical surfaces closest to the user.
"""

from typing import Optional, Tuple
import numpy as np

class PercentileDepthSampler:
    """
    Samples the 10th to 20th percentile closest depth pixels within a 2D bounding box
    and projects the target into metric 3D camera space (X_c, Y_c, Z_c).
    """
    def __init__(
        self,
        fx: float = 500.0,
        fy: float = 500.0,
        cx: float = 320.0,
        cy: float = 240.0,
        min_depth_m: float = 0.25,
        max_depth_m: float = 8.0,
        percentile_low: float = 10.0,
        percentile_high: float = 20.0
    ):
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        self.min_depth_m = min_depth_m
        self.max_depth_m = max_depth_m
        self.percentile_low = percentile_low
        self.percentile_high = percentile_high

    def sample_bounding_box_depth(
        self,
        depth_map: np.ndarray,
        bbox_norm: Tuple[float, float, float, float]
    ) -> Optional[float]:
        """
        Samples nearest physical depth (in meters) within normalized bbox (xmin, ymin, xmax, ymax).
        Filters out 0-depth holes and background wall bleed-through.
        """
        h, w = depth_map.shape[:2]
        xmin, ymin, xmax, ymax = bbox_norm

        u1 = max(0, min(w - 1, int(xmin * w)))
        v1 = max(0, min(h - 1, int(ymin * h)))
        u2 = max(u1 + 1, min(w, int(xmax * w)))
        v2 = max(v1 + 1, min(h, int(ymax * h)))

        roi = depth_map[v1:v2, u1:u2]

        # Convert to meters if input is in millimeters (uint16)
        if roi.dtype == np.uint16:
            roi_m = roi.astype(np.float32) / 1000.0
        else:
            roi_m = roi.astype(np.float32)

        # Filter valid depth range (reject sensor noise and infinite voids)
        valid_mask = (roi_m >= self.min_depth_m) & (roi_m <= self.max_depth_m)
        valid_depths = roi_m[valid_mask]

        if len(valid_depths) < 10:
            return None

        # Sample the 10th to 20th percentile closest depths
        p_low = np.percentile(valid_depths, self.percentile_low)
        p_high = np.percentile(valid_depths, self.percentile_high)
        nearest_slice = valid_depths[(valid_depths >= p_low) & (valid_depths <= p_high)]

        if len(nearest_slice) == 0:
            return float(p_low)

        return float(np.median(nearest_slice))

    def backproject_pinhole(
        self,
        u_norm: float,
        v_norm: float,
        depth_m: float,
        image_width: int = 640,
        image_height: int = 480
    ) -> Tuple[float, float, float]:
        """
        Transforms 2D normalized pixel coordinates (u, v) and metric depth Z
        into 3D camera coordinates (X_c, Y_c, Z_c) using the pinhole model:
          Z = depth_m
          X = (u - cx) * Z / fx
          Y = (v - cy) * Z / fy
        """
        u_pixel = u_norm * image_width
        v_pixel = v_norm * image_height

        z_c = depth_m
        x_c = ((u_pixel - self.cx) * z_c) / self.fx
        y_c = ((v_pixel - self.cy) * z_c) / self.fy

        return x_c, y_c, z_c
