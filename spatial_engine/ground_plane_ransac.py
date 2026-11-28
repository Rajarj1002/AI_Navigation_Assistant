"""
spatial_engine/ground_plane_ransac.py

Decimated RANSAC Floor Plane Estimation & Drop-off / Curb Detector.
Solves the CPU bottleneck by cropping to the lower 30% ROI and decimating
the point cloud down to ~3,500 points. Fits a floor plane in < 3ms on edge CPUs
and triggers Tier 1 alerts upon detecting a >15cm sudden drop below the walking plane.
"""

import time
from typing import Optional, Tuple
import numpy as np

class GroundPlaneRANSAC:
    """
    Fits a continuous ground plane and detects negative obstacles (stairs down, curbs, drop-offs).
    """
    def __init__(
        self,
        fx: float = 500.0,
        fy: float = 500.0,
        cx: float = 320.0,
        cy: float = 240.0,
        roi_bottom_fraction: float = 0.30,
        decimation_stride: int = 4,
        max_iterations: int = 35,
        inlier_threshold_m: float = 0.04,
        drop_off_threshold_m: float = 0.15
    ):
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        self.roi_bottom_fraction = roi_bottom_fraction
        self.decimation_stride = decimation_stride
        self.max_iterations = max_iterations
        self.inlier_threshold_m = inlier_threshold_m
        self.drop_off_threshold_m = drop_off_threshold_m

        # Prior floor tracking to eliminate sparse-depth false drop-offs (Bug 1)
        self.consecutive_valid_floor_frames = 0
        self.sparse_void_counter = 0

    def extract_decimated_points(self, depth_map: np.ndarray) -> np.ndarray:
        """
        Crops lower 30% of depth map and decimates by stride.
        Vectorized pinhole back-projection produces an (N, 3) array of [X_c, Y_c, Z_c] in meters.
        """
        h, w = depth_map.shape[:2]
        y_start = int(h * (1.0 - self.roi_bottom_fraction))

        # Crop & decimate
        depth_roi = depth_map[y_start:h:self.decimation_stride, ::self.decimation_stride]
        if depth_roi.dtype == np.uint16:
            depth_roi_m = depth_roi.astype(np.float32) / 1000.0
        else:
            depth_roi_m = depth_roi.astype(np.float32)

        # Generate pixel grid for decimated slice
        v_indices, u_indices = np.mgrid[
            y_start:h:self.decimation_stride,
            0:w:self.decimation_stride
        ]

        # Filter valid depth range [0.5m, 6.0m]
        valid_mask = (depth_roi_m >= 0.5) & (depth_roi_m <= 6.0)
        z_c = depth_roi_m[valid_mask]
        if len(z_c) < 50:
            return np.empty((0, 3), dtype=np.float32)

        u = u_indices[valid_mask]
        v = v_indices[valid_mask]

        x_c = (u - self.cx) * z_c / self.fx
        y_c = (v - self.cy) * z_c / self.fy

        return np.column_stack((x_c, y_c, z_c))

    def fit_floor_plane_ransac(self, pts_world: np.ndarray) -> Optional[Tuple[float, float, float, float]]:
        """
        Fast vectorized RANSAC to find plane equation: A*X + B*Y + C*Z + D = 0.
        pts_world: (N, 3) array in gravity-aligned frame where Y is vertical height.
        Returns: (A, B, C, D) normalized plane coefficients.
        """
        n = pts_world.shape[0]
        if n < 100:
            return None

        best_inliers = 0
        best_plane = None

        # Pre-select random triplet indices for max_iterations in one shot
        sample_indices = np.random.randint(0, n, size=(self.max_iterations, 3))

        for i in range(self.max_iterations):
            idx = sample_indices[i]
            p1, p2, p3 = pts_world[idx[0]], pts_world[idx[1]], pts_world[idx[2]]

            v1 = p2 - p1
            v2 = p3 - p1
            normal = np.cross(v1, v2)
            norm = np.linalg.norm(normal)
            if norm < 1e-6:
                continue

            normal = normal / norm
            # Enforce upward normal: Y is up, so normal[1] should be positive
            if normal[1] < 0:
                normal = -normal

            # Floor normal should be primarily vertical (B > 0.70)
            if normal[1] < 0.70:
                continue

            d = -np.dot(normal, p1)

            # Vectorized point-to-plane distance
            distances = np.abs(np.dot(pts_world, normal) + d)
            inliers = np.count_nonzero(distances < self.inlier_threshold_m)

            if inliers > best_inliers:
                best_inliers = inliers
                best_plane = (float(normal[0]), float(normal[1]), float(normal[2]), float(d))

        return best_plane

    def detect_drop_off(
        self,
        pts_world: np.ndarray,
        plane_params: Optional[Tuple[float, float, float, float]]
    ) -> Tuple[bool, float, float]:
        """
        Detects sudden drop-offs (>15cm) or missing floor voids in the walking path ahead.
        Walking corridor: |X_w| <= 0.55m (human shoulder clearance), 0.8m <= Z_w <= 2.5m.
        Returns: (is_drop_off_detected, drop_depth_m, distance_ahead_m)
        """
        if pts_world.shape[0] == 0:
            self.sparse_void_counter = 0
            return False, 0.0, 0.0

        # Widen forward walking corridor to +-0.55m (1.1m total) for shoulder width (Fix Bug 7)
        x_w = pts_world[:, 0]
        y_w = pts_world[:, 1]
        z_w = pts_world[:, 2]

        corridor_mask = (np.abs(x_w) <= 0.55) & (z_w >= 0.8) & (z_w <= 2.5)
        corridor_pts = pts_world[corridor_mask]

        # Fix Bug 1: Eliminate false-positive drop-off factory from sparse depth.
        # Do NOT immediately return True. Check if a floor was recently confirmed.
        if corridor_pts.shape[0] < 20:
            # Missing depth points only indicate a true void if we previously had a solid ground floor
            # AND the void condition persists across multiple frames (>= 5 frames)
            if self.consecutive_valid_floor_frames >= 5:
                self.sparse_void_counter += 1
                if self.sparse_void_counter >= 5:
                    return True, 0.25, 1.2
            else:
                self.sparse_void_counter = 0
            return False, 0.0, 0.0

        # Reset sparse void counter since we have valid depth points
        self.sparse_void_counter = 0

        # Check for downward drop using RANSAC plane fit
        if plane_params is not None:
            a, b, c, d = plane_params
            normal = np.array([a, b, c], dtype=np.float32)
            # Signed distance: negative means point is BELOW the estimated floor plane
            signed_dist = np.dot(corridor_pts, normal) + d
            
            # Check for significant downward step
            drop_points = signed_dist[signed_dist < -self.drop_off_threshold_m]
            if len(drop_points) >= 15:
                max_drop = float(np.abs(np.min(drop_points)))
                min_dist = float(np.min(corridor_pts[:, 2]))
                return True, max_drop, min_dist

        # Check raw vertical coordinate relative to floor (Y_w = 0 is nominal floor)
        negative_y = corridor_pts[:, 1][corridor_pts[:, 1] < -self.drop_off_threshold_m]
        if len(negative_y) >= 15:
            max_drop = float(np.abs(np.min(negative_y)))
            min_dist = float(np.min(corridor_pts[:, 2]))
            return True, max_drop, min_dist

        # Update stable floor tracking
        self.consecutive_valid_floor_frames += 1
        return False, 0.0, 0.0
