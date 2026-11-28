"""
tests/test_ground_plane.py

Unit tests for decimated RANSAC floor estimation and drop-off detector.
"""

import numpy as np
import pytest
from spatial_engine.ground_plane_ransac import GroundPlaneRANSAC

def test_flat_floor_ransac():
    ransac = GroundPlaneRANSAC(
        roi_bottom_fraction=0.30,
        decimation_stride=4,
        max_iterations=40,
        drop_off_threshold_m=0.15
    )

    # Generate synthetic flat ground points in gravity-aligned frame
    # Ground plane is at Y = 0.0
    num_pts = 2000
    x = np.random.uniform(-1.5, 1.5, num_pts)
    z = np.random.uniform(0.8, 5.0, num_pts)
    y = np.random.normal(0.0, 0.015, num_pts) # Small sensor noise around 0

    pts_world = np.column_stack((x, y, z))

    plane = ransac.fit_floor_plane_ransac(pts_world)
    assert plane is not None
    a, b, c, d = plane

    # Upward normal vector should be predominantly along Y (b > 0.90)
    assert b > 0.90
    assert abs(d) < 0.05

    # Should detect no drop-offs on flat floor
    is_drop, drop_depth, _ = ransac.detect_drop_off(pts_world, plane)
    assert not is_drop

def test_drop_off_step_down():
    ransac = GroundPlaneRANSAC(drop_off_threshold_m=0.15)

    # Normal floor for 0.8m <= Z <= 1.4m
    x_near = np.random.uniform(-0.4, 0.4, 500)
    z_near = np.random.uniform(0.8, 1.4, 500)
    y_near = np.zeros(500)

    # 25cm downward drop for Z > 1.4m (curb or stairs down)
    x_far = np.random.uniform(-0.4, 0.4, 500)
    z_far = np.random.uniform(1.4, 2.5, 500)
    y_far = np.full(500, -0.25) # 25 cm below floor plane

    pts_world = np.vstack([
        np.column_stack((x_near, y_near, z_near)),
        np.column_stack((x_far, y_far, z_far))
    ])

    plane = (0.0, 1.0, 0.0, 0.0) # Ground plane at Y=0
    is_drop, drop_depth, min_dist = ransac.detect_drop_off(pts_world, plane)

    assert is_drop
    assert drop_depth >= 0.20
    assert min_dist <= 1.5
