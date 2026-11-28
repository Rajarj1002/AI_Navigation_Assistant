"""
tests/test_percentile_depth.py

Unit tests for 10th-20th percentile nearest depth sampling.
Verifies rejection of background wall bleed-through on hollow objects (chairs, open doors).
"""

import numpy as np
import pytest
from spatial_engine.percentile_depth import PercentileDepthSampler

def test_hollow_chair_nearest_depth():
    sampler = PercentileDepthSampler(
        percentile_low=10.0,
        percentile_high=20.0,
        min_depth_m=0.3,
        max_depth_m=8.0
    )

    # 480x640 depth map
    depth_map = np.full((480, 640), 5000, dtype=np.uint16) # 5.0m background wall

    # Create hollow chair bounding box: rows 150..350, cols 200..400
    # Edges/frame of the chair are at 1.2m (1200 mm)
    depth_map[150:350, 200:400] = 5000 # Default interior is background
    # Outer frame rim
    depth_map[150:180, 200:400] = 1200 # Top bar
    depth_map[320:350, 200:400] = 1200 # Bottom bar
    depth_map[150:350, 200:230] = 1200 # Left leg
    depth_map[150:350, 370:400] = 1200 # Right leg

    bbox_norm = (200.0 / 640.0, 150.0 / 480.0, 400.0 / 640.0, 350.0 / 480.0)

    # Sample nearest depth
    sampled_depth_m = sampler.sample_bounding_box_depth(depth_map, bbox_norm)

    assert sampled_depth_m is not None
    # Must be close to 1.2m (chair legs/frame) and completely ignore the 5.0m background!
    assert 1.15 <= sampled_depth_m <= 1.30
    assert sampled_depth_m < 2.0

def test_pinhole_backprojection():
    sampler = PercentileDepthSampler(fx=500.0, fy=500.0, cx=320.0, cy=240.0)
    # Center pixel (u=0.5 -> 320, v=0.5 -> 240) at depth 2.0m
    x_c, y_c, z_c = sampler.backproject_pinhole(0.5, 0.5, depth_m=2.0)
    assert abs(x_c) < 1e-4
    assert abs(y_c) < 1e-4
    assert abs(z_c - 2.0) < 1e-4
