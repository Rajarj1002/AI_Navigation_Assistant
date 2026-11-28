"""
tests/test_imu_stabilizer.py

Unit tests for dynamic IMU walking-bob gravity alignment.
"""

import math
import numpy as np
import pytest
from spatial_engine.imu_stabilizer import IMUStabilizer

def test_imu_gravity_compensation():
    # Camera mounted at 1.32m height with 12 degree baseline pitch
    stabilizer = IMUStabilizer(camera_height_m=1.32, baseline_pitch_deg=12.0)

    # Point directly on the floor at distance Z_w = 2.0m ahead
    # At Y_w = 0.0, Z_w = 2.0
    # Test resting position (pitch = 12 deg, roll = 0 deg)
    stabilizer.update_imu_angles(pitch_deg=12.0, roll_deg=0.0)

    # If point in camera frame has y_c and z_c corresponding to floor:
    # Camera tilted down 12 deg: floor ray hits ground
    pitch_rad = math.radians(12.0)
    # y_vertical_drop = 1.32m -> y_c*cos(p) + z_c*sin(p) = 1.32
    z_c = 2.0 * math.cos(pitch_rad) + 1.32 * math.sin(pitch_rad)
    y_c = -2.0 * math.sin(pitch_rad) + 1.32 * math.cos(pitch_rad)

    x_w, y_w, z_w = stabilizer.transform_camera_to_world(0.0, y_c, z_c)

    # Should land very close to Y_w = 0.0 (ground plane) and Z_w = 2.0
    assert abs(y_w) < 0.05
    assert abs(z_w - 2.0) < 0.10

    # Simulate dynamic forward gait lean: user leans forward by +10 degrees (total pitch = 22 deg)
    stabilizer.update_imu_angles(pitch_deg=22.0, roll_deg=0.0)
    # Recalculate with dynamic rotation
    pitch_rad_lean = math.radians(22.0)
    z_c_lean = 2.0 * math.cos(pitch_rad_lean) + 1.32 * math.sin(pitch_rad_lean)
    y_c_lean = -2.0 * math.sin(pitch_rad_lean) + 1.32 * math.cos(pitch_rad_lean)

    x_w_lean, y_w_lean, z_w_lean = stabilizer.transform_camera_to_world(0.0, y_c_lean, z_c_lean)

    # Even with dynamic lean, transformed floor elevation remains stabilized at Y_w approx 0.0!
    assert abs(y_w_lean) < 0.05
    assert abs(z_w_lean - 2.0) < 0.10
