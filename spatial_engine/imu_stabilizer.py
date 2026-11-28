"""
spatial_engine/imu_stabilizer.py

Dynamic IMU Gravity-Alignment & Walking-Bob Stabilizer.
Compensates for chest heave, pitch oscillations, and torso lean during gait.
Aligns camera coordinates to true gravity-stabilized world coordinates before
RANSAC floor fitting and obstacle classification.
"""

import math
import numpy as np
from typing import Tuple

class IMUStabilizer:
    """
    Stabilizes 3D spatial points and point clouds against dynamic body pitch and roll.
    Camera coordinate frame (Standard OpenCV/OAK-D):
      X_c: Right
      Y_c: Down (along optical axis tilt)
      Z_c: Forward (optical axis)
    
    World coordinate frame (Gravity-Aligned):
      X_w: Right
      Y_w: Vertical (Upwards from floor = positive, ground plane at Y_w = 0)
      Z_w: Forward horizontal walking direction
    """
    def __init__(self, camera_height_m: float = 1.32, baseline_pitch_deg: float = 12.0):
        self.camera_height_m = camera_height_m
        self.baseline_pitch_deg = baseline_pitch_deg
        self.current_pitch_deg = baseline_pitch_deg
        self.current_roll_deg = 0.0

    def update_imu_angles(self, pitch_deg: float, roll_deg: float):
        """Updates instantaneous pitch and roll from 100 Hz IMU sensor packet."""
        self.current_pitch_deg = pitch_deg
        self.current_roll_deg = roll_deg

    def compute_rotation_matrix(self) -> np.ndarray:
        """
        Computes dynamic 3x3 rotation matrix R transforming camera vectors to gravity-aligned world frame.
        Takes into account the instantaneous total pitch angle (baseline + dynamic gait oscillation).
        """
        pitch_rad = math.radians(self.current_pitch_deg)
        roll_rad = math.radians(self.current_roll_deg)

        # Rotation around X axis (Pitch: tilts camera optical axis down/up)
        # Note: Camera Y is down, Z is forward.
        # To align camera forward Z and downward Y to horizontal forward and vertical up:
        cos_p = math.cos(pitch_rad)
        sin_p = math.sin(pitch_rad)
        
        # Roll around Z axis
        cos_r = math.cos(roll_rad)
        sin_r = math.sin(roll_rad)

        # Composite rotation: Roll then Pitch
        R_pitch = np.array([
            [1.0,    0.0,    0.0],
            [0.0, -cos_p,  sin_p],  # Flips Y (down) to vertical Up
            [0.0, -sin_p, -cos_p]   # Forward horizontal component
        ], dtype=np.float32)

        R_roll = np.array([
            [ cos_r, sin_r, 0.0],
            [-sin_r, cos_r, 0.0],
            [   0.0,   0.0, 1.0]
        ], dtype=np.float32)

        return np.dot(R_pitch, R_roll)

    def transform_camera_to_world(self, x_c: float, y_c: float, z_c: float) -> Tuple[float, float, float]:
        """
        Transforms a single 3D camera point into gravity-aligned body coordinates.
        Output: (X_w, Y_w, Z_w)
          X_w: lateral offset (-left, +right)
          Y_w: elevation relative to floor (ground plane = 0.0m, eye/head = 1.7m)
          Z_w: forward horizontal distance (meters)
        """
        # Pitch angle tilt:
        pitch_rad = math.radians(self.current_pitch_deg)
        roll_rad = math.radians(self.current_roll_deg)

        # Standard rotation:
        # Camera: Y points down, Z points forward
        # In gravity frame:
        # Vertical height above floor Y_w = H_c - (Y_c * cos(pitch) + Z_c * sin(pitch))
        # Forward horizontal distance Z_w = -Y_c * sin(pitch) + Z_c * cos(pitch)
        # Lateral offset X_w = X_c * cos(roll) - Y_c * sin(roll)
        y_vertical_drop = y_c * math.cos(pitch_rad) + z_c * math.sin(pitch_rad)
        y_w = self.camera_height_m - y_vertical_drop
        z_w = -y_c * math.sin(pitch_rad) + z_c * math.cos(pitch_rad)
        x_w = x_c * math.cos(roll_rad) - y_c * math.sin(roll_rad)

        return float(x_w), float(y_w), float(z_w)

    def transform_point_cloud(self, pts_c: np.ndarray) -> np.ndarray:
        """
        Batch transforms an (N, 3) point cloud from camera frame to gravity-aligned world frame.
        pts_c: array of shape (N, 3) with columns [X_c, Y_c, Z_c] in meters.
        Returns: array of shape (N, 3) with columns [X_w, Y_w, Z_w].
        """
        if pts_c.shape[0] == 0:
            return pts_c

        pitch_rad = math.radians(self.current_pitch_deg)
        cos_p = math.cos(pitch_rad)
        sin_p = math.sin(pitch_rad)

        x_c = pts_c[:, 0]
        y_c = pts_c[:, 1]
        z_c = pts_c[:, 2]

        y_vertical_drop = y_c * cos_p + z_c * sin_p
        y_w = self.camera_height_m - y_vertical_drop
        z_w = -y_c * sin_p + z_c * cos_p
        x_w = x_c

        return np.column_stack((x_w, y_w, z_w))
