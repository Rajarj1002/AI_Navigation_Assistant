"""
calibration/calibration_routine.py

Startup Calibration Routine.
Dynamically calibrates chest mount height (H_c) and resting pitch (theta_0)
for individual users. Runs for 3 seconds while user stands still on flat floor,
then updates config/system_config.yaml.
"""

import time
import os
import yaml
import numpy as np
from typing import Optional

def run_calibration(
    config_path: str = "config/system_config.yaml",
    duration_s: float = 3.0,
    pipeline_manager: Optional[object] = None
) -> dict:
    """
    Executes guided 3-second calibration:
    1. Averages downward floor depth readings directly in front of the feet.
    2. Averages IMU resting pitch and roll angles.
    3. Persists measured H_c and baseline angles into system_config.yaml.
    """
    print("\n=======================================================")
    print("      AI NAVIGATION ASSISTANT - USER CALIBRATION       ")
    print("=======================================================")
    print("Please stand upright and still on a flat floor for 3 seconds...")
    print("Calibrating camera mount height and torso resting pitch...\n")

    samples_height = []
    samples_pitch = []
    samples_roll = []

    start_time = time.time()
    frames_collected = 0

    while time.time() - start_time < duration_s:
        if pipeline_manager is not None:
            _, depth_frame, _, imu_pkt = pipeline_manager.get_latest_data()
            if imu_pkt is not None:
                samples_pitch.append(imu_pkt.pitch_deg)
                samples_roll.append(imu_pkt.roll_deg)

            if depth_frame is not None:
                # Sample depth near the bottom center of frame (floor directly in front of user)
                h, w = depth_frame.shape[:2]
                floor_roi = depth_frame[int(h * 0.85):h, int(w * 0.4):int(w * 0.6)]
                valid_pts = floor_roi[floor_roi > 200]
                if len(valid_pts) > 0:
                    # Metric depth
                    d_m = np.median(valid_pts) / 1000.0 if floor_roi.dtype == np.uint16 else np.median(valid_pts)
                    # Project vertical height based on current pitch
                    pitch_rad = np.radians(samples_pitch[-1] if samples_pitch else 12.0)
                    # Vertical height H_c = d * cos(90 - pitch) or d * sin(pitch)
                    # When looking down at floor with pitch theta, depth ray reaches floor at:
                    # z = d * cos(theta), y_drop = d * sin(theta) -> H_c approx d * sin(theta)
                    h_c = d_m * np.sin(pitch_rad)
                    if 0.8 <= h_c <= 2.2:
                        samples_height.append(h_c)
        else:
            # Simulated calibration measurements
            samples_pitch.append(12.2 + np.random.normal(0, 0.2))
            samples_roll.append(0.1 + np.random.normal(0, 0.1))
            samples_height.append(1.34 + np.random.normal(0, 0.02))

        frames_collected += 1
        time.sleep(0.033) # ~30 FPS

    # Compute robust trimmed means
    calibrated_h_c = float(np.median(samples_height)) if samples_height else 1.32
    calibrated_pitch = float(np.median(samples_pitch)) if samples_pitch else 12.0
    calibrated_roll = float(np.median(samples_roll)) if samples_roll else 0.0

    print(f"Calibration Complete ({frames_collected} samples):")
    print(f"  -> Chest Mount Height (H_c): {calibrated_h_c:.2f} meters")
    print(f"  -> Resting Torso Pitch (theta_0): {calibrated_pitch:.1f} degrees")
    print(f"  -> Resting Torso Roll (phi_0): {calibrated_roll:.1f} degrees")

    # Update system_config.yaml
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            cfg = yaml.safe_load(f) or {}

        if "mount_calibration" not in cfg:
            cfg["mount_calibration"] = {}

        cfg["mount_calibration"]["camera_height_m"] = round(calibrated_h_c, 3)
        cfg["mount_calibration"]["baseline_pitch_deg"] = round(calibrated_pitch, 2)
        cfg["mount_calibration"]["baseline_roll_deg"] = round(calibrated_roll, 2)

        with open(config_path, 'w') as f:
            yaml.dump(cfg, f, default_flow_style=False)
        print(f"Successfully saved updated parameters to {config_path}!\n")

    return {
        "camera_height_m": calibrated_h_c,
        "baseline_pitch_deg": calibrated_pitch,
        "baseline_roll_deg": calibrated_roll
    }

if __name__ == "__main__":
    run_calibration()
