"""
tests/test_webcam_pipeline.py

Unit tests for generic laptop webcam, USB camera & pre-recorded video pipeline.
Verifies monocular perspective depth estimation, video file playback, and object distance calculation.
"""

import os
import numpy as np
import pytest
from hardware.webcam_pipeline import WebcamPipelineManager
from data_pipeline.generate_sample_video import generate_sample_navigation_video

def test_perspective_depth_map_generation():
    mgr = WebcamPipelineManager(
        camera_id=0,
        width=640,
        height=480,
        camera_height_m=1.25,
        baseline_pitch_deg=12.0
    )

    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    depth_mm = mgr._compute_perspective_depth_map(dummy_frame)

    assert depth_mm.shape == (480, 640)
    assert depth_mm.dtype == np.uint16

    # Bottom rows (near floor directly in front of camera) must be closer in depth
    # than middle rows (towards horizon)
    bottom_depth_m = float(depth_mm[460, 320]) / 1000.0
    middle_depth_m = float(depth_mm[300, 320]) / 1000.0

    assert bottom_depth_m < middle_depth_m
    assert 0.4 <= bottom_depth_m <= 2.5
    assert middle_depth_m >= 2.0

def test_video_file_pipeline_playback(tmp_path):
    video_path = os.path.join(tmp_path, "test_walk.mp4")
    generate_sample_navigation_video(output_path=video_path, duration_s=1.0, fps=15)

    mgr = WebcamPipelineManager(
        video_path=video_path,
        width=640,
        height=480,
        fps=15
    )
    mgr.start()

    frame, depth_frame, detections, imu_pkt = mgr.get_latest_data()

    assert frame is not None
    assert frame.shape == (480, 640, 3)
    assert depth_frame is not None
    assert depth_frame.shape == (480, 640)
    assert imu_pkt is not None
    assert imu_pkt.pitch_deg == 12.0

    mgr.stop()
