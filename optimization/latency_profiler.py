"""
optimization/latency_profiler.py

Sub-100ms Fast-Path Latency Benchmarker & Hardware Profiler.
Measures execution latency across every individual stage of the Fast-Path pipeline:
Sensor Grab -> Decimation -> IMU Stabilization -> RANSAC -> Percentile Depth -> Audio Dispatch.
Mathematically verifies sub-100ms camera-to-audio latency budget.
"""

import time
import os
import sys
import numpy as np

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from hardware.oakd_pipeline import MockOAKDPipeline
from spatial_engine.imu_stabilizer import IMUStabilizer
from spatial_engine.ground_plane_ransac import GroundPlaneRANSAC
from spatial_engine.percentile_depth import PercentileDepthSampler
from spatial_engine.sensory_filter import SensoryFilter
from hardware.audio_engine import SpatialAudioEngine

def run_fast_path_latency_benchmark(num_iterations: int = 100):
    print("==================================================================")
    print(f"  EXECUTING FAST-PATH LATENCY BENCHMARK ({num_iterations} CYCLES)")
    print("==================================================================")

    mock_cam = MockOAKDPipeline()
    mock_cam.start()

    imu_stabilizer = IMUStabilizer(camera_height_m=1.32, baseline_pitch_deg=12.0)
    ransac = GroundPlaneRANSAC(roi_bottom_fraction=0.30, decimation_stride=4, max_iterations=35)
    percentile_sampler = PercentileDepthSampler()
    sensory_filter = SensoryFilter()
    audio_engine = SpatialAudioEngine()

    latencies_decimation = []
    latencies_imu = []
    latencies_ransac = []
    latencies_dropoff = []
    latencies_depth_sampling = []
    latencies_audio_dispatch = []
    latencies_total_pipeline = []

    # Warm-up cycles
    for _ in range(10):
        mock_cam.get_latest_data(inject_obstacle=True)

    for i in range(num_iterations):
        # 1. Grab sensor packet
        t0 = time.perf_counter()
        rgb, depth, detections, imu_pkt = mock_cam.get_latest_data(
            inject_drop_off=(i % 4 == 0),
            inject_obstacle=True,
            obstacle_dist_m=1.35
        )

        # 2. Point Cloud Decimation
        t1 = time.perf_counter()
        decimated_pts = ransac.extract_decimated_points(depth)
        t2 = time.perf_counter()

        # 3. Dynamic IMU Gravity Alignment
        imu_stabilizer.update_imu_angles(imu_pkt.pitch_deg, imu_pkt.roll_deg)
        pts_world = imu_stabilizer.transform_point_cloud(decimated_pts)
        t3 = time.perf_counter()

        # 4. Decimated RANSAC Floor Fitting
        plane_params = ransac.fit_floor_plane_ransac(pts_world)
        t4 = time.perf_counter()

        # 5. Drop-off Detection
        is_drop, max_drop, min_dist = ransac.detect_drop_off(pts_world, plane_params)
        trigger_drop = sensory_filter.update_drop_off(is_drop)
        t5 = time.perf_counter()

        # 6. Nearest 10th-20th Percentile Depth Sampling
        for det in detections:
            bbox = (det.xmin, det.ymin, det.xmax, det.ymax)
            d_near = percentile_sampler.sample_bounding_box_depth(depth, bbox)
            x_c, y_c, z_c = percentile_sampler.backproject_pinhole(0.5, 0.5, d_near or det.spatial_z)
            x_w, y_w, z_w = imu_stabilizer.transform_camera_to_world(x_c, y_c, z_c)
            sensory_filter.update_obstacle(det.label, x_w, z_w)
        t6 = time.perf_counter()

        # 7. Tier-1 Audio Dispatch (Pre-loaded In-RAM PCM)
        if trigger_drop:
            audio_engine.play_tier1_alert(hazard_type="drop_off", lateral_x=0.0)
        else:
            audio_engine.play_tier1_alert(hazard_type="obstacle", lateral_x=0.0)
        t7 = time.perf_counter()

        # Record latencies (in milliseconds)
        latencies_decimation.append((t2 - t1) * 1000.0)
        latencies_imu.append((t3 - t2) * 1000.0)
        latencies_ransac.append((t4 - t3) * 1000.0)
        latencies_dropoff.append((t5 - t4) * 1000.0)
        latencies_depth_sampling.append((t6 - t5) * 1000.0)
        latencies_audio_dispatch.append((t7 - t6) * 1000.0)
        latencies_total_pipeline.append((t7 - t0) * 1000.0)

    mock_cam.stop()

    # Latency Breakdown Summary
    print("\n--- LATENCY BREAKDOWN PER COMPONENT (MEAN) ---")
    print(f"1. Decimation & Pinhole Backprojection : {np.mean(latencies_decimation):.3f} ms")
    print(f"2. IMU Gravity Alignment (N-pts batch) : {np.mean(latencies_imu):.3f} ms")
    print(f"3. Decimated RANSAC Floor Plane Fit    : {np.mean(latencies_ransac):.3f} ms")
    print(f"4. Drop-off (>15cm) Elevation Check    : {np.mean(latencies_dropoff):.3f} ms")
    print(f"5. 10th-20th % Depth Sampling (BBox)   : {np.mean(latencies_depth_sampling):.3f} ms")
    print(f"6. In-RAM Audio Waveform Dispatch      : {np.mean(latencies_audio_dispatch):.3f} ms")
    print("------------------------------------------------------------------")

    total_mean = np.mean(latencies_total_pipeline)
    total_p50 = np.percentile(latencies_total_pipeline, 50)
    total_p95 = np.percentile(latencies_total_pipeline, 95)
    total_p99 = np.percentile(latencies_total_pipeline, 99)

    print(f"TOTAL CAMERA-TO-AUDIO LATENCY:")
    print(f"  -> Mean Latency : {total_mean:.2f} ms")
    print(f"  -> P50 (Median) : {total_p50:.2f} ms")
    print(f"  -> P95 Latency  : {total_p95:.2f} ms")
    print(f"  -> P99 Latency  : {total_p99:.2f} ms")
    print(f"  -> Target Limit : < 100.00 ms")

    if total_p99 < 100.0:
        print("\n>>> RESULT: STRICT < 100ms LATENCY BUDGET ACHIEVED! <<<")
    else:
        print("\n>>> RESULT: BUDGET EXCEEDED <<<")

    return {
        "mean_ms": total_mean,
        "p50_ms": total_p50,
        "p95_ms": total_p95,
        "p99_ms": total_p99
    }

if __name__ == "__main__":
    run_fast_path_latency_benchmark()
