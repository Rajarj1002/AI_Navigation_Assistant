"""
pipeline/fast_path_process.py

High-Priority Fast-Path Safety Process (30 FPS Loop).
Executes in an isolated OS process to eliminate Python GIL stalls.
Performs:
1. Dynamic IMU Walking-Bob Gravity Stabilization.
2. Decimated RANSAC Ground Plane & Drop-Off (>15cm) Detection.
3. 10th-20th Percentile Nearest Depth Obstacle Sampling.
4. Sensory Hysteresis & Anti-Fatigue State Transitions.
5. Zero-Copy mmap RGB frame writing to Triple Buffer.
6. Sub-100ms Preemptive Audio & Haptic Queue Dispatch.
"""

import time
import os
import yaml
import numpy as np
from typing import Optional

from hardware.oakd_pipeline import OAKDPipelineManager, MockOAKDPipeline, SpatialDetection
from hardware.webcam_pipeline import WebcamPipelineManager
from hardware.triple_buffer import SharedMemoryTripleBuffer
from spatial_engine.imu_stabilizer import IMUStabilizer
from spatial_engine.ground_plane_ransac import GroundPlaneRANSAC
from spatial_engine.percentile_depth import PercentileDepthSampler
from spatial_engine.sensory_filter import SensoryFilter
from telemetry.telemetry_logger import TelemetryLogger
from pipeline.ipc_channels import AudioFeedbackEvent, LATERAL_THRESHOLD_M

def run_fast_path_process(
    ipc_channels,
    config_path: str = "config/system_config.yaml",
    mode: str = "simulation",
    shm_name: str = "oakd_rgb_ring_buffer",
    camera_id: int = 0,
    show_gui: bool = False,
    video_path: Optional[str] = None
):
    """Entry point for the isolated Fast-Path OS process."""
    # Load config
    cfg = {}
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            cfg = yaml.safe_load(f) or {}

    cam_h = cfg.get("mount_calibration", {}).get("camera_height_m", 1.32)
    base_pitch = cfg.get("mount_calibration", {}).get("baseline_pitch_deg", 12.0)
    drop_threshold = cfg.get("ransac_floor", {}).get("drop_off_threshold_m", 0.15)
    stride = cfg.get("ransac_floor", {}).get("decimation_stride", 4)
    roi_frac = cfg.get("ransac_floor", {}).get("roi_bottom_fraction", 0.30)
    p_low = cfg.get("depth_sampling", {}).get("nearest_percentile_low", 10.0)
    p_high = cfg.get("depth_sampling", {}).get("nearest_percentile_high", 20.0)
    log_path = cfg.get("companion_app", {}).get("telemetry_log_path", "telemetry_flight_log.csv")

    # Initialize Modules
    imu_stabilizer = IMUStabilizer(camera_height_m=cam_h, baseline_pitch_deg=base_pitch)
    ransac = GroundPlaneRANSAC(
        roi_bottom_fraction=roi_frac,
        decimation_stride=stride,
        drop_off_threshold_m=drop_threshold
    )
    percentile_sampler = PercentileDepthSampler(percentile_low=p_low, percentile_high=p_high)
    sensory_filter = SensoryFilter(
        persistence_frames=cfg.get("sensory_filter", {}).get("hysteresis_consecutive_frames", 3),
        tier1_trigger_dist_m=cfg.get("sensory_filter", {}).get("tier1_trigger_distance_m", 1.5),
        tier1_clear_dist_m=cfg.get("sensory_filter", {}).get("tier1_clear_distance_m", 1.8),
        cooldown_duration_s=cfg.get("sensory_filter", {}).get("wall_following_cooldown_s", 3.5)
    )
    triple_buffer = SharedMemoryTripleBuffer(name=shm_name, create=False)
    telemetry = TelemetryLogger(log_filepath=log_path)

    # Initialize Camera or Video
    if mode == "live_oakd":
        pipeline_mgr = OAKDPipelineManager()
        pipeline_mgr.build_pipeline()
        pipeline_mgr.start()
    elif mode in ["webcam", "laptop_cam", "video"] or video_path is not None:
        pipeline_mgr = WebcamPipelineManager(
            camera_id=camera_id,
            video_path=video_path,
            camera_height_m=cam_h,
            baseline_pitch_deg=base_pitch,
            show_gui=show_gui
        )
        pipeline_mgr.start()
    else:
        pipeline_mgr = MockOAKDPipeline()
        pipeline_mgr.start()

    print(f"[Fast-Path] Process successfully initialized in '{mode}' mode and running at 30 FPS.")
    frame_seq = 0

    try:
        while not ipc_channels.shutdown_event.is_set():
            loop_start_time = time.time()
            t_eval_start_ns = time.time_ns()

            # 1. Grab synchronized sensor frame
            if mode == "simulation":
                # Alternate simulated hazards for testing: every 90 frames inject drop-off or obstacle
                inject_drop = (60 <= (frame_seq % 180) <= 85)
                inject_obs = (120 <= (frame_seq % 180) <= 150)
                rgb_frame, depth_frame, detections, imu_pkt = pipeline_mgr.get_latest_data(
                    inject_drop_off=inject_drop,
                    inject_obstacle=inject_obs,
                    obstacle_dist_m=1.25
                )
            else:
                rgb_frame, depth_frame, detections, imu_pkt = pipeline_mgr.get_latest_data()

            if depth_frame is None:
                time.sleep(0.005)
                continue

            frame_seq += 1
            t_capture_ns = imu_pkt.timestamp_ns if imu_pkt else time.time_ns()

            # 2. Zero-copy write RGB frame to Triple Buffer for asynchronous Slow-Path
            if rgb_frame is not None:
                triple_buffer.write_frame(rgb_frame, timestamp_ns=t_capture_ns)

            # 3. Dynamic Walking-Bob IMU Stabilization
            if imu_pkt is not None:
                imu_stabilizer.update_imu_angles(imu_pkt.pitch_deg, imu_pkt.roll_deg)

            # 4. Decimated RANSAC Floor Estimation & Drop-off Detection
            decimated_pts_c = ransac.extract_decimated_points(depth_frame)
            pts_world = imu_stabilizer.transform_point_cloud(decimated_pts_c)
            plane_params = ransac.fit_floor_plane_ransac(pts_world)
            is_drop, drop_depth, drop_dist = ransac.detect_drop_off(pts_world, plane_params)

            # Apply temporal hysteresis to drop-off
            trigger_drop_off = sensory_filter.update_drop_off(is_drop)

            t_eval_end_ns = time.time_ns()

            # Dispatch Drop-off Alert if confirmed
            if trigger_drop_off:
                t_dispatch_ns = time.time_ns()
                event = AudioFeedbackEvent(
                    tier="Tier1_DropOff",
                    hazard_label="Drop-off / Stairs Down",
                    lateral_x=0.0,
                    distance_m=drop_dist,
                    message_text="Warning: Drop-off ahead",
                    timestamp_ns=t_dispatch_ns,
                    t_capture_ns=t_capture_ns,
                    frame_seq=frame_seq
                )
                try:
                    ipc_channels.audio_queue.put_nowait(event)
                except Exception:
                    pass

                telemetry.log_event(
                    frame_seq=frame_seq,
                    tier="Tier1_DropOff",
                    hazard_label="Drop-off",
                    spatial_x=0.0,
                    spatial_y=-drop_depth,
                    spatial_z=drop_dist,
                    imu_pitch=imu_stabilizer.current_pitch_deg,
                    imu_roll=imu_stabilizer.current_roll_deg,
                    t_capture_ns=t_capture_ns,
                    t_eval_start_ns=t_eval_start_ns,
                    t_eval_end_ns=t_eval_end_ns,
                    t_dispatch_ns=t_dispatch_ns
                )

            # 5. Evaluate Positive Obstacles (Nearest-Percentile Depth)
            active_keys = set()
            for det in detections:
                bbox_norm = (det.xmin, det.ymin, det.xmax, det.ymax)
                # Sample 10th-20th percentile depth (rejecting background)
                nearest_z = percentile_sampler.sample_bounding_box_depth(depth_frame, bbox_norm)
                if nearest_z is None:
                    nearest_z = det.spatial_z

                center_u = (det.xmin + det.xmax) * 0.5
                center_v = (det.ymin + det.ymax) * 0.5
                x_c, y_c, z_c = percentile_sampler.backproject_pinhole(center_u, center_v, nearest_z)
                x_w, y_w, z_w = imu_stabilizer.transform_camera_to_world(x_c, y_c, z_c)

                should_alert, alert_mode = sensory_filter.update_obstacle(
                    label=det.label,
                    lateral_x=x_w,
                    distance_m=z_w
                )
                side_tag = 'L' if x_w < -LATERAL_THRESHOLD_M else ('R' if x_w > LATERAL_THRESHOLD_M else 'C')
                active_keys.add(f"{det.label}_{side_tag}")

                if should_alert:
                    t_dispatch_ns = time.time_ns()
                    tier_str = "Tier1_Obstacle" if alert_mode == "emergency_beep" else (
                        "Cooldown_Hum" if alert_mode == "cooldown_hum" else "Tier2_SpatialCue"
                    )
                    event = AudioFeedbackEvent(
                        tier=tier_str,
                        hazard_label=det.label,
                        lateral_x=x_w,
                        distance_m=z_w,
                        message_text=f"{det.label}",
                        timestamp_ns=t_dispatch_ns,
                        t_capture_ns=t_capture_ns,
                        frame_seq=frame_seq
                    )
                    try:
                        ipc_channels.audio_queue.put_nowait(event)
                    except Exception:
                        pass

                    telemetry.log_event(
                        frame_seq=frame_seq,
                        tier=tier_str,
                        hazard_label=det.label,
                        spatial_x=x_w,
                        spatial_y=y_w,
                        spatial_z=z_w,
                        imu_pitch=imu_stabilizer.current_pitch_deg,
                        imu_roll=imu_stabilizer.current_roll_deg,
                        t_capture_ns=t_capture_ns,
                        t_eval_start_ns=t_eval_start_ns,
                        t_eval_end_ns=t_eval_end_ns,
                        t_dispatch_ns=t_dispatch_ns
                    )

            sensory_filter.decay_unseen_obstacles(active_keys)

            # Target 30 FPS pacing (33.3 ms per cycle)
            elapsed = time.time() - loop_start_time
            sleep_time = max(0.001, 0.0333 - elapsed)
            time.sleep(sleep_time)

    finally:
        pipeline_mgr.stop()
        telemetry.close()
        triple_buffer.close()
        print("[Fast-Path] Process stopped cleanly.")
