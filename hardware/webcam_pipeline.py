"""
hardware/webcam_pipeline.py

Generic Laptop, USB Webcam & Pre-Recorded Video Pipeline Manager.
Enables running the AI Navigation Assistant on:
1. Standard laptop webcams / USB cameras.
2. Pre-recorded video files (MP4, AVI, MKV, etc.) for testing and evaluation.

Features:
- Real-time frame capture via OpenCV VideoCapture (camera or video file).
- Seamless video looping when reaching EOF.
- Real-time object detection using Ultralytics YOLO (yolov8n) with offline contour fallback.
- Perspective Metric Depth Estimation from camera extrinsics & ground-plane geometry.
- Virtual IMU packet generation (calibrated baseline pitch/roll).
- Optional real-time OpenCV GUI display with spatial bounding boxes and hazard warnings.
"""

import os
import time
import math
import logging
from typing import List, Optional, Tuple, Union
import numpy as np
import cv2

from hardware.oakd_pipeline import SpatialDetection, IMUPacket

logger = logging.getLogger("WebcamPipeline")

class WebcamPipelineManager:
    """
    Interfaces with laptop webcams, USB cameras, or pre-recorded video files.
    Generates synchronized RGB frames, metric depth maps, 3D spatial detections, and IMU packets.
    """
    def __init__(
        self,
        source: Union[int, str] = 0,
        video_path: Optional[str] = None,
        camera_id: int = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        camera_height_m: float = 1.25,
        baseline_pitch_deg: float = 12.0,
        fx: float = 500.0,
        fy: float = 500.0,
        cx: float = 320.0,
        cy: float = 240.0,
        confidence_thresh: float = 0.35,
        show_gui: bool = False
    ):
        # Determine actual video / camera source
        if video_path is not None and str(video_path).strip():
            self.source = str(video_path).strip()
            self.is_video_file = True
        elif isinstance(source, str) and not source.isdigit():
            self.source = source
            self.is_video_file = True
        else:
            self.source = int(camera_id if camera_id != 0 else source)
            self.is_video_file = False

        self.width = width
        self.height = height
        self.fps = fps
        self.camera_height_m = camera_height_m
        self.baseline_pitch_deg = baseline_pitch_deg
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        self.confidence_thresh = confidence_thresh
        self.show_gui = show_gui

        self.cap = None
        self.is_running = False
        self.frame_seq = 0
        self.last_frame_time = 0.0
        self.yolo_model = None
        self._init_detector()

    def _init_detector(self):
        """Attempts to load lightweight YOLO model via Ultralytics; graceful fallback if offline."""
        try:
            from ultralytics import YOLO
            # Load lightweight nano model (fastest CPU inference on laptops)
            self.yolo_model = YOLO("yolov8n.pt")
            logger.info("Ultralytics YOLOv8n initialized for camera/video pipeline.")
        except Exception as e:
            logger.warning(f"Ultralytics YOLO unavailable ({e}). Fallback to heuristic detector.")
            self.yolo_model = None

    def start(self):
        """Opens camera capture device or video file."""
        if self.is_video_file:
            if not os.path.exists(str(self.source)):
                raise FileNotFoundError(f"Video file not found at path: '{self.source}'")
            self.cap = cv2.VideoCapture(str(self.source))
            if not self.cap.isOpened():
                raise RuntimeError(f"Could not open video file: '{self.source}'")
            native_fps = self.cap.get(cv2.CAP_PROP_FPS)
            if native_fps and native_fps > 0:
                self.fps = native_fps
            total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            print(f"[VideoPipeline] Loaded video '{self.source}' ({total_frames} frames, {self.fps:.1f} FPS).")
        else:
            self.cap = cv2.VideoCapture(self.source, cv2.CAP_ANY)
            if not self.cap.isOpened():
                # Try DirectShow on Windows if default backend fails
                self.cap = cv2.VideoCapture(self.source, cv2.CAP_DSHOW)

            if not self.cap.isOpened():
                raise RuntimeError(f"Could not open camera device with index {self.source}. Please check connection.")

            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self.cap.set(cv2.CAP_PROP_FPS, self.fps)
            print(f"[WebcamPipeline] Camera {self.source} opened ({self.width}x{self.height} @ {self.fps} FPS).")

        self.is_running = True
        self.last_frame_time = time.time()

    def _compute_perspective_depth_map(self, rgb_frame: np.ndarray) -> np.ndarray:
        """
        Estimates metric depth for monocular camera/video using perspective ground geometry.
        Floor distance increases towards the horizon; objects with contact points lower in the frame are nearer.
        Outputs uint16 millimeter depth map matching OAK-D stereo format.
        """
        h, w = rgb_frame.shape[:2]
        pitch_rad = math.radians(self.baseline_pitch_deg)
        cos_p = math.cos(pitch_rad)
        sin_p = math.sin(pitch_rad)

        v_rows = np.arange(h, dtype=np.float32)
        delta_v = v_rows - self.cy
        denom = delta_v * cos_p + self.fy * sin_p
        valid_floor_mask = denom > 1.0

        depth_row_m = np.full(h, 6.0, dtype=np.float32)
        depth_row_m[valid_floor_mask] = (self.camera_height_m * self.fy) / denom[valid_floor_mask]
        depth_row_m = np.clip(depth_row_m, 0.3, 8.0)

        # Broadcast across width (shape: H x W)
        depth_map_m = np.tile(depth_row_m[:, np.newaxis], (1, w))
        depth_map_mm = (depth_map_m * 1000.0).astype(np.uint16)
        return depth_map_mm

    def _detect_objects(self, rgb_frame: np.ndarray) -> List[SpatialDetection]:
        """Runs object detection on video frame and computes 3D metric coordinates."""
        detections: List[SpatialDetection] = []
        h, w = rgb_frame.shape[:2]

        if self.yolo_model is not None:
            try:
                results = self.yolo_model(rgb_frame, conf=self.confidence_thresh, verbose=False)
                for r in results:
                    boxes = r.boxes
                    for box in boxes:
                        cls_id = int(box.cls[0])
                        cls_name = r.names.get(cls_id, "object")
                        conf = float(box.conf[0])
                        xyxy = box.xyxy[0].cpu().numpy()
                        x1, y1, x2, y2 = xyxy

                        # Estimate ground contact distance from bottom of bounding box (y2)
                        dy_bottom = max(1.0, y2 - self.cy)
                        pitch_rad = math.radians(self.baseline_pitch_deg)
                        denom = dy_bottom * math.cos(pitch_rad) + self.fy * math.sin(pitch_rad)
                        z_est = (self.camera_height_m * self.fy) / max(1.0, denom)
                        z_est = float(np.clip(z_est, 0.4, 6.0))

                        center_x = (x1 + x2) * 0.5
                        x_m = ((center_x - self.cx) * z_est) / self.fx
                        center_y = (y1 + y2) * 0.5
                        y_m = ((center_y - self.cy) * z_est) / self.fy

                        detections.append(SpatialDetection(
                            label=cls_name,
                            confidence=conf,
                            xmin=float(x1 / w),
                            ymin=float(y1 / h),
                            xmax=float(x2 / w),
                            ymax=float(y2 / h),
                            spatial_x=float(x_m),
                            spatial_y=float(y_m),
                            spatial_z=float(z_est)
                        ))
            except Exception as e:
                logger.error(f"YOLO detection error: {e}")
        else:
            # Heuristic contour-based obstacle detector (fallback when YOLO is not installed)
            try:
                gray = cv2.cvtColor(rgb_frame, cv2.COLOR_BGR2GRAY)
                # Blur and edge detection in walking corridor
                blur = cv2.GaussianBlur(gray, (5, 5), 0)
                edges = cv2.Canny(blur, 40, 130)
                
                # Focus on walking corridor (y > 35% of frame)
                mask = np.zeros_like(edges)
                mask[int(h * 0.35):, :] = 255
                corridor_edges = cv2.bitwise_and(edges, mask)

                contours, _ = cv2.findContours(corridor_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for cnt in contours:
                    area = cv2.contourArea(cnt)
                    if area > 1800:
                        x, y, bw, bh = cv2.boundingRect(cnt)
                        # Check if within forward path
                        center_col = x + bw / 2.0
                        if abs(center_col - self.cx) < 220:
                            bottom_y = y + bh
                            dy_bottom = max(1.0, bottom_y - self.cy)
                            pitch_rad = math.radians(self.baseline_pitch_deg)
                            denom = dy_bottom * math.cos(pitch_rad) + self.fy * math.sin(pitch_rad)
                            z_est = (self.camera_height_m * self.fy) / max(1.0, denom)
                            z_est = float(np.clip(z_est, 0.4, 5.5))

                            x_m = ((center_col - self.cx) * z_est) / self.fx
                            y_m = (((y + bh / 2.0) - self.cy) * z_est) / self.fy

                            detections.append(SpatialDetection(
                                label="obstacle",
                                confidence=0.75,
                                xmin=float(x / w),
                                ymin=float(y / h),
                                xmax=float((x + bw) / w),
                                ymax=float(bottom_y / h),
                                spatial_x=float(x_m),
                                spatial_y=float(y_m),
                                spatial_z=float(z_est)
                            ))
                            if len(detections) >= 3:
                                break
            except Exception as e:
                logger.error(f"Heuristic detector error: {e}")

        return detections

    def get_latest_data(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], List[SpatialDetection], Optional[IMUPacket]]:
        """
        Grabs next video/camera frame, loops video if EOF,
        computes perspective metric depth map, detects obstacles, and yields simulated IMU orientation.
        """
        if not self.is_running or self.cap is None:
            return None, None, [], None

        ret, frame = self.cap.read()
        if not ret or frame is None:
            if self.is_video_file:
                # Video reached EOF: loop back to beginning
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = self.cap.read()

            if not ret or frame is None:
                return None, None, [], None

        # Pacing for video file playback to match original FPS
        if self.is_video_file:
            target_dt = 1.0 / max(1.0, float(self.fps))
            elapsed = time.time() - self.last_frame_time
            if elapsed < target_dt:
                time.sleep(target_dt - elapsed)
            self.last_frame_time = time.time()

        # Resize if resolution differs
        if frame.shape[1] != self.width or frame.shape[0] != self.height:
            frame = cv2.resize(frame, (self.width, self.height))

        self.frame_seq += 1
        t_now_ns = time.time_ns()

        # Compute metric depth map
        depth_frame = self._compute_perspective_depth_map(frame)

        # Detect obstacles and compute 3D spatial vectors
        detections = self._detect_objects(frame)

        # Embed obstacle depth into depth map at bounding boxes
        for det in detections:
            u1 = int(det.xmin * self.width)
            v1 = int(det.ymin * self.height)
            u2 = int(det.xmax * self.width)
            v2 = int(det.ymax * self.height)
            z_mm = int(det.spatial_z * 1000)
            depth_frame[v1:v2, u1:u2] = np.minimum(depth_frame[v1:v2, u1:u2], z_mm)

        # Virtual IMU packet using baseline pitch & roll
        imu_packet = IMUPacket(
            timestamp_ns=t_now_ns,
            pitch_deg=self.baseline_pitch_deg,
            roll_deg=0.0,
            gravity_x=0.0,
            gravity_y=-math.cos(math.radians(self.baseline_pitch_deg)),
            gravity_z=math.sin(math.radians(self.baseline_pitch_deg))
        )

        # Render real-time visual HUD if GUI is enabled
        if self.show_gui:
            self._render_gui(frame, detections)

        return frame, depth_frame, detections, imu_packet

    def _render_gui(self, frame: np.ndarray, detections: List[SpatialDetection]):
        """Renders an accessible visual HUD with bounding boxes, metric distance, and hazard alerts."""
        vis = frame.copy()
        hazard_count = 0
        for det in detections:
            u1 = int(det.xmin * self.width)
            v1 = int(det.ymin * self.height)
            u2 = int(det.xmax * self.width)
            v2 = int(det.ymax * self.height)

            is_hazard = det.spatial_z <= 1.5
            if is_hazard:
                hazard_count += 1
                color = (0, 0, 255) # Red for danger
                thickness = 3
            else:
                color = (0, 255, 255) # Yellow for warning
                thickness = 2

            cv2.rectangle(vis, (u1, v1), (u2, v2), color, thickness)

            label_txt = f"{det.label}: {det.spatial_z:.1f}m"
            cv2.putText(vis, label_txt, (u1, max(20, v1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # Top status bar
        mode_str = f"Video: {os.path.basename(str(self.source))}" if self.is_video_file else f"Webcam: {self.source}"
        cv2.putText(vis, f"AI Navigation Assistant ({mode_str})", (15, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)

        if hazard_count > 0:
            cv2.putText(vis, f"ALERT: {hazard_count} HAZARD(S) < 1.5M!", (15, 58),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)

        cv2.putText(vis, "Press 'q' in window to exit", (15, self.height - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        try:
            cv2.imshow("AI Navigation Assistant - Live Stream", vis)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                self.stop()
        except cv2.error as e:
            # OpenCV installed without GUI support (e.g. opencv-python-headless)
            if not getattr(self, '_gui_warned', False):
                print(f"\n[WebcamPipeline] Notice: OpenCV GUI window unavailable ({e.msg.splitlines()[0] if hasattr(e, 'msg') else 'headless'}).")
                print("[WebcamPipeline] Running in headless mode with real-time audio and speech alerts active!")
                print("[WebcamPipeline] To enable graphical preview window, run: pip install opencv-python\n")
                self._gui_warned = True
            self.show_gui = False
        except Exception as e:
            self.show_gui = False

    def stop(self):
        self.is_running = False
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        if self.show_gui:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
        print("[Pipeline] Stream stopped.")
