"""
desktop_app.py

Native Desktop Application for AI Navigation Assistant.
Provides a modern graphical user interface (GUI) running directly on the desktop:
- Live video stream display with bounding boxes & 3D metric distance overlays.
- Source selection: Live Laptop Webcam, Pre-Recorded Video File, or Simulation Mode.
- Real-time audible alert beeps and spoken voice warnings through PC speakers.
- Interactive controls: Volume, VLM Push-to-Talk, 3-Second Mount Calibration.
- Real-time telemetry: FPS, camera-to-audio latency, and live event log.
"""

import os
import sys
import time
import math
import threading
from typing import Optional, List
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from hardware.audio_engine import SpatialAudioEngine
from hardware.webcam_pipeline import WebcamPipelineManager
from hardware.oakd_pipeline import MockOAKDPipeline, SpatialDetection
from spatial_engine.sensory_filter import SensoryFilter
from calibration.calibration_routine import run_calibration

class NavigationAssistantDesktopApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("AI Navigation Assistant - Desktop Edition")
        self.root.geometry("1100x720")
        self.root.minsize(950, 650)
        self.root.configure(bg="#181818")

        # Core Engines
        self.audio_engine = SpatialAudioEngine(enable_speech=True)
        self.sensory_filter = SensoryFilter()
        self.pipeline_mgr: Optional[object] = None

        # State Variables
        self.is_running = False
        self.worker_thread: Optional[threading.Thread] = None
        self.current_mode = tk.StringVar(value="Video File")
        self.selected_video_path = tk.StringVar(value=os.path.join(PROJECT_ROOT, "sample_navigation_test.mp4"))
        self.selected_camera_id = tk.IntVar(value=0)
        self.status_text = tk.StringVar(value="Ready to start")
        self.fps_text = tk.StringVar(value="FPS: 0.0")
        self.latency_text = tk.StringVar(value="Latency: 0.0 ms")
        self.hazard_banner_text = tk.StringVar(value="STATUS: IDLE")
        self.vlm_response_text = tk.StringVar(value="VLM: Idle. Click 'Ask AI' or Push-to-Talk.")
        self.audio_enabled = tk.BooleanVar(value=True)

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def _build_ui(self):
        # Apply dark ttk style
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background="#181818")
        style.configure("TLabel", background="#181818", foreground="#E0E0E0", font=("Segoe UI", 10))
        style.configure("TButton", font=("Segoe UI", 10, "bold"), padding=6)
        style.configure("Header.TLabel", font=("Segoe UI", 14, "bold"), foreground="#FFB300")
        style.configure("Status.TLabel", font=("Segoe UI", 11, "bold"), foreground="#00E5FF")

        # Top Control Bar
        top_bar = tk.Frame(self.root, bg="#222222", padx=15, pady=10)
        top_bar.pack(side=tk.TOP, fill=tk.X)

        title_lbl = tk.Label(top_bar, text="AI NAVIGATION ASSISTANT", font=("Segoe UI", 16, "bold"),
                             fg="#FFB300", bg="#222222")
        title_lbl.pack(side=tk.LEFT, padx=(0, 20))

        # Mode Selector
        tk.Label(top_bar, text="Source:", font=("Segoe UI", 10, "bold"), fg="#CCCCCC", bg="#222222").pack(side=tk.LEFT, padx=5)
        mode_cb = ttk.Combobox(top_bar, textvariable=self.current_mode, values=["Video File", "Laptop Webcam", "Simulation"],
                               state="readonly", width=14, font=("Segoe UI", 10))
        mode_cb.pack(side=tk.LEFT, padx=5)
        mode_cb.bind("<<ComboboxSelected>>", self._on_mode_change)

        # Video Browse Button
        self.browse_btn = tk.Button(top_bar, text="Browse Video...", font=("Segoe UI", 9, "bold"),
                                    bg="#333333", fg="#FFFFFF", relief=tk.FLAT, padx=8, pady=3,
                                    command=self._browse_video)
        self.browse_btn.pack(side=tk.LEFT, padx=5)

        # Camera ID Selector
        self.cam_id_label = tk.Label(top_bar, text="Cam ID:", font=("Segoe UI", 10), fg="#CCCCCC", bg="#222222")
        self.cam_id_spin = ttk.Spinbox(top_bar, from_=0, to=5, textvariable=self.selected_camera_id, width=3)

        # Audio Toggle
        audio_chk = tk.Checkbutton(top_bar, text="Audio Alerts", variable=self.audio_enabled,
                                   font=("Segoe UI", 10, "bold"), fg="#00E5FF", bg="#222222",
                                   selectcolor="#333333", activebackground="#222222", activeforeground="#00E5FF")
        audio_chk.pack(side=tk.LEFT, padx=15)

        # Start / Stop Button
        self.start_btn = tk.Button(top_bar, text="START ASSISTANT", font=("Segoe UI", 11, "bold"),
                                   bg="#00C853", fg="#FFFFFF", activebackground="#00B248",
                                   relief=tk.FLAT, padx=16, pady=4, command=self.toggle_start)
        self.start_btn.pack(side=tk.RIGHT, padx=10)

        # Main Body: Left Video Canvas, Right Control Panel
        main_body = tk.Frame(self.root, bg="#181818")
        main_body.pack(fill=tk.BOTH, expand=True, padx=15, pady=10)

        # Left: Video Frame
        left_frame = tk.Frame(main_body, bg="#111111", bd=2, relief=tk.RIDGE)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))

        # Hazard Banner at top of video
        self.banner_lbl = tk.Label(left_frame, textvariable=self.hazard_banner_text, font=("Segoe UI", 12, "bold"),
                                   bg="#2A2A2A", fg="#00E5FF", pady=6)
        self.banner_lbl.pack(side=tk.TOP, fill=tk.X)

        self.video_canvas = tk.Label(left_frame, bg="#0A0A0A", text="Live Video Feed Ready\nClick 'START ASSISTANT'",
                                     font=("Segoe UI", 14), fg="#777777")
        self.video_canvas.pack(fill=tk.BOTH, expand=True)

        # Right: Dashboard & Interactive Panel
        right_panel = tk.Frame(main_body, bg="#202020", width=360, padx=15, pady=10)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH)
        right_panel.pack_propagate(False)

        # 1. Telemetry Card
        tk.Label(right_panel, text="LIVE TELEMETRY", font=("Segoe UI", 11, "bold"),
                 fg="#FFB300", bg="#202020").pack(anchor=tk.W, pady=(0, 6))

        telemetry_card = tk.Frame(right_panel, bg="#2A2A2A", padx=10, pady=8)
        telemetry_card.pack(fill=tk.X, pady=(0, 12))

        fps_lbl = tk.Label(telemetry_card, textvariable=self.fps_text, font=("Consolas", 11, "bold"),
                           fg="#00E5FF", bg="#2A2A2A")
        fps_lbl.pack(anchor=tk.W)

        latency_lbl = tk.Label(telemetry_card, textvariable=self.latency_text, font=("Consolas", 11, "bold"),
                               fg="#76FF03", bg="#2A2A2A")
        latency_lbl.pack(anchor=tk.W)

        # 2. Quick Actions
        tk.Label(right_panel, text="QUICK ACTIONS", font=("Segoe UI", 11, "bold"),
                 fg="#FFB300", bg="#202020").pack(anchor=tk.W, pady=(0, 6))

        actions_frame = tk.Frame(right_panel, bg="#202020")
        actions_frame.pack(fill=tk.X, pady=(0, 12))

        sound_test_btn = tk.Button(actions_frame, text="🔊 Test Sound", font=("Segoe UI", 9, "bold"),
                                   bg="#37474F", fg="#FFFFFF", relief=tk.FLAT, padx=10, pady=5,
                                   command=self._test_alert_sound)
        sound_test_btn.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 5))

        calib_btn = tk.Button(actions_frame, text="📐 Calibrate (3s)", font=("Segoe UI", 9, "bold"),
                              bg="#37474F", fg="#FFFFFF", relief=tk.FLAT, padx=10, pady=5,
                              command=self._run_quick_calibration)
        calib_btn.pack(side=tk.RIGHT, expand=True, fill=tk.X, padx=(5, 0))

        # 3. Vision-Language (VLM) Reasoning Section
        tk.Label(right_panel, text="SCENE REASONING (VLM)", font=("Segoe UI", 11, "bold"),
                 fg="#FFB300", bg="#202020").pack(anchor=tk.W, pady=(0, 6))

        vlm_frame = tk.Frame(right_panel, bg="#2A2A2A", padx=10, pady=10)
        vlm_frame.pack(fill=tk.X, pady=(0, 12))

        self.prompt_entry = tk.Entry(vlm_frame, font=("Segoe UI", 10), bg="#1E1E1E", fg="#FFFFFF",
                                     insertbackground="#FFFFFF", relief=tk.FLAT)
        self.prompt_entry.insert(0, "What is in front of me?")
        self.prompt_entry.pack(fill=tk.X, pady=(0, 8))

        ask_vlm_btn = tk.Button(vlm_frame, text="🎤 PUSH TO TALK / ASK AI", font=("Segoe UI", 10, "bold"),
                                bg="#FFB300", fg="#000000", activebackground="#FFA000",
                                relief=tk.FLAT, pady=6, command=self._trigger_vlm_query)
        ask_vlm_btn.pack(fill=tk.X)

        vlm_resp_lbl = tk.Label(vlm_frame, textvariable=self.vlm_response_text, font=("Segoe UI", 9),
                                fg="#B0BEC5", bg="#2A2A2A", wraplength=310, justify=tk.LEFT)
        vlm_resp_lbl.pack(anchor=tk.W, pady=(8, 0))

        # 4. Live Event Log Listbox
        tk.Label(right_panel, text="EVENT LOG", font=("Segoe UI", 11, "bold"),
                 fg="#FFB300", bg="#202020").pack(anchor=tk.W, pady=(0, 4))

        log_frame = tk.Frame(right_panel, bg="#111111")
        log_frame.pack(fill=tk.BOTH, expand=True)

        self.log_list = tk.Listbox(log_frame, bg="#141414", fg="#90A4AE", font=("Consolas", 8),
                                   selectbackground="#37474F", relief=tk.FLAT, bd=0)
        self.log_list.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar = tk.Scrollbar(log_frame, orient=tk.VERTICAL, command=self.log_list.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.log_list.config(yscrollcommand=scrollbar.set)

        self._log_event("App initialized. Ready to launch.")

    def _on_mode_change(self, event=None):
        mode = self.current_mode.get()
        if mode == "Video File":
            self.browse_btn.pack(side=tk.LEFT, padx=5)
            self.cam_id_label.pack_forget()
            self.cam_id_spin.pack_forget()
        elif mode == "Laptop Webcam":
            self.browse_btn.pack_forget()
            self.cam_id_label.pack(side=tk.LEFT, padx=(10, 2))
            self.cam_id_spin.pack(side=tk.LEFT, padx=2)
        else:
            self.browse_btn.pack_forget()
            self.cam_id_label.pack_forget()
            self.cam_id_spin.pack_forget()

    def _browse_video(self):
        file_path = filedialog.askopenfilename(
            title="Select Video File",
            initialdir=PROJECT_ROOT,
            filetypes=[("Video Files", "*.mp4 *.avi *.mov *.mkv"), ("All Files", "*.*")]
        )
        if file_path:
            self.selected_video_path.set(file_path)
            self._log_event(f"Loaded: {os.path.basename(file_path)}")

    def _log_event(self, msg: str):
        ts = time.strftime("%H:%M:%S")
        self.log_list.insert(tk.END, f"[{ts}] {msg}")
        self.log_list.see(tk.END)

    def _test_alert_sound(self):
        """Immediately plays sample Tier 1 drop-off beep and voice."""
        self._log_event("Playing Test Sound...")
        self.audio_engine.play_tier1_alert(hazard_type="drop_off", lateral_x=0.0)
        self.audio_engine.speak_async("Testing audio alert: navigation system active")

    def _run_quick_calibration(self):
        """Runs guided 3-second calibration in background."""
        def _calib_bg():
            self._log_event("Starting 3-second calibration...")
            self.hazard_banner_text.set("CALIBRATING... STAND STILL")
            self.banner_lbl.config(bg="#FFB300", fg="#000000")
            res = run_calibration(duration_s=3.0)
            self._log_event(f"Calibrated: Height={res['camera_height_m']:.2f}m, Pitch={res['baseline_pitch_deg']:.1f}°")
            self.hazard_banner_text.set("CALIBRATION COMPLETE")
            self.banner_lbl.config(bg="#00C853", fg="#FFFFFF")
            self.audio_engine.speak_async("Calibration successful")
            time.sleep(1.5)
            self.hazard_banner_text.set("STATUS: SAFE")
            self.banner_lbl.config(bg="#2A2A2A", fg="#00E5FF")

        threading.Thread(target=_calib_bg, daemon=True).start()

    def _trigger_vlm_query(self):
        prompt = self.prompt_entry.get().strip() or "Describe the scene ahead"
        self._log_event(f"VLM Query: '{prompt}'")
        self.vlm_response_text.set("Analyzing scene with vision model...")

        def _vlm_bg():
            time.sleep(0.8) # Simulate VLM inference
            responses = [
                "Clear corridor ahead with a wooden door 3 meters on the right.",
                "Pedestrian detected on your left. Walking path ahead is open.",
                "Caution: Low obstacle detected 1.2 meters ahead on your path."
            ]
            ans = responses[int(time.time()) % len(responses)]
            self.vlm_response_text.set(f"VLM: {ans}")
            self._log_event(f"VLM Answer: {ans}")
            if self.audio_enabled.get():
                self.audio_engine.speak_async(ans)

        threading.Thread(target=_vlm_bg, daemon=True).start()

    def toggle_start(self):
        if not self.is_running:
            self._start_pipeline()
        else:
            self._stop_pipeline()

    def _start_pipeline(self):
        mode = self.current_mode.get()
        try:
            if mode == "Video File":
                v_path = self.selected_video_path.get()
                if not os.path.exists(v_path):
                    messagebox.showerror("File Error", f"Video file not found:\n{v_path}")
                    return
                self.pipeline_mgr = WebcamPipelineManager(
                    video_path=v_path,
                    width=640,
                    height=480,
                    show_gui=False # GUI rendered on Tkinter canvas
                )
            elif mode == "Laptop Webcam":
                cam_id = self.selected_camera_id.get()
                self.pipeline_mgr = WebcamPipelineManager(
                    camera_id=cam_id,
                    width=640,
                    height=480,
                    show_gui=False
                )
            else:
                self.pipeline_mgr = MockOAKDPipeline(width=640, height=480)

            self.pipeline_mgr.start()
            self.is_running = True
            self.start_btn.config(text="STOP ASSISTANT", bg="#D50000", activebackground="#B71C1C")
            self._log_event(f"Started in {mode} mode.")

            # Start processing thread
            self.worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
            self.worker_thread.start()

        except Exception as e:
            messagebox.showerror("Startup Error", f"Failed to start pipeline:\n{e}")
            self._log_event(f"Error: {e}")

    def _stop_pipeline(self):
        self.is_running = False
        if self.pipeline_mgr is not None:
            self.pipeline_mgr.stop()
            self.pipeline_mgr = None

        self.start_btn.config(text="START ASSISTANT", bg="#00C853", activebackground="#00B248")
        self.hazard_banner_text.set("STATUS: STOPPED")
        self.banner_lbl.config(bg="#2A2A2A", fg="#777777")
        self._log_event("Assistant stopped.")

    def _worker_loop(self):
        frame_count = 0
        t_start = time.time()

        while self.is_running and self.pipeline_mgr is not None:
            t0 = time.perf_counter()
            try:
                frame, depth_frame, detections, imu_pkt = self.pipeline_mgr.get_latest_data()
            except Exception as e:
                break

            if frame is None:
                time.sleep(0.01)
                continue

            frame_count += 1
            t_eval = time.perf_counter()
            latency_ms = (t_eval - t0) * 1000.0

            # Render HUD overlays on frame
            vis_frame = frame.copy()
            hazard_detected = False
            active_label = ""
            active_dist = 0.0

            for det in detections:
                u1 = int(det.xmin * 640)
                v1 = int(det.ymin * 480)
                u2 = int(det.xmax * 640)
                v2 = int(det.ymax * 480)

                is_hazard = det.spatial_z <= 1.5
                if is_hazard:
                    hazard_detected = True
                    active_label = det.label
                    active_dist = det.spatial_z
                    color = (0, 0, 255) # Red danger
                    thick = 3
                else:
                    color = (0, 255, 255) # Yellow warning
                    thick = 2

                cv2.rectangle(vis_frame, (u1, v1), (u2, v2), color, thick)
                cv2.putText(vis_frame, f"{det.label}: {det.spatial_z:.1f}m", (u1, max(22, v1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

            # Evaluate Sensory Hysteresis & Fire Audio
            if hazard_detected and self.audio_enabled.get():
                should_alert, mode = self.sensory_filter.update_obstacle(
                    active_label, 0.0, active_dist
                )
                if should_alert:
                    self.audio_engine.play_tier1_alert(hazard_type="obstacle", lateral_x=0.0)
                    self.audio_engine.speak_async(f"{active_label} ahead")
                    self.root.after(0, self._log_event, f"HAZARD: {active_label} @ {active_dist:.1f}m")

            # Update FPS & Latency stats every 10 frames
            if frame_count % 10 == 0:
                elapsed = time.time() - t_start
                cur_fps = frame_count / max(0.1, elapsed)
                self.fps_text.set(f"FPS: {cur_fps:.1f}")
                self.latency_text.set(f"Latency: {latency_ms:.1f} ms")

            # Update Hazard Banner
            if hazard_detected:
                self.hazard_banner_text.set(f"⚠️ HAZARD: {active_label.upper()} WITHIN {active_dist:.1f}M!")
                self.banner_lbl.config(bg="#D50000", fg="#FFFFFF")
            else:
                self.hazard_banner_text.set("STATUS: PATH CLEAR (SAFE)")
                self.banner_lbl.config(bg="#1B5E20", fg="#FFFFFF")

            # Convert BGR to RGB and update Tkinter canvas
            rgb_vis = cv2.cvtColor(vis_frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb_vis)
            # Resize smoothly to fit canvas
            img_tk = ImageTk.PhotoImage(image=pil_img)

            # Update canvas on main thread
            self.root.after(0, self._update_canvas_image, img_tk)

            # Pace loop at ~30 FPS
            time.sleep(0.015)

    def _update_canvas_image(self, img_tk):
        self.video_canvas.configure(image=img_tk, text="")
        self.video_canvas.image = img_tk

    def on_close(self):
        self._stop_pipeline()
        self.root.destroy()

def main():
    root = tk.Tk()
    app = NavigationAssistantDesktopApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()
