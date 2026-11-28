"""
pipeline/slow_path_process.py

Thermal Duty-Cycled Slow-Path Reasoning Process.
Executes Vision-Language Model (VLM) scene reasoning on-demand (Push-to-Talk)
or on significant scene-change triggers to maintain a low thermal profile (7W-10W).
Applies a Temporal Staleness Filter (Delta T > 1.5s) to prevent misleading delayed cues.
"""

import time
import os
import yaml
import numpy as np
from typing import Optional

from hardware.triple_buffer import SharedMemoryTripleBuffer
from pipeline.ipc_channels import AudioFeedbackEvent

class SimulatedVLMEngine:
    """
    Lightweight VLM inference engine wrapper.
    Simulates TensorRT-LLM / Qwen2-VL-2B execution with natural language output.
    """
    def __init__(self):
        self.sample_descriptions = [
            "Clear corridor ahead with a wooden door 3 meters on the right.",
            "Two pedestrians walking past on your left. The walkway ahead is open.",
            "Text on the sign reads: Room 302, Computer Science Department.",
            "Elevator entrance ahead with an upward call button on the right wall.",
            "Crosswalk ahead with green pedestrian indicator active."
        ]
        self.idx = 0

    def infer_scene(self, rgb_frame: np.ndarray, user_prompt: str) -> str:
        # Simulate realistic edge VLM inference latency (450ms - 900ms)
        time.sleep(0.65)
        res = self.sample_descriptions[self.idx % len(self.sample_descriptions)]
        self.idx += 1
        return res

def run_slow_path_process(
    ipc_channels,
    config_path: str = "config/system_config.yaml",
    shm_name: str = "oakd_rgb_ring_buffer"
):
    """Entry point for the isolated Slow-Path VLM process."""
    # Load config
    cfg = {}
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            cfg = yaml.safe_load(f) or {}

    staleness_limit_s = cfg.get("thermal_power", {}).get("vlm_staleness_threshold_s", 1.5)
    triple_buffer = SharedMemoryTripleBuffer(name=shm_name, create=False)
    vlm_engine = SimulatedVLMEngine()

    print("[Slow-Path] Process initialized (Thermal Duty-Cycle: On-Demand / Scene Trigger).")

    try:
        while not ipc_channels.shutdown_event.is_set():
            trigger_query = None
            try:
                # Wait for push-to-talk voice prompt or trigger
                trigger_query = ipc_channels.vlm_trigger_queue.get(timeout=0.2)
            except Exception:
                continue

            if trigger_query is None:
                continue

            ipc_channels.vlm_busy.set()
            prompt_text = trigger_query.get("prompt", "Describe the scene ahead")
            print(f"[Slow-Path] Received VLM query: '{prompt_text}'")

            # 1. Acquire latest completed frame from Triple Buffer without tearing
            frame, t_capture_ns, frame_seq = triple_buffer.acquire_latest_frame()
            if frame is None:
                print("[Slow-Path] No frame available in shared buffer.")
                ipc_channels.vlm_busy.clear()
                continue

            t_vlm_start = time.time()
            # 2. Run VLM Inference
            scene_description = vlm_engine.infer_scene(frame, prompt_text)
            t_vlm_end = time.time()

            # 3. Staleness Window & Temporal Delta Filter
            now_ns = time.time_ns()
            delta_t_s = (now_ns - t_capture_ns) / 1e9

            if delta_t_s > staleness_limit_s:
                # User has walked ~1.8m+ forward since frame capture; qualify spatial orientation
                qualified_text = f"Notice: Just passed behind you: {scene_description}"
                print(f"[Slow-Path] Staleness filter applied (Delta T: {delta_t_s:.2f}s > {staleness_limit_s}s)")
            else:
                qualified_text = scene_description

            # 4. Dispatch Tier 3 Audio Event
            event = AudioFeedbackEvent(
                tier="Tier3_VLM",
                hazard_label="Scene Description",
                lateral_x=0.0,
                distance_m=0.0,
                message_text=qualified_text,
                timestamp_ns=now_ns,
                t_capture_ns=t_capture_ns,
                frame_seq=frame_seq
            )
            try:
                ipc_channels.audio_queue.put_nowait(event)
            except Exception:
                pass

            ipc_channels.vlm_busy.clear()

    finally:
        triple_buffer.close()
        print("[Slow-Path] Process stopped cleanly.")
