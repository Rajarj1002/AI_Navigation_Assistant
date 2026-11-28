"""
pipeline/system_orchestrator.py

Multi-Process System Orchestrator & Supervisor.
Spawns, monitors, and cleanly terminates:
1. FastPathProcess (High-Priority 30 FPS Safety Loop)
2. SlowPathProcess (Duty-Cycled VLM Scene Reasoning)
3. AudioProcess (Preemptive Audio & Haptic Dispatcher)
"""

import time
import signal
import sys
import multiprocessing as mp
from typing import Optional

from hardware.triple_buffer import SharedMemoryTripleBuffer
from pipeline.ipc_channels import NavigationIPCChannels
from pipeline.fast_path_process import run_fast_path_process
from pipeline.slow_path_process import run_slow_path_process
from pipeline.audio_worker import run_audio_process

class SystemOrchestrator:
    """
    Supervises the end-to-end multi-process execution.
    Manages process lifecycles and unlinks shared memory upon exit.
    """
    def __init__(
        self,
        config_path: str = "config/system_config.yaml",
        mode: str = "simulation",
        shm_name: str = "oakd_rgb_ring_buffer",
        camera_id: int = 0,
        show_gui: bool = False,
        video_path: Optional[str] = None
    ):
        self.config_path = config_path
        self.mode = mode
        self.shm_name = shm_name
        self.camera_id = camera_id
        self.show_gui = show_gui
        self.video_path = video_path
        self.ipc = NavigationIPCChannels()

        # Allocate 3-slot shared memory block
        self.triple_buffer = SharedMemoryTripleBuffer(name=self.shm_name, create=True)

        self.proc_fast: Optional[mp.Process] = None
        self.proc_slow: Optional[mp.Process] = None
        self.proc_audio: Optional[mp.Process] = None

    def start(self):
        """Spawns all worker processes."""
        print("=======================================================")
        print("  STARTING AI NAVIGATION ASSISTANT MULTI-PROCESS CORE  ")
        print("=======================================================")

        # 1. Start Audio & Haptic Process
        self.proc_audio = mp.Process(
            target=run_audio_process,
            args=(self.ipc,),
            name="AudioHapticWorker"
        )
        self.proc_audio.daemon = True
        self.proc_audio.start()

        # 2. Start Slow-Path VLM Process
        self.proc_slow = mp.Process(
            target=run_slow_path_process,
            args=(self.ipc, self.config_path, self.shm_name),
            name="SlowPathVLMWorker"
        )
        self.proc_slow.daemon = True
        self.proc_slow.start()

        # 3. Start High-Priority Fast-Path Safety Process
        self.proc_fast = mp.Process(
            target=run_fast_path_process,
            args=(self.ipc, self.config_path, self.mode, self.shm_name, self.camera_id, self.show_gui, self.video_path),
            name="FastPathSafetyWorker"
        )
        self.proc_fast.daemon = True
        self.proc_fast.start()

        print("[Orchestrator] All processes spawned successfully.")

    def trigger_vlm_query(self, prompt: str = "Describe the obstacle ahead"):
        """Sends an on-demand scene reasoning prompt to the Slow-Path worker."""
        if not self.ipc.vlm_busy.is_set():
            try:
                self.ipc.vlm_trigger_queue.put_nowait({"prompt": prompt, "time": time.time()})
                print(f"[Orchestrator] Triggered VLM query: '{prompt}'")
            except Exception:
                pass
        else:
            print("[Orchestrator] VLM worker is currently busy. Query skipped.")

    def stop(self):
        """Clean shutdown of all child processes and shared memory unlinking."""
        print("\n[Orchestrator] Initiating system shutdown...")
        self.ipc.shutdown_event.set()

        # Terminate processes
        for proc in [self.proc_fast, self.proc_slow, self.proc_audio]:
            if proc is not None and proc.is_alive():
                proc.join(timeout=1.0)
                if proc.is_alive():
                    proc.terminate()

        # Free Shared Memory
        if self.triple_buffer is not None:
            self.triple_buffer.close()
            self.triple_buffer.unlink()
            print("[Orchestrator] Shared memory unlinked successfully.")

        print("[Orchestrator] Shutdown complete.")

def signal_handler(sig, frame):
    sys.exit(0)
