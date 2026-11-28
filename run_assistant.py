"""
run_assistant.py

Master CLI Entry Point for the Wearable AI Navigation Assistant.
Supports:
  --mode live_oakd    : Connects to physical Luxonis OAK-D Pro camera & IMU
  --mode simulation   : Runs multi-process pipeline with synthetic hazard generator
  --mode calibrate    : Runs guided 3-second mount height & pitch calibration
  --mode benchmark    : Executes sub-100ms hardware latency benchmark
"""

import argparse
import sys
import time
import signal

from pipeline.system_orchestrator import SystemOrchestrator
from calibration.calibration_routine import run_calibration
from optimization.latency_profiler import run_fast_path_latency_benchmark
from companion.companion_server import HeadlessCompanionServer

def main():
    parser = argparse.ArgumentParser(description="Wearable AI Navigation Assistant for Visually Impaired Users")
    parser.add_argument("--mode", type=str, choices=["simulation", "webcam", "laptop_cam", "video", "live_oakd", "calibrate", "benchmark"],
                        default="simulation", help="Execution mode (default: simulation)")
    parser.add_argument("--video", "--video_path", dest="video", type=str, default=None,
                        help="Path to pre-recorded video file (e.g. input_video.mp4)")
    parser.add_argument("--camera_id", type=int, default=0,
                        help="Camera device index for webcam/laptop_cam (default: 0)")
    parser.add_argument("--show_gui", action="store_true", default=False,
                        help="Display real-time visual HUD window with bounding boxes & distance overlays")
    parser.add_argument("--config", type=str, default="config/system_config.yaml",
                        help="Path to system_config.yaml")
    parser.add_argument("--duration", type=float, default=0.0,
                        help="Execution duration in seconds (0 = run until Ctrl+C)")
    parser.add_argument("--enable_companion", action="store_true", default=True,
                        help="Spawn REST/BLE companion server for Flutter mobile app")
    args = parser.parse_args()

    # If video path is provided, automatically switch to video mode
    if args.video is not None:
        args.mode = "video"

    if args.mode == "benchmark":
        run_fast_path_latency_benchmark(num_iterations=100)
        return

    if args.mode == "calibrate":
        run_calibration(config_path=args.config, duration_s=3.0)
        return

    # Initialize System Orchestrator
    orchestrator = SystemOrchestrator(
        config_path=args.config,
        mode=args.mode,
        camera_id=args.camera_id,
        show_gui=args.show_gui,
        video_path=args.video
    )

    # Initialize Companion Server
    companion_server = None
    if args.enable_companion:
        companion_server = HeadlessCompanionServer(port=8080, orchestrator=orchestrator)
        companion_server.start()

    # Graceful exit handler
    def handle_shutdown(sig, frame):
        print("\nReceived termination signal. Shutting down system...")
        orchestrator.stop()
        if companion_server is not None:
            companion_server.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, handle_shutdown)
    signal.signal(signal.SIGTERM, handle_shutdown)

    try:
        orchestrator.start()
        print("\nAI Navigation Assistant is LIVE.")
        print("Press Ctrl+C to terminate.\n")

        start_time = time.time()
        # Simulated periodic push-to-talk trigger in simulation mode
        last_vlm_test_time = start_time

        while True:
            time.sleep(0.5)
            now = time.time()

            # In simulation, trigger a sample VLM scene query every 10 seconds to test slow-path
            if args.mode == "simulation" and (now - last_vlm_test_time > 8.0):
                orchestrator.trigger_vlm_query("What is in front of me?")
                last_vlm_test_time = now

            if args.duration > 0 and (now - start_time >= args.duration):
                print(f"Target duration of {args.duration}s reached.")
                break

    except KeyboardInterrupt:
        pass
    finally:
        orchestrator.stop()
        if companion_server is not None:
            companion_server.stop()

if __name__ == "__main__":
    main()
