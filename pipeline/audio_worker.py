"""
pipeline/audio_worker.py

Dedicated Audio & Haptics Feedback Dispatch Process.
Pulls events from ipc_channels.audio_queue with preemptive prioritization.
Fires in-RAM PCM beeps and PWM haptic pulses immediately (<5ms latency) for Tier 1 hazards.
"""

import time
from hardware.audio_engine import SpatialAudioEngine
from hardware.haptic_driver import HapticController
from pipeline.ipc_channels import AudioFeedbackEvent, LATERAL_THRESHOLD_M

def run_audio_process(ipc_channels):
    """Entry point for the dedicated audio and haptic feedback worker."""
    audio_engine = SpatialAudioEngine()
    haptic_ctrl = HapticController()

    print("[Audio-Haptics] Feedback process started.")

    try:
        while not ipc_channels.shutdown_event.is_set():
            event: AudioFeedbackEvent = None
            try:
                event = ipc_channels.audio_queue.get(timeout=0.2)
            except Exception:
                continue

            if event is None:
                continue

            # Process Event by Priority Tier
            if event.tier == "Tier1_DropOff":
                # Piercing beep + dual haptic burst
                audio_engine.play_tier1_alert(hazard_type="drop_off", lateral_x=0.0)
                haptic_ctrl.trigger_burst(lateral_x=0.0, is_emergency=True, duration_s=0.25)
                print(f"[ALERT TIER-1] DROP-OFF DETECTED! Distance: {event.distance_m:.2f}m")
                audio_engine.speak_async("Warning, drop off ahead")

            elif event.tier == "Tier1_Obstacle":
                # Directional beep + directional haptic burst
                audio_engine.play_tier1_alert(hazard_type="obstacle", lateral_x=event.lateral_x)
                haptic_ctrl.trigger_burst(lateral_x=event.lateral_x, is_emergency=True, duration_s=0.20)
                side = (
                    "on your left" if event.lateral_x < -LATERAL_THRESHOLD_M
                    else ("on your right" if event.lateral_x > LATERAL_THRESHOLD_M else "ahead")
                )
                print(f"[ALERT TIER-1] Obstacle ({event.hazard_label}) {side}! Dist: {event.distance_m:.2f}m")
                # Fix Bug 3: Provide verbal feedback so blind user knows what the obstacle is and where
                audio_engine.speak_async(f"{event.hazard_label} {side}")

            elif event.tier == "Cooldown_Hum":
                # Subtle low-frequency ambient hum during wall-following
                audio_engine.play_cooldown_hum()

            elif event.tier == "Tier2_SpatialCue":
                cue_msg = audio_engine.synthesize_spatial_cue(
                    text=event.hazard_label,
                    lateral_x=event.lateral_x,
                    distance_m=event.distance_m
                )
                print(f"[INFO TIER-2] {cue_msg}")
                audio_engine.speak_async(cue_msg)

            elif event.tier == "Tier3_VLM":
                print(f"\n[VLM SCENE REASONING TIER-3] >> {event.message_text}\n")
                audio_engine.speak_async(event.message_text)

    finally:
        haptic_ctrl.cleanup()
        print("[Audio-Haptics] Feedback process stopped cleanly.")
