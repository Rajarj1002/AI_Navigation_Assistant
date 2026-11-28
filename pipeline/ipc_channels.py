"""
pipeline/ipc_channels.py

Inter-Process Communication (IPC) Definitions.
Defines lock-free queues, process-safe events, and data structures
shared between Fast-Path, Slow-Path, Audio Dispatcher, and Telemetry.
"""

from multiprocessing import Queue, Event
from dataclasses import dataclass
from typing import Optional

# Unified lateral direction cutoff (meters from center line)
LATERAL_THRESHOLD_M: float = 0.35

@dataclass
class AudioFeedbackEvent:
    tier: str              # 'Tier1_DropOff', 'Tier1_Obstacle', 'Tier2_SpatialCue', 'Tier3_VLM', 'Cooldown_Hum'
    hazard_label: str
    lateral_x: float       # -1.0 (left) to +1.0 (right)
    distance_m: float
    message_text: Optional[str] = None
    timestamp_ns: int = 0
    t_capture_ns: int = 0
    frame_seq: int = 0

class NavigationIPCChannels:
    """
    Holds process-safe queues and shutdown events for the multi-process architecture.
    """
    def __init__(self):
        # High-priority audio dispatch queue (monitored by dedicated audio worker)
        self.audio_queue: Queue = Queue(maxsize=100)

        # Trigger queue for slow-path VLM reasoning (push-to-talk queries)
        self.vlm_trigger_queue: Queue = Queue(maxsize=10)

        # System lifecycle events
        self.shutdown_event: Event = Event()
        self.calibration_active: Event = Event()
        self.vlm_busy: Event = Event()
