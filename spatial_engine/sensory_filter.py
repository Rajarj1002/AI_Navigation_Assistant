"""
spatial_engine/sensory_filter.py

Sensory Overload Prevention, Temporal Hysteresis & Anti-Fatigue State Machine.
Rejects transient depth noise spikes by enforcing N-frame persistence.
Transitions continuous obstacles (like walking along a wall) into a subdued
cooldown state to prevent alarm fatigue.
"""

import time
from typing import Dict, Optional, Tuple
from pipeline.ipc_channels import LATERAL_THRESHOLD_M

class SensoryFilter:
    """
    Manages obstacle tracking, persistence counters, and audio cooldown states.
    """
    def __init__(
        self,
        persistence_frames: int = 3,
        dropoff_persistence_frames: int = 5,
        tier1_trigger_dist_m: float = 1.5,
        tier1_clear_dist_m: float = 1.8,
        cooldown_duration_s: float = 3.5,
        dropoff_cooldown_s: float = 2.0
    ):
        self.persistence_frames = persistence_frames
        self.dropoff_persistence_frames = dropoff_persistence_frames
        self.tier1_trigger_dist_m = tier1_trigger_dist_m
        self.tier1_clear_dist_m = tier1_clear_dist_m
        self.cooldown_duration_s = cooldown_duration_s
        self.dropoff_cooldown_s = dropoff_cooldown_s

        # Tracking state
        self.dropoff_counter = 0
        self.active_tier1_hazard = False
        self.last_tier1_trigger_time = 0.0
        self.last_dropoff_trigger_time = 0.0

        # Continuous obstacle tracking: {object_id_or_label: (consecutive_count, last_alert_time, in_cooldown)}
        self.obstacle_state: Dict[str, Dict] = {}

    def update_drop_off(self, raw_drop_detected: bool) -> bool:
        """
        Applies temporal hysteresis and cooldown to drop-off alerts.
        Requires dropoff_persistence_frames (default 5) consecutive detections to trigger,
        and enforces a minimum dropoff_cooldown_s (2.0s) between alarm triggers.
        """
        if raw_drop_detected:
            self.dropoff_counter += 1
        else:
            self.dropoff_counter = max(0, self.dropoff_counter - 1)

        # Drop-off trigger condition
        if self.dropoff_counter >= self.dropoff_persistence_frames:
            now = time.time()
            if now - self.last_dropoff_trigger_time > self.dropoff_cooldown_s:
                self.active_tier1_hazard = True
                self.last_dropoff_trigger_time = now
                self.last_tier1_trigger_time = now
                return True
        else:
            self.active_tier1_hazard = False

        return False

    def update_obstacle(
        self,
        label: str,
        lateral_x: float,
        distance_m: float
    ) -> Tuple[bool, str]:
        """
        Evaluates obstacle with hysteresis and anti-fatigue cooldown.
        Returns: (should_alert, alert_mode)
          alert_mode: 'emergency_beep', 'cooldown_hum', 'periodic_cue', 'suppress'
        """
        now = time.time()
        side_tag = 'L' if lateral_x < -LATERAL_THRESHOLD_M else ('R' if lateral_x > LATERAL_THRESHOLD_M else 'C')
        key = f"{label}_{side_tag}"

        if key not in self.obstacle_state:
            self.obstacle_state[key] = {
                "count": 0,
                "last_alert_time": 0.0,
                "is_in_tier1": False,
                "cooldown_active": False
            }

        state = self.obstacle_state[key]
        state["count"] += 1

        # Check frame persistence
        if state["count"] < self.persistence_frames:
            return False, "suppress"

        # Tier 1 Emergency Zone
        if distance_m <= self.tier1_trigger_dist_m:
            time_since_alert = now - state["last_alert_time"]

            # If user has been walking alongside the same obstacle for > cooldown_duration,
            # transition into subtle cooldown state rather than blasting alarms
            if state["is_in_tier1"] and time_since_alert > self.cooldown_duration_s:
                state["cooldown_active"] = True
                state["last_alert_time"] = now
                return True, "cooldown_hum"
            elif not state["is_in_tier1"] or (time_since_alert > 1.0 and not state["cooldown_active"]):
                state["is_in_tier1"] = True
                state["last_alert_time"] = now
                return True, "emergency_beep"
            else:
                return False, "suppress"

        # Tier 1 Recovery / Clear Zone (Hysteresis)
        elif distance_m > self.tier1_clear_dist_m:
            state["is_in_tier1"] = False
            state["cooldown_active"] = False

            # Tier 2 Periodic Spatial Zone (1.8m - 4.0m)
            if distance_m <= 4.0:
                if now - state["last_alert_time"] > 2.8:
                    state["last_alert_time"] = now
                    return True, "periodic_cue"

        return False, "suppress"

    def decay_unseen_obstacles(self, active_keys: set):
        """Decays counters for obstacles not present in the current frame."""
        for key in list(self.obstacle_state.keys()):
            if key not in active_keys:
                self.obstacle_state[key]["count"] = max(0, self.obstacle_state[key]["count"] - 1)
                if self.obstacle_state[key]["count"] == 0:
                    self.obstacle_state[key]["is_in_tier1"] = False
                    self.obstacle_state[key]["cooldown_active"] = False
