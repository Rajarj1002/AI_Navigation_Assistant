"""
tests/test_sensory_filter.py

Unit tests for temporal hysteresis and anti-fatigue cooldown.
"""

import time
import pytest
from spatial_engine.sensory_filter import SensoryFilter

def test_dropoff_temporal_hysteresis():
    filter = SensoryFilter(dropoff_persistence_frames=3, dropoff_cooldown_s=0.1)

    # Frame 1: drop detected (not triggered yet)
    assert not filter.update_drop_off(True)
    # Frame 2: drop detected (not triggered yet)
    assert not filter.update_drop_off(True)
    # Frame 3: 3rd consecutive detection -> TRIGGER!
    assert filter.update_drop_off(True)

    # Frame 4: drop ceases (recovery starts)
    assert not filter.update_drop_off(False)

def test_single_frame_noise_rejection():
    filter = SensoryFilter(persistence_frames=3)

    # Single transient noise spike
    assert not filter.update_drop_off(True)
    # Clears immediately next frame
    assert not filter.update_drop_off(False)
    # Filter count resets
    assert filter.dropoff_counter == 0

def test_obstacle_distance_hysteresis_and_cooldown():
    filter = SensoryFilter(
        persistence_frames=2,
        tier1_trigger_dist_m=1.5,
        tier1_clear_dist_m=1.8,
        cooldown_duration_s=0.5 # Fast cooldown for test
    )

    # Frame 1
    should_alert, mode = filter.update_obstacle("chair", 0.0, 1.2)
    assert not should_alert # Needs 2 frames

    # Frame 2: triggers emergency beep
    should_alert, mode = filter.update_obstacle("chair", 0.0, 1.2)
    assert should_alert
    assert mode == "emergency_beep"

    # Simulate walking alongside the obstacle for > cooldown_duration
    time.sleep(0.6)
    should_alert, mode = filter.update_obstacle("chair", 0.0, 1.2)
    assert should_alert
    assert mode == "cooldown_hum" # Transitioned to anti-fatigue hum!
