"""
tests/test_audio_engine.py

Unit tests for preemptive in-RAM spatial audio engine.
Verifies WAV byte generation, Tier 1 emergency play, and spatial direction strings.
"""

import io
import wave
import numpy as np
import pytest
from hardware.audio_engine import SpatialAudioEngine, _pcm_to_wav_bytes

def test_pcm_to_wav_bytes():
    sample_rate = 44100
    duration_s = 0.05
    num_samples = int(sample_rate * duration_s)
    t = np.linspace(0, duration_s, num_samples, endpoint=False)
    sine = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    pcm = np.column_stack((sine, sine))

    wav_bytes = _pcm_to_wav_bytes(pcm, sample_rate)
    assert len(wav_bytes) > 44 # Must contain RIFF WAV header

    # Verify WAV header format
    with wave.open(io.BytesIO(wav_bytes), 'rb') as wf:
        assert wf.getnchannels() == 2
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 44100
        assert wf.getnframes() == num_samples

def test_audio_engine_alerts():
    engine = SpatialAudioEngine(sample_rate=44100, enable_speech=False)

    assert len(engine.dropoff_wav) > 0
    assert len(engine.obstacle_wav_center) > 0
    assert len(engine.obstacle_wav_left) > 0
    assert len(engine.obstacle_wav_right) > 0

    # Test playback calls execute cleanly
    engine.play_tier1_alert(hazard_type="drop_off", lateral_x=0.0)
    engine.play_tier1_alert(hazard_type="obstacle", lateral_x=-0.5) # Left
    engine.play_tier1_alert(hazard_type="obstacle", lateral_x=0.5)  # Right
    engine.play_cooldown_hum()

def test_spatial_cue_direction_formatting():
    engine = SpatialAudioEngine()
    left_cue = engine.synthesize_spatial_cue("Person", lateral_x=-0.6, distance_m=2.1)
    assert "on your left" in left_cue
    assert "2.1 meters" in left_cue

    right_cue = engine.synthesize_spatial_cue("Door", lateral_x=0.8, distance_m=3.0)
    assert "on your right" in right_cue
    assert "3.0 meters" in right_cue

    center_cue = engine.synthesize_spatial_cue("Chair", lateral_x=0.0, distance_m=1.8)
    assert "ahead" in center_cue
