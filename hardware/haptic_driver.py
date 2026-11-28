"""
hardware/haptic_driver.py

Dual PWM Micro-Vibration Haptic Controller.
Drives left and right chest harness vibration motors.
Provides tactile directional warning with sub-millisecond response time.
"""

import time
import logging

logger = logging.getLogger("HapticDriver")

class HapticController:
    """
    Controls dual vibration motors mounted on the user's chest harness.
    Supports Jetson GPIO PWM or mock simulation for host development.
    """
    def __init__(self, left_pin: int = 18, right_pin: int = 19, pwm_freq_hz: int = 200):
        self.left_pin = left_pin
        self.right_pin = right_pin
        self.pwm_freq_hz = pwm_freq_hz
        self.is_hardware_available = False

        # Attempt to import Jetson.GPIO if on an NVIDIA Tegra system
        try:
            import Jetson.GPIO as GPIO
            GPIO.setmode(GPIO.BCM)
            GPIO.setup(self.left_pin, GPIO.OUT, initial=GPIO.LOW)
            GPIO.setup(self.right_pin, GPIO.OUT, initial=GPIO.LOW)
            self.left_pwm = GPIO.PWM(self.left_pin, self.pwm_freq_hz)
            self.right_pwm = GPIO.PWM(self.right_pin, self.pwm_freq_hz)
            self.left_pwm.start(0)
            self.right_pwm.start(0)
            self.is_hardware_available = True
            logger.info("Jetson GPIO PWM initialized for dual haptic harness.")
        except Exception:
            self.is_hardware_available = False
            logger.info("Running in mock haptic mode (non-Jetson or simulation).")

    def trigger_burst(
        self,
        lateral_x: float,
        is_emergency: bool = True,
        duration_s: float = 0.20
    ):
        """
        Triggers directional vibration burst.
        lateral_x < -0.3: Left chest motor
        lateral_x > 0.3: Right chest motor
        -0.3 <= lateral_x <= 0.3 or Drop-off: Both motors simultaneous burst
        """
        duty = 100 if is_emergency else 45

        pulse_left = lateral_x <= 0.3
        pulse_right = lateral_x >= -0.3

        if self.is_hardware_available:
            try:
                if pulse_left:
                    self.left_pwm.ChangeDutyCycle(duty)
                if pulse_right:
                    self.right_pwm.ChangeDutyCycle(duty)
                time.sleep(duration_s)
                self.left_pwm.ChangeDutyCycle(0)
                self.right_pwm.ChangeDutyCycle(0)
            except Exception as e:
                logger.error(f"Haptic GPIO error: {e}")
        else:
            # Simulated telemetry output
            left_str = f"LEFT({duty}%)" if pulse_left else "LEFT(off)"
            right_str = f"RIGHT({duty}%)" if pulse_right else "RIGHT(off)"
            logger.debug(f"[HAPTIC BURST] {left_str} | {right_str} for {duration_s}s")

    def cleanup(self):
        if self.is_hardware_available:
            try:
                import Jetson.GPIO as GPIO
                self.left_pwm.stop()
                self.right_pwm.stop()
                GPIO.cleanup()
            except Exception:
                pass
