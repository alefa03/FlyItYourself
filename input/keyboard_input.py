import numpy as np
from pynput import keyboard


class KeyboardPilotInput:
    """Global keyboard reader -> nominal accel u* and attitude rates."""

    def __init__(
        self,
        accel_mag: float = 0.6,
        yaw_rate: float = 1.0,       # rad/s
        tilt_rate: float = 0.6,      # rad/s (optional roll/pitch target adjustment)
    ):
        self.accel_mag = float(accel_mag)
        self.yaw_rate = float(yaw_rate)
        self.tilt_rate = float(tilt_rate)
        self._pressed = set()
        self._listener = keyboard.Listener(
            on_press=self._on_press,
            on_release=self._on_release,
        )
        self._listener.start()

    def _on_press(self, key):
        try:
            k = key.char.lower() if key.char else None
        except AttributeError:
            k = str(key)
        if k:
            self._pressed.add(k)

    def _on_release(self, key):
        try:
            k = key.char.lower() if key.char else None
        except AttributeError:
            k = str(key)
        if k in self._pressed:
            self._pressed.remove(k)

    def get_nominal_command(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Returns:
            u_star: shape (3,) nominal acceleration [ax, ay, az] in world frame
            rpy_rate: shape (3,) angular rates [roll_rate, pitch_rate, yaw_rate] in rad/s
        """
        u_star = np.zeros(3, dtype=float)
        if "w" in self._pressed:
            u_star[0] += self.accel_mag  # +X
        if "s" in self._pressed:
            u_star[0] -= self.accel_mag  # -X
        if "a" in self._pressed:
            u_star[1] += self.accel_mag  # +Y
        if "d" in self._pressed:
            u_star[1] -= self.accel_mag  # -Y
        if "r" in self._pressed:
            u_star[2] += self.accel_mag  # +Z
        if "f" in self._pressed:
            u_star[2] -= self.accel_mag  # -Z

        rpy_rate = np.zeros(3, dtype=float)
        # Optional roll (Z / X) and pitch (C / V)
        if "z" in self._pressed:
            rpy_rate[0] += self.tilt_rate
        if "x" in self._pressed:
            rpy_rate[0] -= self.tilt_rate
        if "c" in self._pressed:
            rpy_rate[1] += self.tilt_rate
        if "v" in self._pressed:
            rpy_rate[1] -= self.tilt_rate

        # Yaw left/right (Q / E)
        if "q" in self._pressed:
            rpy_rate[2] += self.yaw_rate
        if "e" in self._pressed:
            rpy_rate[2] -= self.yaw_rate

        return u_star, rpy_rate

    def close(self):
        self._listener.stop()