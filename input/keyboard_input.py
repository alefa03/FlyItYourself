import numpy as np
from pynput import keyboard


class KeyboardPilotInput:
    """Global keyboard reader -> nominal acceleration u*."""

    def __init__(self, accel_mag: float = 0.6):
        self.accel_mag = float(accel_mag)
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

    def get_nominal_command(self) -> np.ndarray:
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
        return u_star

    def close(self):
        self._listener.stop()