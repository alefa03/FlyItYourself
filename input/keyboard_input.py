import numpy as np

MODE_ALIASES = {
    "vel": "velocity",
    "velocity": "velocity",
    "acc": "acceleration",
    "accel": "acceleration",
    "acceleration": "acceleration",
}


def normalize_control_mode(mode: str) -> str:
    """Normalize and validate the pilot control mode ('velocity' or 'acceleration')."""
    normalized = MODE_ALIASES.get(mode.strip().lower())
    if normalized is None:
        raise ValueError(f"Unsupported control mode '{mode}'. Choose 'velocity' or 'acceleration'.")
    return normalized


class KeyboardPilotInput:
    """Global keyboard reader -> nominal command u* (velocity or accel) and attitude rates."""

    def __init__(
        self,
        accel_mag: float = 0.6,
        yaw_rate: float = 1.0,       # rad/s
        tilt_rate: float = 0.6,      # rad/s (optional roll/pitch target adjustment)
        vel_mag: float = 0.8,        # m/s (used in velocity mode)
        mode: str = "velocity",
        start_listener: bool = True,
        use_body_frame: bool = True,
    ):
        self.accel_mag = float(accel_mag)
        self.vel_mag = float(vel_mag)
        self.yaw_rate = float(yaw_rate)
        self.tilt_rate = float(tilt_rate)
        self.mode = normalize_control_mode(mode)
        self.use_body_frame = bool(use_body_frame)
        self._pressed = set()
        self._listener = None
        if start_listener:
            from pynput import keyboard

            self._listener = keyboard.Listener(
                on_press=self._on_press,
                on_release=self._on_release,
            )
            self._listener.start()

    @property
    def command_mag(self) -> float:
        return self.vel_mag if self.mode == "velocity" else self.accel_mag

    def set_mode(self, mode: str) -> None:
        self.mode = normalize_control_mode(mode)

    def toggle_reference_frame(self) -> bool:
        """Toggle between quadrotor body frame (True) and world/headless frame (False)."""
        self.use_body_frame = not self.use_body_frame
        return self.use_body_frame

    def _on_press(self, key):
        try:
            k = key.char.lower() if key.char else None
        except AttributeError:
            k = str(key)
        if k:
            if k == "h" and k not in self._pressed:
                self.toggle_reference_frame()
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
            u_star: shape (3,) nominal command in the active NED frame
                (quadrotor body-NED when ``use_body_frame`` is True,
                or world-NED / headless when False):
                - velocity [vx, vy, vz] (m/s) when mode == 'velocity'
                - acceleration [ax, ay, az] (m/s^2) when mode == 'acceleration'
            rpy_rate: shape (3,) angular rates [roll_rate, pitch_rate, yaw_rate] in rad/s (NED)
        """
        mag = self.command_mag
        u_star = np.zeros(3, dtype=float)
        if "w" in self._pressed:
            u_star[0] += mag  # +X (forward)
        if "s" in self._pressed:
            u_star[0] -= mag  # -X (backward)
        if "d" in self._pressed:
            u_star[1] += mag  # +Y (right)
        if "a" in self._pressed:
            u_star[1] -= mag  # -Y (left)
        if "f" in self._pressed:
            u_star[2] += mag  # +Z (down)
        if "r" in self._pressed:
            u_star[2] -= mag  # -Z (up)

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

        # Yaw right/left in NED (E = CW/+Z, Q = CCW/-Z)
        if "e" in self._pressed:
            rpy_rate[2] += self.yaw_rate
        if "q" in self._pressed:
            rpy_rate[2] -= self.yaw_rate

        return u_star, rpy_rate

    def close(self):
        if self._listener is not None:
            self._listener.stop()