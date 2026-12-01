import numpy as np


class DoubleIntegratorModel:
    """3D double integrator with velocity damping and speed limit: p_dot = v, v_dot = u."""

    def __init__(
        self,
        p0: np.ndarray,
        v0: np.ndarray = None,
        damping: float = 1.5,
        max_speed: float = 1.2,
    ):
        self.p = np.array(p0, dtype=float)
        self.v = np.zeros(3, dtype=float) if v0 is None else np.array(v0, dtype=float)
        self.damping = float(damping)
        self.max_speed = float(max_speed)

    def step(self, u: np.ndarray, dt: float):
        u_vec = np.asarray(u, dtype=float)
        # Damping brings velocity smoothly toward zero when no key is held
        acc = u_vec - self.damping * self.v
        self.v = self.v + acc * dt

        speed = np.linalg.norm(self.v)
        if speed > self.max_speed:
            self.v = (self.v / speed) * self.max_speed

        self.p = self.p + self.v * dt
        return self.p.copy(), self.v.copy()