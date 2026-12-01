import csv
from pathlib import Path
import numpy as np


class FlightLogger:
    """Logs simulation steps to a CSV file for M1/M2/M3 metrics and plotting."""

    def __init__(self, filepath: str = "logs/m1_flight.csv"):
        self.path = Path(filepath)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self.path, mode="w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow([
            "t",
            "drone_x", "drone_y", "drone_z",
            "drone_vx", "drone_vy", "drone_vz",
            "u_star_x", "u_star_y", "u_star_z",
            "u_app_x", "u_app_y", "u_app_z",
            "dist_static_obs",
            "dist_moving_obs",
            "moving_obs_vx", "moving_obs_vy", "moving_obs_vz",
            "dist_goal",
            "sim_collision",
        ])

    def log_step(
        self,
        t: float,
        drone_pos: np.ndarray,
        drone_vel: np.ndarray,
        u_star: np.ndarray,
        u_applied: np.ndarray,
        dist_static: float,
        dist_moving: float,
        moving_vel: np.ndarray,
        dist_goal: float,
        sim_collision: int,
    ):
        self._writer.writerow([
            f"{t:.4f}",
            *np.round(drone_pos, 5),
            *np.round(drone_vel, 5),
            *np.round(u_star, 5),
            *np.round(u_applied, 5),
            f"{dist_static:.5f}",
            f"{dist_moving:.5f}",
            *np.round(moving_vel, 5),
            f"{dist_goal:.5f}",
            int(sim_collision),
        ])

    def close(self):
        self._file.close()