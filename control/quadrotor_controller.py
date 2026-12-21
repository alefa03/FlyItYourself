import math
import numpy as np

from input.keyboard_input import normalize_control_mode


def wrap_angle(angle: float) -> float:
    """Wrap angle in radians to [-pi, pi)."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _rot_x(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=float)


def _rot_y(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=float)


class QuadrotorDirectController:
    """Two-stage feedback-linearizing quadrotor controller on SE(3) in NED convention.

    All positions, velocities, rotation matrices, angular velocities, forces,
    and torques passed into or returned by this controller use the **NED**
    (North-East-Down: +X forward, +Y right, +Z down) convention, where gravity
    acts along +Z (+g * e3) and collective thrust pushes along -b3.

    Control commands (``pilot_cmd``, nominal acceleration ``u*``, and
    ``u_applied``) are expressed in the **quadrotor's body-NED reference frame**,
    NOT the world frame.

    Stage 1 (``compute_nominal_input``):
        Converts pilot commands (desired body-frame velocity or acceleration)
        into the nominal body-frame acceleration input u* in R^3.

    Stage 2 (``compute_wrench``):
        Executes a desired body-frame acceleration u_applied in R^3 (either u*
        directly in unfiltered flight, or the CBF-filtered input in shared
        control) by transforming it to world-NED via R * u_applied, cancelling
        gravity, and tracking the corresponding thrust direction and yaw on
        SO(3), applying force and torque to the rigid body.
    """

    def __init__(
        self,
        mass: float,
        inertia: np.ndarray,
        gravity: float = 9.81,
        mode: str = "velocity",
        max_speed: float = 0.8,
        max_tilt_rad: float = 0.60,
        vel_kp: float = 3.5,
        accel_damping: float = 0.8,
        att_omega_rp: float = 12.0,
        att_omega_yaw: float = 6.0,
        att_zeta: float = 0.95,
        yaw_init: float = 0.0,
        min_z: float = 0.25,
        enable_manual_roll_pitch: bool = False,
        use_body_frame: bool = True,
    ):
        if mass <= 0.0:
            raise ValueError(f"Quadrotor mass must be positive, got {mass}.")
        inertia_arr = np.asarray(inertia, dtype=float).reshape(3, 3)
        self.mass = float(mass)
        self.inertia = 0.5 * (inertia_arr + inertia_arr.T)
        self.gravity = float(gravity)
        self.mode = normalize_control_mode(mode)
        self.max_speed = float(max_speed)
        self.max_tilt_rad = float(max_tilt_rad)
        self.vel_kp = float(vel_kp)
        self.accel_damping = float(accel_damping)
        self.att_omega_rp = float(att_omega_rp)
        self.att_omega_yaw = float(att_omega_yaw)
        self.att_zeta = float(att_zeta)
        self.yaw_des = wrap_angle(float(yaw_init))
        self.min_z = float(min_z)
        self.enable_manual_roll_pitch = bool(enable_manual_roll_pitch)
        self.use_body_frame = bool(use_body_frame)
        self.manual_roll = 0.0
        self.manual_pitch = 0.0

    def compute_nominal_input(
        self,
        pilot_cmd: np.ndarray,
        pos: np.ndarray,
        vel: np.ndarray,
        dt: float,
        rot_mat: np.ndarray | None = None,
        use_body_frame: bool | None = None,
    ) -> np.ndarray:
        """Map pilot command to nominal acceleration u* in the active NED frame.

        When ``use_body_frame`` is True (default), ``pilot_cmd`` and ``u_star``
        are expressed in the quadrotor's body-NED reference frame. When False
        (headless mode), they are expressed in the world-NED frame.
        """
        pos = np.asarray(pos, dtype=float)
        vel = np.asarray(vel, dtype=float)
        cmd = np.asarray(pilot_cmd, dtype=float).copy()
        body_mode = self.use_body_frame if use_body_frame is None else bool(use_body_frame)
        if body_mode and rot_mat is not None:
            rot = np.asarray(rot_mat, dtype=float).reshape(3, 3)
        else:
            rot = np.eye(3, dtype=float)
        dt_safe = max(float(dt), 1e-3)

        vel_body = rot.T @ vel
        at_or_below_min_alt = (-pos[2]) <= self.min_z

        if self.mode == "velocity":
            speed_cmd = float(np.linalg.norm(cmd))
            if math.isfinite(self.max_speed) and speed_cmd > self.max_speed:
                cmd = cmd * (self.max_speed / speed_cmd)
            if at_or_below_min_alt:
                cmd_world = rot @ cmd
                if cmd_world[2] > 0.0:
                    cmd_world[2] = 0.0
                    cmd = rot.T @ cmd_world
            # Cap gain for discrete-time ZOH stability at CoppeliaSim step sizes
            kv = min(self.vel_kp, 0.45 / dt_safe)
            return kv * (cmd - vel_body)

        # Acceleration mode: optional pilot damping and soft speed cap in u*
        u_star = cmd - self.accel_damping * vel_body
        if math.isfinite(self.max_speed):
            speed = float(np.linalg.norm(vel_body))
            if speed > 1e-6:
                v_hat = vel_body / speed
                radial = float(np.dot(u_star, v_hat))
                soft_start = 0.9 * self.max_speed
                if speed >= self.max_speed:
                    if radial > 0.0:
                        u_star = u_star - radial * v_hat
                    u_star = u_star - 3.0 * (speed - self.max_speed) * v_hat
                elif speed > soft_start and radial > 0.0:
                    taper = (self.max_speed - speed) / (self.max_speed - soft_start)
                    u_star = u_star - (1.0 - taper) * radial * v_hat

        if at_or_below_min_alt:
            u_star_world = rot @ u_star
            if u_star_world[2] > 0.0:
                u_star_world[2] = 0.0
            if vel[2] > 0.0:
                u_star_world[2] = min(u_star_world[2], -3.0 * vel[2])
            u_star = rot.T @ u_star_world
        return u_star

    def compute_wrench(
        self,
        pos: np.ndarray,
        vel: np.ndarray,
        rot_mat: np.ndarray,
        omega_world: np.ndarray,
        u_applied: np.ndarray,
        rpy_rate: np.ndarray,
        dt: float,
        use_body_frame: bool | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Realize p_ddot = R * u_applied on the 6-DOF rigid body in NED via SE(3) control.

        Unlike ``compute_nominal_input``, this inner feedback-linearizing layer
        applies no velocity feedback, damping, or speed clamping to ``u_applied``,
        so that a CBF safety filter sees an exact double integrator (away from
        tilt/thrust feasibility limits).

        Args:
            pos: shape (3,) world-NED position (unused here).
            vel: shape (3,) world-NED linear velocity (unused here).
            rot_mat: shape (3, 3) rotation matrix from body-NED to world-NED.
            omega_world: shape (3,) angular velocity in world-NED frame.
            u_applied: shape (3,) desired acceleration in **body-NED** frame (m/s^2).
            rpy_rate: shape (3,) [roll_rate, pitch_rate, yaw_rate] in rad/s (NED).
            dt: simulation timestep in seconds.

        Returns:
            force_world: shape (3,) force [Fx, Fy, Fz] in world-NED (Newtons)
            torque_world: shape (3,) torque [Tx, Ty, Tz] in world-NED (N*m)
            a_des_feasible_body: shape (3,) feasible desired body-NED acceleration (m/s^2)
        """
        _ = pos, vel
        rot_mat = np.asarray(rot_mat, dtype=float).reshape(3, 3)
        omega_world = np.asarray(omega_world, dtype=float)
        rpy_rate = np.asarray(rpy_rate, dtype=float)
        dt_safe = max(float(dt), 1e-3)

        self.yaw_des = wrap_angle(self.yaw_des + float(rpy_rate[2]) * dt_safe)
        if self.enable_manual_roll_pitch:
            self.manual_roll = float(
                np.clip(self.manual_roll + float(rpy_rate[0]) * dt_safe, -self.max_tilt_rad, self.max_tilt_rad)
            )
            self.manual_pitch = float(
                np.clip(self.manual_pitch + float(rpy_rate[1]) * dt_safe, -self.max_tilt_rad, self.max_tilt_rad)
            )
        else:
            self.manual_roll = 0.0
            self.manual_pitch = 0.0

        # Transform desired acceleration from active command frame (body-NED or world-NED) to world-NED
        body_mode = self.use_body_frame if use_body_frame is None else bool(use_body_frame)
        cmd_rot = rot_mat if body_mode else np.eye(3, dtype=float)
        a_des_cmd = np.asarray(u_applied, dtype=float).copy()
        a_des_world = cmd_rot @ a_des_cmd

        # NED dynamics: m * p_ddot = -T * b3 + m * g * e3 (e3 points down).
        # Therefore desired downward thrust-axis vector f_des = T * b3 = m * (g * e3 - a_des_world).
        g_vec = np.array([0.0, 0.0, self.gravity], dtype=float)
        f_des = self.mass * (g_vec - a_des_world)
        min_fz = 0.20 * self.mass * self.gravity
        if f_des[2] < min_fz:
            f_des[2] = min_fz

        # Enforce maximum tilt cone around world vertical (+Z down)
        f_xy = math.hypot(f_des[0], f_des[1])
        max_f_xy = f_des[2] * math.tan(self.max_tilt_rad)
        if f_xy > max_f_xy and f_xy > 1e-9:
            scale = max_f_xy / f_xy
            f_des[0] *= scale
            f_des[1] *= scale

        a_des_feasible_world = g_vec - f_des / self.mass
        a_des_feasible = cmd_rot.T @ a_des_feasible_world

        # Construct desired rotation matrix R_des from desired thrust axis (downward +b3) and yaw
        b3_des = f_des / np.linalg.norm(f_des)
        c1_des = np.array([math.cos(self.yaw_des), math.sin(self.yaw_des), 0.0], dtype=float)
        b2_cross = np.cross(b3_des, c1_des)
        b2_norm = float(np.linalg.norm(b2_cross))
        if b2_norm < 1e-6:
            c1_des = np.array([-math.sin(self.yaw_des), math.cos(self.yaw_des), 0.0], dtype=float)
            b2_cross = np.cross(b3_des, c1_des)
            b2_norm = float(np.linalg.norm(b2_cross))
        b2_des = b2_cross / b2_norm
        b1_des = np.cross(b2_des, b3_des)
        r_des = np.column_stack((b1_des, b2_des, b3_des))

        if self.enable_manual_roll_pitch and (self.manual_roll != 0.0 or self.manual_pitch != 0.0):
            r_des = r_des @ _rot_y(self.manual_pitch) @ _rot_x(self.manual_roll)

        # In NED, collective thrust pushes upward along the quadrotor's actual body -Z axis (-b3)
        b3 = rot_mat[:, 2]
        thrust = max(0.0, float(np.dot(f_des, b3)))
        force_world = -thrust * b3

        # Geometric SO(3) attitude tracking error
        rot_err_mat = 0.5 * (r_des.T @ rot_mat - rot_mat.T @ r_des)
        e_rot = np.array([rot_err_mat[2, 1], rot_err_mat[0, 2], rot_err_mat[1, 0]], dtype=float)

        omega_body = rot_mat.T @ omega_world
        omega_des_world = np.array([0.0, 0.0, float(rpy_rate[2])], dtype=float)
        e_omega = omega_body - rot_mat.T @ omega_des_world

        # Discrete-time ZOH stability caps on natural frequencies
        omega_rp = min(self.att_omega_rp, 0.55 / dt_safe)
        omega_yaw = min(self.att_omega_yaw, 0.45 / dt_safe)

        kr = np.array([omega_rp**2, omega_rp**2, omega_yaw**2], dtype=float)
        kw = np.array(
            [
                2.0 * self.att_zeta * omega_rp,
                2.0 * self.att_zeta * omega_rp,
                2.0 * self.att_zeta * omega_yaw,
            ],
            dtype=float,
        )

        ang_acc_des = -(kr * e_rot + kw * e_omega)
        tau_body = self.inertia @ ang_acc_des + np.cross(omega_body, self.inertia @ omega_body)
        tau_world = rot_mat @ tau_body

        return force_world, tau_world, a_des_feasible