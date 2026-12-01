import math
import sys
import unittest
from unittest.mock import patch
import numpy as np

from control.quadrotor_controller import QuadrotorDirectController
from input.keyboard_input import KeyboardPilotInput
import run_m1


def _simulate_6dof_zoh(
    controller: QuadrotorDirectController,
    u_fn,
    rpy_fn,
    steps: int = 120,
    dt: float = 0.05,
    substeps: int = 10,
    pos0=None,
):
    """Simulate CoppeliaSim-style 6-DOF rigid body with ZOH wrench held over each dt step."""
    pos = np.array([0.0, 0.0, 1.0] if pos0 is None else pos0, dtype=float)
    vel = np.zeros(3, dtype=float)
    rot = np.eye(3, dtype=float)
    omega_world = np.zeros(3, dtype=float)

    mass = controller.mass
    inertia_body = controller.inertia
    inertia_inv_body = np.linalg.inv(inertia_body)
    gravity_vec = np.array([0.0, 0.0, -controller.gravity], dtype=float)

    sub_dt = dt / substeps
    history = []
    for k in range(steps):
        t = k * dt
        force_world, torque_world, _ = controller.compute_wrench(
            pos=pos,
            vel=vel,
            rot_mat=rot,
            omega_world=omega_world,
            u_star=u_fn(t),
            rpy_rate=rpy_fn(t),
            dt=dt,
        )
        for _ in range(substeps):
            acc = force_world / mass + gravity_vec
            vel = vel + acc * sub_dt
            pos = pos + vel * sub_dt

            omega_body = rot.T @ omega_world
            tau_body = rot.T @ torque_world
            ang_acc_body = inertia_inv_body @ (tau_body - np.cross(omega_body, inertia_body @ omega_body))
            omega_body = omega_body + ang_acc_body * sub_dt
            omega_world = rot @ omega_body

            angle = float(np.linalg.norm(omega_world) * sub_dt)
            if angle > 1e-12:
                axis = omega_world / np.linalg.norm(omega_world)
                kx = np.array(
                    [
                        [0.0, -axis[2], axis[1]],
                        [axis[2], 0.0, -axis[0]],
                        [-axis[1], axis[0], 0.0],
                    ],
                    dtype=float,
                )
                d_rot = np.eye(3) + math.sin(angle) * kx + (1.0 - math.cos(angle)) * (kx @ kx)
                rot = d_rot @ rot
                u_svd, _, vt_svd = np.linalg.svd(rot)
                rot = u_svd @ vt_svd
        history.append((t + dt, pos.copy(), vel.copy(), rot.copy(), omega_world.copy()))
    return history


class TestKeyboardPilotInput(unittest.TestCase):
    def test_selectable_modes_and_identical_keybinds(self):
        pilot_vel = KeyboardPilotInput(mode="vel", vel_mag=0.8, accel_mag=0.45, yaw_rate=0.5, start_listener=False)
        pilot_acc = KeyboardPilotInput(mode="acc", vel_mag=0.8, accel_mag=0.45, yaw_rate=0.5, start_listener=False)

        self.assertEqual(pilot_vel.mode, "velocity")
        self.assertEqual(pilot_acc.mode, "acceleration")

        for key, axis, sign in [
            ("w", 0, 1.0),
            ("s", 0, -1.0),
            ("a", 1, 1.0),
            ("d", 1, -1.0),
            ("r", 2, 1.0),
            ("f", 2, -1.0),
        ]:
            pilot_vel._pressed = {key}
            pilot_acc._pressed = {key}
            u_vel, _ = pilot_vel.get_nominal_command()
            u_acc, _ = pilot_acc.get_nominal_command()
            expected_vel = np.zeros(3)
            expected_vel[axis] = sign * 0.8
            expected_acc = np.zeros(3)
            expected_acc[axis] = sign * 0.45
            np.testing.assert_allclose(u_vel, expected_vel)
            np.testing.assert_allclose(u_acc, expected_acc)

        pilot_vel._pressed = {"q"}
        _, rpy_q = pilot_vel.get_nominal_command()
        np.testing.assert_allclose(rpy_q, [0.0, 0.0, 0.5])

        pilot_vel._pressed = {"e"}
        _, rpy_e = pilot_vel.get_nominal_command()
        np.testing.assert_allclose(rpy_e, [0.0, 0.0, -0.5])

    def test_invalid_mode_raises(self):
        with self.assertRaises(ValueError):
            KeyboardPilotInput(mode="position", start_listener=False)


class TestQuadrotorDirectController(unittest.TestCase):
    def setUp(self):
        self.mass = 0.55
        self.inertia = np.diag([0.008, 0.008, 0.015])

    def test_hover_equilibrium(self):
        for mode in ("velocity", "acceleration"):
            ctrl = QuadrotorDirectController(mass=self.mass, inertia=self.inertia, mode=mode)
            force, torque, a_des = ctrl.compute_wrench(
                pos=np.array([0.0, 0.0, 1.0]),
                vel=np.zeros(3),
                rot_mat=np.eye(3),
                omega_world=np.zeros(3),
                u_star=np.zeros(3),
                rpy_rate=np.zeros(3),
                dt=0.05,
            )
            np.testing.assert_allclose(a_des, [0.0, 0.0, 0.0], atol=1e-9)
            np.testing.assert_allclose(force, [0.0, 0.0, self.mass * 9.81], atol=1e-9)
            np.testing.assert_allclose(torque, [0.0, 0.0, 0.0], atol=1e-9)

    def test_velocity_mode_6dof_tracking_and_braking(self):
        ctrl = QuadrotorDirectController(
            mass=self.mass, inertia=self.inertia, mode="velocity", max_speed=0.8
        )
        # Hold +X velocity for 2.5s, then release for 2.5s
        history = _simulate_6dof_zoh(
            ctrl,
            u_fn=lambda t: np.array([0.8, 0.0, 0.0]) if t < 2.5 else np.zeros(3),
            rpy_fn=lambda t: np.zeros(3),
            steps=100,
            dt=0.05,
        )
        mid_vel = history[49][2]
        end_vel = history[-1][2]
        end_pos = history[-1][1]
        self.assertAlmostEqual(mid_vel[0], 0.8, delta=0.05)
        self.assertAlmostEqual(end_vel[0], 0.0, delta=0.05)
        self.assertAlmostEqual(end_pos[2], 1.0, delta=0.05)

    def test_acceleration_mode_6dof_accelerate_and_coast(self):
        ctrl = QuadrotorDirectController(
            mass=self.mass,
            inertia=self.inertia,
            mode="acceleration",
            max_speed=0.8,
            accel_damping=0.8,
        )
        # Hold +X acceleration for 2.5s, then release and coast for 3.5s
        history = _simulate_6dof_zoh(
            ctrl,
            u_fn=lambda t: np.array([0.8, 0.0, 0.0]) if t < 2.5 else np.zeros(3),
            rpy_fn=lambda t: np.array([0.0, 0.0, 0.45]) if t < 1.0 else np.zeros(3),
            steps=120,
            dt=0.05,
        )
        peak_vel = history[49][2]
        end_vel = history[-1][2]
        end_pos = history[-1][1]
        end_rot = history[-1][3]
        yaw_final = math.atan2(end_rot[1, 0], end_rot[0, 0])

        self.assertGreater(peak_vel[0], 0.6)
        self.assertLessEqual(np.linalg.norm(peak_vel), 0.85)
        self.assertLess(abs(end_vel[0]), 0.1)
        self.assertAlmostEqual(end_pos[2], 1.0, delta=0.05)
        self.assertAlmostEqual(yaw_final, 0.45, delta=0.05)

    def test_floor_guard_blocks_downward_command_below_min_z(self):
        for mode in ("velocity", "acceleration"):
            ctrl = QuadrotorDirectController(
                mass=self.mass, inertia=self.inertia, mode=mode, min_z=0.25
            )
            _, _, a_des = ctrl.compute_wrench(
                pos=np.array([0.0, 0.0, 0.20]),
                vel=np.zeros(3),
                rot_mat=np.eye(3),
                omega_world=np.zeros(3),
                u_star=np.array([0.0, 0.0, -0.8]),
                rpy_rate=np.zeros(3),
                dt=0.05,
            )
            self.assertGreaterEqual(a_des[2], 0.0)


class FakeSim:
    handle_scene = -1
    handle_all = -2
    object_shape_type = 0
    shapeintparam_static = 3003
    modelproperty_scripts_inactive = 16
    arrayparam_gravity = 1

    def __init__(self):
        self.removed = []
        self.model_props = {10: 0}
        self.bool_props = {}

    def getModelProperty(self, h):
        return self.model_props[h]

    def setModelProperty(self, h, val):
        self.model_props[h] = val

    def setBoolProperty(self, h, name, val):
        self.bool_props[(h, name)] = val

    def getObjectsInTree(self, root, obj_type=0, opts=0):
        if obj_type == self.handle_all:
            return [10, 11, 12]
        return [10, 11]

    def getObjectAlias(self, h):
        return {10: "Quadcopter", 11: "base", 12: "target"}[h]

    def removeObjects(self, handles):
        self.removed.extend(handles)

    def getObjectInt32Param(self, h, param):
        # 10 is dynamic body, 11 is static visual
        return 0 if h == 10 else 1

    def getShapeMass(self, h):
        return 0.5

    def getShapeInertia(self, h):
        inertia = [0.01, 0.0, 0.0, 0.0, 0.01, 0.0, 0.0, 0.0, 0.02]
        com = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        return inertia, com

    def getVector3Property(self, h, name):
        return [0.0, 0.0, -9.81]


class TestRunM1Helpers(unittest.TestCase):
    def test_no_target_path_and_cli_mode_selection(self):
        self.assertFalse(hasattr(run_m1, "TARGET_PATH"))

        with patch.object(sys, "argv", ["run_m1.py", "--mode", "acc"]):
            args = run_m1.parse_args()
            self.assertEqual(run_m1.normalize_control_mode(args.mode), "acceleration")

        with patch.object(sys, "argv", ["run_m1.py", "--mode", "velocity"]):
            args = run_m1.parse_args()
            self.assertEqual(run_m1.normalize_control_mode(args.mode), "velocity")

    def test_disable_target_and_resolve_dynamics(self):
        sim = FakeSim()
        run_m1.disable_quadcopter_target_control(sim, 10)
        self.assertEqual(sim.removed, [12])
        self.assertTrue(sim.model_props[10] & sim.modelproperty_scripts_inactive)
        self.assertTrue(sim.bool_props[(10, "model.scriptsNotActive")])

        body, mass, inertia, g = run_m1.resolve_drone_dynamics(sim, 10)
        self.assertEqual(body, 10)
        self.assertAlmostEqual(mass, 0.5)
        np.testing.assert_allclose(np.diag(inertia), [0.01, 0.01, 0.02])
        self.assertAlmostEqual(g, 9.81)


if __name__ == "__main__":
    unittest.main()
