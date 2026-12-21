import argparse
import math
import time
import numpy as np
from coppeliasim_zmqremoteapi_client import RemoteAPIClient

from bridge.logger import FlightLogger
from control.quadrotor_controller import QuadrotorDirectController
from input.keyboard_input import KeyboardPilotInput, normalize_control_mode

DRONE_PATH = "/Quadcopter"
GOAL_PATH = "/goal"
STATIC_OBS_PATH = "/obs_static_1"
MOVING_OBS_PATH = "/obs_moving_1"

DRONE_RADIUS = 0.25
STATIC_OBS_RADIUS = 0.25
MOVING_OBS_RADIUS = 0.25

# Default command mode: "velocity" or "acceleration" (override via --mode)
CONTROL_MODE = "acceleration"

MIN_Z = 0.25
ENABLE_MANUAL_ROLL_PITCH = False
MAX_TILT_RAD = 0.60

VEL_MAG = 0.8
ACCEL_MAG = 0.8
ACCEL_DAMPING = 0.8
VEL_KP = 3.5
YAW_RATE = 0.45
TILT_RATE = 0.45
MAX_SPEED = 0.8

# Proper rotation Rx(pi) mapping between CoppeliaSim Z-up (NWU) and NED.
# Self-inverse and orthogonal: T = T.T = T^-1, det(T) = +1.
SIM_TO_NED = np.diag([1.0, -1.0, -1.0])

# Moving obstacle sinusoidal motion parameters (along Y axis)
MOV_CENTER = np.array([1.5, 0.0, 1.0], dtype=float)
MOV_AMP_Y = 0.6
MOV_FREQ_HZ = 0.15


def parse_args():
    parser = argparse.ArgumentParser(description="Direct dynamic quadrotor control in CoppeliaSim.")
    parser.add_argument(
        "--mode",
        type=str,
        default=CONTROL_MODE,
        choices=["velocity", "vel", "acceleration", "accel", "acc"],
        help="Command mode: velocity (m/s) or acceleration (m/s^2).",
    )
    return parser.parse_args()


def safe_get_object(sim, path: str):
    try:
        return sim.getObject(path)
    except Exception:
        print(f"Note: optional object '{path}' not found in scene.")
        return None


def is_colliding(sim, entity_a: int, entity_b: int) -> bool:
    out = sim.checkCollision(entity_a, entity_b)
    res = out[0] if isinstance(out, (tuple, list)) else out
    return bool(res and res > 0)


def stop_simulation_if_running(sim):
    """Stop the CoppeliaSim simulation if it is currently active."""
    if sim.getSimulationState() != sim.simulation_stopped:
        sim.stopSimulation()
        while sim.getSimulationState() != sim.simulation_stopped:
            time.sleep(0.01)


def find_drone_body_shapes(sim, drone_handle: int) -> tuple[int, list[int]]:
    """Return the primary dynamic body handle and all dynamic shape handles under the quadrotor."""
    shape_handles = sim.getObjectsInTree(drone_handle, sim.object_shape_type, 0)
    dynamic_shapes = [
        h for h in shape_handles if sim.getObjectInt32Param(h, sim.shapeintparam_static) == 0
    ]
    if not dynamic_shapes:
        raise RuntimeError(
            f"No dynamic shapes found under '{DRONE_PATH}'. Direct physics control requires a dynamic quadrotor."
        )

    if drone_handle in dynamic_shapes:
        body_handle = drone_handle
    else:
        base_candidates = [
            h for h in dynamic_shapes if sim.getObjectAlias(h).lower() in ("base", "quadcopter")
        ]
        body_handle = (
            base_candidates[0]
            if base_candidates
            else max(dynamic_shapes, key=lambda h: float(sim.getShapeMass(h)))
        )
    return body_handle, dynamic_shapes


def get_scene_gravity(sim) -> float:
    try:
        g_vec = sim.getVector3Property(sim.handle_scene, "gravity")
    except Exception:
        try:
            g_vec = sim.getArrayParam(sim.arrayparam_gravity)
        except Exception:
            g_vec = [0.0, 0.0, -9.81]
    g = abs(float(g_vec[2]))
    return g if g > 0.1 else 9.81


def _matrix12_to_rot_pos(mat12) -> tuple[np.ndarray, np.ndarray]:
    rot = np.array(
        [
            [mat12[0], mat12[1], mat12[2]],
            [mat12[4], mat12[5], mat12[6]],
            [mat12[8], mat12[9], mat12[10]],
        ],
        dtype=float,
    )
    pos = np.array([mat12[3], mat12[7], mat12[11]], dtype=float)
    return rot, pos


def resolve_drone_dynamics(sim, drone_handle: int) -> tuple[int, float, np.ndarray, float]:
    """Identify the primary dynamic body shape, total mass, composite inertia, and gravity."""
    body_handle, dynamic_shapes = find_drone_body_shapes(sim, drone_handle)

    _, body_com_mat = sim.getShapeInertia(body_handle)
    _, body_com_offset = _matrix12_to_rot_pos(body_com_mat)

    total_mass = 0.0
    total_inertia = np.zeros((3, 3), dtype=float)

    for h in dynamic_shapes:
        m_i = float(sim.getShapeMass(h))
        inertia_flat, com_mat = sim.getShapeInertia(h)
        inertia_i = np.array(inertia_flat, dtype=float).reshape(3, 3)
        _, com_in_h = _matrix12_to_rot_pos(com_mat)

        if h == body_handle:
            rot_b_h = np.eye(3, dtype=float)
            r_i = np.zeros(3, dtype=float)
        else:
            rot_b_h, pos_b_h = _matrix12_to_rot_pos(sim.getObjectMatrix(h, body_handle))
            r_i = (rot_b_h @ com_in_h + pos_b_h) - body_com_offset

        total_inertia += (
            rot_b_h @ inertia_i @ rot_b_h.T
            + m_i * (float(np.dot(r_i, r_i)) * np.eye(3) - np.outer(r_i, r_i))
        )
        total_mass += m_i

    gravity = get_scene_gravity(sim)
    return body_handle, total_mass, total_inertia, gravity


def get_body_velocity(sim, body_handle: int) -> tuple[np.ndarray, np.ndarray]:
    try:
        lin_vel, ang_vel = sim.getVelocity(body_handle)
    except Exception:
        lin_vel, ang_vel = sim.getObjectVelocity(body_handle | sim.handleflag_axis)
    return np.array(lin_vel, dtype=float), np.array(ang_vel, dtype=float)


def main():
    args = parse_args()
    control_mode = normalize_control_mode(args.mode)

    client = RemoteAPIClient()
    sim = client.require("sim")

    stop_simulation_if_running(sim)

    drone_handle = sim.getObject(DRONE_PATH)
    goal_handle = safe_get_object(sim, GOAL_PATH)
    static_obs_handle = safe_get_object(sim, STATIC_OBS_PATH)
    moving_obs_handle = safe_get_object(sim, MOVING_OBS_PATH)

    body_handle, total_mass, total_inertia, gravity = resolve_drone_dynamics(sim, drone_handle)

    drone_col = sim.createCollection()
    sim.addItemToCollection(drone_col, sim.handle_tree, drone_handle, 0)

    pilot = KeyboardPilotInput(
        mode=control_mode,
        vel_mag=VEL_MAG,
        accel_mag=ACCEL_MAG,
        yaw_rate=YAW_RATE,
        tilt_rate=TILT_RATE,
    )
    logger = FlightLogger("logs/m1_flight.csv")
    simulation_started = False

    min_dist_static = math.inf
    min_dist_moving = math.inf

    try:
        sim.setStepping(True)
        sim.startSimulation()
        simulation_started = True
        while sim.getSimulationState() == sim.simulation_stopped:
            time.sleep(0.01)

        rot_sim_init, _ = _matrix12_to_rot_pos(sim.getObjectMatrix(body_handle, sim.handle_world))
        rot_ned_init = SIM_TO_NED @ rot_sim_init @ SIM_TO_NED
        yaw_init_ned = math.atan2(rot_ned_init[1, 0], rot_ned_init[0, 0])
        total_inertia_ned = SIM_TO_NED @ total_inertia @ SIM_TO_NED
        controller = QuadrotorDirectController(
            mass=total_mass,
            inertia=total_inertia_ned,
            gravity=gravity,
            mode=control_mode,
            max_speed=MAX_SPEED,
            max_tilt_rad=MAX_TILT_RAD,
            vel_kp=VEL_KP,
            accel_damping=ACCEL_DAMPING,
            yaw_init=yaw_init_ned,
            min_z=MIN_Z,
            enable_manual_roll_pitch=ENABLE_MANUAL_ROLL_PITCH,
            use_body_frame=pilot.use_body_frame,
        )

        if moving_obs_handle is not None:
            sim.setObjectPosition(moving_obs_handle, sim.handle_world, MOV_CENTER.tolist())

        prev_t = sim.getSimulationTime()
        prev_use_body_frame = pilot.use_body_frame

        print(
            f"Direct dynamic control active | mode={control_mode} | "
            f"frame={'body-NED' if prev_use_body_frame else 'world-NED (headless)'} | "
            f"mass={total_mass:.3f}kg | I_diag={np.round(np.diag(total_inertia), 4)}"
        )
        print("Running continuously until Ctrl+C. Controls (NED): W/S/A/D (Fwd/Back/Left/Right), R/F (Up/Down), Q/E (Yaw L/R), H (Toggle Body/World frame).")

        while True:
            t = sim.getSimulationTime()
            dt = sim.getSimulationTimeStep()
            if dt <= 0:
                dt = max(t - prev_t, 1e-3)

            # Update moving obstacle position & exact velocity
            if moving_obs_handle is not None:
                omega = 2.0 * math.pi * MOV_FREQ_HZ
                moving_pos = MOV_CENTER.copy()
                moving_pos[1] = MOV_CENTER[1] + MOV_AMP_Y * math.sin(omega * t)
                moving_vel = np.zeros(3, dtype=float)
                moving_vel[1] = MOV_AMP_Y * omega * math.cos(omega * t)
                sim.setObjectPosition(moving_obs_handle, sim.handle_world, moving_pos.tolist())
            else:
                moving_pos = np.zeros(3, dtype=float)
                moving_vel = np.zeros(3, dtype=float)

            # Read dynamic quadcopter state & measure collisions/distances
            rot_mat, drone_pos = _matrix12_to_rot_pos(sim.getObjectMatrix(body_handle, sim.handle_world))
            drone_vel, omega_world = get_body_velocity(sim, body_handle)

            if static_obs_handle is not None:
                static_pos = np.array(sim.getObjectPosition(static_obs_handle, sim.handle_world), dtype=float)
                dist_static = float(np.linalg.norm(drone_pos - static_pos))
                min_dist_static = min(min_dist_static, dist_static)
            else:
                dist_static = math.nan

            if moving_obs_handle is not None:
                dist_moving = float(np.linalg.norm(drone_pos - moving_pos))
                min_dist_moving = min(min_dist_moving, dist_moving)
            else:
                dist_moving = math.nan

            if goal_handle is not None:
                goal_pos = np.array(sim.getObjectPosition(goal_handle, sim.handle_world), dtype=float)
                dist_goal = float(np.linalg.norm(drone_pos - goal_pos))
            else:
                dist_goal = math.nan

            sim_collision = 0
            try:
                for obs_h in (static_obs_handle, moving_obs_handle):
                    if obs_h is not None and is_colliding(sim, drone_col, obs_h):
                        sim_collision = 1
            except Exception as exc:
                print(f"Collision check warning: {exc}")

            if not math.isnan(dist_static) and dist_static <= (DRONE_RADIUS + STATIC_OBS_RADIUS):
                sim_collision = 1
            if not math.isnan(dist_moving) and dist_moving <= (DRONE_RADIUS + MOVING_OBS_RADIUS):
                sim_collision = 1

            # Pilot command (body-NED) -> nominal body-NED accel u* -> (M2 CBF) -> u_applied -> wrench (world-NED -> sim)
            rot_ned = SIM_TO_NED @ rot_mat @ SIM_TO_NED
            drone_pos_ned = SIM_TO_NED @ drone_pos
            drone_vel_ned = SIM_TO_NED @ drone_vel
            omega_world_ned = SIM_TO_NED @ omega_world

            pilot_cmd, rpy_rate = pilot.get_nominal_command()
            if pilot.use_body_frame != prev_use_body_frame:
                prev_use_body_frame = pilot.use_body_frame
                controller.use_body_frame = prev_use_body_frame
                frame_label = "quadrotor (body-NED)" if prev_use_body_frame else "world-NED (headless)"
                print(f"Reference frame toggled -> {frame_label}")

            u_star = controller.compute_nominal_input(
                pilot_cmd=pilot_cmd,
                pos=drone_pos_ned,
                vel=drone_vel_ned,
                rot_mat=rot_ned,
                dt=dt,
            )
            u_applied = u_star

            force_world_ned, torque_world_ned, _ = controller.compute_wrench(
                pos=drone_pos_ned,
                vel=drone_vel_ned,
                rot_mat=rot_ned,
                omega_world=omega_world_ned,
                u_applied=u_applied,
                rpy_rate=rpy_rate,
                dt=dt,
            )
            force_sim = SIM_TO_NED @ force_world_ned
            torque_sim = SIM_TO_NED @ torque_world_ned
            sim.addForceAndTorque(body_handle, force_sim.tolist(), torque_sim.tolist())

            logger.log_step(
                t=t,
                drone_pos=drone_pos,
                drone_vel=drone_vel,
                u_star=u_star,
                u_applied=u_applied,
                dist_static=dist_static,
                dist_moving=dist_moving,
                moving_vel=moving_vel,
                dist_goal=dist_goal,
                sim_collision=sim_collision,
            )

            if np.linalg.norm(pilot_cmd) > 0 or np.linalg.norm(rpy_rate) > 0 or sim_collision:
                print(
                    f"t={t:5.2f}s | mode={control_mode[:3]} | pos={np.round(drone_pos, 2)} | "
                    f"vel={np.round(drone_vel, 2)} | d_mov={dist_moving:.2f}m | col={sim_collision}"
                )

            prev_t = t
            sim.step()
    except KeyboardInterrupt:
        print("\nCtrl+C received. Stopping simulation...")
    finally:
        pilot.close()
        logger.close()
        if simulation_started:
            stop_simulation_if_running(sim)
        print("Simulation stopped. Log saved to logs/m1_flight.csv")
        print(f"Min dist static: {min_dist_static:.3f}m | Min dist moving: {min_dist_moving:.3f}m")


if __name__ == "__main__":
    main()