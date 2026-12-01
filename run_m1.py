import math
import time
import numpy as np
from coppeliasim_zmqremoteapi_client import RemoteAPIClient

from control.double_integrator import DoubleIntegratorModel
from input.keyboard_input import KeyboardPilotInput
from bridge.logger import FlightLogger

# --- Scene object paths ---
DRONE_PATH = "/Quadcopter"
TARGET_PATH = "/Quadcopter/base/target"
GOAL_PATH = "/goal"
STATIC_OBS_PATH = "/obs_static_1"
MOVING_OBS_PATH = "/obs_moving_1"

# --- Collision radii ---
DRONE_RADIUS = 0.25
STATIC_OBS_RADIUS = 0.25
MOVING_OBS_RADIUS = 0.25

# --- Simulation / control settings ---
SIM_DURATION = 200.0
MIN_Z = 0.25  # Prevent commanding target below floor
ENABLE_MANUAL_ROLL_PITCH = False  # Set True if you also want Z/X (roll) and C/V (pitch) on /target
MAX_TILT_RAD = 0.45

# Slower moving obstacle sinusoidal motion parameters (along Y axis)
MOV_CENTER = np.array([1.5, 0.0, 1.0], dtype=float)
MOV_AMP_Y = 0.6
MOV_FREQ_HZ = 0.15

# Recovery guard tuning so a physical knock doesn't cause spiraling/yanking
MAX_TARGET_LAG = 0.75       # Max allowed distance between model.p and actual drone_pos
TARGET_SYNC_BLEND = 0.25    # Blend factor toward drone_pos when knocked off or lagging

# --- Onboard camera settings ---
CAMERA_RESOLUTION = (320, 180)
CAMERA_ALIAS = "QuadrotorCamera"
CAMERA_LOCAL_POSITION = (0.12, 0.0, 0.06)
CAMERA_LOCAL_ORIENTATION = (math.pi / 2, math.pi / 2, 0.0)
CAMERA_VIEW = (0.82, 0.82, 0.30, 0.24)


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


def wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def remove_stale_onboard_cameras(sim):
    stale_cameras = [
        handle
        for handle in sim.getObjectsInTree(sim.handle_scene)
        if sim.getObjectAlias(handle) == CAMERA_ALIAS
    ]
    if stale_cameras:
        sim.removeObjects(stale_cameras)


def create_onboard_camera(sim, drone_handle):
    camera_handle = sim.createVisionSensor(
        2 | 4,
        [*CAMERA_RESOLUTION, 0, 0],
        [0.01, 100.0, math.radians(70), 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    )
    sim.setObjectAlias(camera_handle, CAMERA_ALIAS)
    sim.setObjectParent(camera_handle, drone_handle, False)
    sim.setObjectPosition(camera_handle, list(CAMERA_LOCAL_POSITION), drone_handle)
    sim.setObjectOrientation(camera_handle, list(CAMERA_LOCAL_ORIENTATION), drone_handle)
    return camera_handle


def main():
    client = RemoteAPIClient()
    sim = client.require("sim")

    if sim.getSimulationState() != sim.simulation_stopped:
        sim.stopSimulation()
        while sim.getSimulationState() != sim.simulation_stopped:
            time.sleep(0.01)

    drone_handle = sim.getObject(DRONE_PATH)
    target_handle = sim.getObject(TARGET_PATH)
    goal_handle = safe_get_object(sim, GOAL_PATH)
    static_obs_handle = safe_get_object(sim, STATIC_OBS_PATH)
    moving_obs_handle = safe_get_object(sim, MOVING_OBS_PATH)
    remove_stale_onboard_cameras(sim)

    drone_col = sim.createCollection()
    sim.addItemToCollection(drone_col, sim.handle_tree, drone_handle, 0)

    pilot = KeyboardPilotInput(accel_mag=0.6, yaw_rate=1.0, tilt_rate=0.6)
    logger = FlightLogger("logs/m1_flight.csv")
    camera_handle = create_onboard_camera(sim, drone_handle)
    camera_view_handle = None
    simulation_started = False

    min_dist_static = math.inf
    min_dist_moving = math.inf

    try:
        sim.setStepping(True)
        sim.startSimulation()
        simulation_started = True
        while sim.getSimulationState() == sim.simulation_stopped:
            time.sleep(0.01)

        p_init = np.array(sim.getObjectPosition(drone_handle, sim.handle_world), dtype=float)
        p_init[2] = max(p_init[2], 0.8)
        sim.setObjectPosition(target_handle, sim.handle_world, p_init.tolist())

        rpy_init = np.array(sim.getObjectOrientation(drone_handle, sim.handle_world), dtype=float)
        target_rpy = rpy_init.copy()
        sim.setObjectOrientation(target_handle, sim.handle_world, target_rpy.tolist())

        if moving_obs_handle is not None:
            sim.setObjectPosition(moving_obs_handle, sim.handle_world, MOV_CENTER.tolist())

        model = DoubleIntegratorModel(p0=p_init, damping=1.5, max_speed=1.2)

        prev_drone_pos = p_init.copy()
        prev_t = sim.getSimulationTime()

        camera_view_handle = sim.floatingViewAdd(*CAMERA_VIEW, 2 | 4 | 8)
        sim.adjustView(camera_view_handle, camera_handle, 64, "Quadrotor camera")

        print("Click CoppeliaSim to watch. Controls: W/A/S/D (X/Y), R/F (Z), Q/E (Yaw). Ctrl+C to stop.")

        while (t := sim.getSimulationTime()) < SIM_DURATION:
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

            # Read actual quadcopter pose & estimate velocity before updating target
            drone_pos = np.array(sim.getObjectPosition(drone_handle, sim.handle_world), dtype=float)
            drone_rpy = np.array(sim.getObjectOrientation(drone_handle, sim.handle_world), dtype=float)
            drone_vel = (drone_pos - prev_drone_pos) / dt if t > prev_t else np.zeros(3)

            # Compute distances & collision check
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

            # Pilot nominal acceleration command u* and orientation rates (no CBF filter in M1)
            u_star, rpy_rate = pilot.get_nominal_command()
            u_applied = u_star

            # Dampen/reset model velocity on collision or large tracking lag so /target doesn't yank a knocked drone
            if sim_collision:
                model.v = np.zeros(3, dtype=float)
                model.p = model.p + TARGET_SYNC_BLEND * (drone_pos - model.p)
            elif np.linalg.norm(model.p - drone_pos) > MAX_TARGET_LAG:
                model.v *= 0.5
                model.p = model.p + TARGET_SYNC_BLEND * (drone_pos - model.p)

            # Update target orientation (always yaw; optionally roll & pitch)
            if ENABLE_MANUAL_ROLL_PITCH:
                target_rpy[0] = np.clip(target_rpy[0] + rpy_rate[0] * dt, -MAX_TILT_RAD, MAX_TILT_RAD)
                target_rpy[1] = np.clip(target_rpy[1] + rpy_rate[1] * dt, -MAX_TILT_RAD, MAX_TILT_RAD)
            else:
                target_rpy[0] = 0.0
                target_rpy[1] = 0.0

            target_rpy[2] = wrap_angle(target_rpy[2] + rpy_rate[2] * dt)
            sim.setObjectOrientation(target_handle, sim.handle_world, target_rpy.tolist())

            # Propagate double integrator & move /target
            p_next, _ = model.step(u_applied, dt)
            p_next[2] = max(p_next[2], MIN_Z)
            model.p = p_next.copy()
            sim.setObjectPosition(target_handle, sim.handle_world, p_next.tolist())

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

            if np.linalg.norm(u_star) > 0 or np.linalg.norm(rpy_rate) > 0 or sim_collision:
                print(
                    f"t={t:5.2f}s | pos={np.round(drone_pos, 2)} | "
                    f"vel={np.round(drone_vel, 2)} | "
                    f"yaw={math.degrees(drone_rpy[2]):6.1f}deg | "
                    f"d_stat={dist_static:.2f}m | d_mov={dist_moving:.2f}m | col={sim_collision}"
                )

            prev_drone_pos = drone_pos
            prev_t = t

            sim.step()
    finally:
        pilot.close()
        logger.close()
        if camera_view_handle is not None:
            sim.floatingViewRemove(camera_view_handle)
        if simulation_started:
            sim.stopSimulation()
            while sim.getSimulationState() != sim.simulation_stopped:
                time.sleep(0.01)
        sim.removeObjects([camera_handle])
        print("Simulation stopped. Log saved to logs/m1_flight.csv")
        print(f"Min dist static: {min_dist_static:.3f}m | Min dist moving: {min_dist_moving:.3f}m")


if __name__ == "__main__":
    main()