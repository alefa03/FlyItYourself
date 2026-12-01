import time
import numpy as np
from coppeliasim_zmqremoteapi_client import RemoteAPIClient

from control.double_integrator import DoubleIntegratorModel
from input.keyboard_input import KeyboardPilotInput

DRONE_PATH = "/Quadcopter"
TARGET_PATH = "/Quadcopter/base/target"
OBS_PATH = "/obj_static_1"
SIM_DURATION = 200.0
MIN_Z = 0.25  # Prevent commanding target below floor


def main():
    client = RemoteAPIClient()
    sim = client.require("sim")

    drone_handle = sim.getObject(DRONE_PATH)
    target_handle = sim.getObject(TARGET_PATH)
    obs_handle = sim.getObject(OBS_PATH)

    pilot = KeyboardPilotInput(accel_mag=0.6)

    sim.setStepping(True)
    sim.startSimulation()
    while sim.getSimulationState() == sim.simulation_stopped:
        time.sleep(0.01)

    p_init = np.array(sim.getObjectPosition(drone_handle, sim.handle_world), dtype=float)
    p_init[2] = max(p_init[2], 0.8)
    sim.setObjectPosition(target_handle, sim.handle_world, p_init.tolist())

    model = DoubleIntegratorModel(p0=p_init, damping=1.5, max_speed=1.2)

    prev_drone_pos = p_init.copy()
    prev_obs_pos = np.array(sim.getObjectPosition(obs_handle, sim.handle_world), dtype=float)
    prev_t = sim.getSimulationTime()

    print("Click CoppeliaSim to watch, and use W/A/S/D and R/F. Ctrl+C to stop.")

    try:
        while (t := sim.getSimulationTime()) < SIM_DURATION:
            dt = sim.getSimulationTimeStep()
            if dt <= 0:
                dt = max(t - prev_t, 1e-3)

            obs_pos = np.array(sim.getObjectPosition(obs_handle, sim.handle_world), dtype=float)
            obs_vel = (obs_pos - prev_obs_pos) / dt if t > prev_t else np.zeros(3)

            # 1. Pilot nominal acceleration command u* (no CBF filter in M1)
            u_star = pilot.get_nominal_command()
            u_applied = u_star

            # 2. Propagate double integrator & move /target smoothly
            p_next, v_next = model.step(u_applied, dt)
            p_next[2] = max(p_next[2], MIN_Z)
            model.p = p_next.copy()
            sim.setObjectPosition(target_handle, sim.handle_world, p_next.tolist())

            # 3. Read actual quadcopter position and estimate velocity
            sim_drone_pos = np.array(sim.getObjectPosition(drone_handle, sim.handle_world), dtype=float)
            sim_drone_vel = (sim_drone_pos - prev_drone_pos) / dt if t > prev_t else np.zeros(3)

            dist_to_obs = float(np.linalg.norm(sim_drone_pos - obs_pos))
            if np.linalg.norm(u_star) > 0:
                print(
                    f"t={t:5.2f}s | pos={np.round(sim_drone_pos, 2)} | "
                    f"vel={np.round(sim_drone_vel, 2)} | dist_obs={dist_to_obs:.2f}m"
                )

            prev_drone_pos = sim_drone_pos
            prev_obs_pos = obs_pos
            prev_t = t

            sim.step()
    finally:
        pilot.close()
        sim.stopSimulation()
        while sim.getSimulationState() != sim.simulation_stopped:
            time.sleep(0.01)
        print("Simulation stopped.")


if __name__ == "__main__":
    main()